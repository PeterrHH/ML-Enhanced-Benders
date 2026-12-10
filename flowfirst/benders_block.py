"""The block surrogate inside Benders: gep_benders.py's inexact subproblems when the unit is a ramping block.

For every block b of a sample at one investment u, the paper's pipeline (Section 13) returns
  U_b        the cost of a feasible dispatch: network flows, the repair (beta_t, k*), then the merit-order
             screen and the node LP where it breaks a ramp limit. So U_b >= Q_b(u).
  L_b, g_b   the cut theta_b >= L_b + gamma_b (u' - u), from prices that bound Q_b for any value
             (flowfirst.dispatch.pipeline_bound). It is the block's dual function at fixed prices, affine in u,
             so it holds at every u', not only at u.
Both are valid: in the inexact phase the master's lower bound stays a true lower bound and every upper bound is
the cost of a real plan. The surrogate only makes the cuts weaker than the exact block LP's.

Optionally (polish_sweeps > 0) the hourly line polish (flowfirst.dual.Polish: an exact line search per line on
the hour's merit-order cost) runs between the network and the repair. It is not part of Section 13; it moves
flows the network leaves just short of a binding line limit onto it, which matters most in hours that shed load
(every MW short costs VOLL). The repair still runs after it, so both bounds stay valid.

Costs are unweighted here; gep_benders multiplies by pWeight. Everything runs in float64. `device` (gep_benders
--device) places the network, the polish, the repair, the merit-order screen and the hourly price recovery; the
node LPs and the rest of the cut (numpy) always run on the CPU, and their inputs and outputs cross over. With
net_dtype=torch.float32 only the network's layers run in float32: it standardizes its inputs and squashes its
output into the line limits in float64, so the repair, the dispatch and the cut, and with them the validity of
both bounds, do not change.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from flowfirst.block import BlockSystem, _np
from flowfirst.dispatch import CUT_PRICES, STEP_PRICES, BlockPipeline, pipeline_bound
from flowfirst.dual import DualRecovery, Polish
from flowfirst.TimeExpandedGNN import VARIANTS, load_time_expanded, ramp_frac
from networks import line_bounds

#! The pipeline builds its constants in torch's default dtype. flowfirst.dual already set float64 on import
#! (through flowfirst.train); stated here because the surrogate depends on it.
torch.set_default_dtype(torch.float64)


def is_time_expanded_run(run_dir):
    """A run of flowfirst/train_block.py: one Time-Expanded GNN for ramping blocks (old runs say flowfirst-spacetime)."""
    path = Path(run_dir) / "args.json"
    return path.exists() and json.load(open(path)).get("variant") in VARIANTS


def cast_layers(net, dtype):
    """A copy of the Time-Expanded GNN whose layers compute in `dtype`. The forward pass standardizes the
    features and applies the sigmoid into the line limits in the input's dtype, so with float64 inputs only the
    encoders, message passing and readout change precision. The problem data stays shared."""
    net = copy.deepcopy(net, memo={id(net.data): net.data})
    for p in net.parameters():
        p.data = p.data.to(dtype)
    for name in ("A_in", "A_out"):                     # incidence matrices the rounds multiply hidden states with
        setattr(net.hourly, name, getattr(net.hourly, name).to(dtype))
    return net


class BlockSurrogate:
    """The trained Time-Expanded GNN run in `run_dir`, with its repair, dispatch and cut, on Benders' own problem.

    Args:
        run_dir: a flowfirst/train_block.py run (args.json + checkpoint).
        data: Benders' operational problem (GEPOperationalProblemSet): costs, VOLL, line limits, topology.
        gep: the GEP instance after set_ramping(B), with this run's ramp rates in pRamping.
        weights: checkpoint file in run_dir.
        solver / gurobi_env: the run's LP solver and Gurobi environment, for the node LPs.
        net_dtype: precision of the network's layers (see the module docstring).
        polish_sweeps: hourly line-polish sweeps between the network and the repair (0: the Section 13 pipeline).
        price_tol: congestion tolerance of the hourly price recovery, one of the cut's two price sets.
        cut_prices: "both" (default) keeps the better of the two price sets per block; "dispatch" builds the cut
            from the dispatch's prices alone (merit-order fill, node LP duals); "equilibrium" from the repaired flows'
            hourly prices alone (flowfirst.dual.DualRecovery) with the ramp-multiplier step. See
            flowfirst.dispatch.pipeline_bound.
        step_price: "upper" (default) or "matched": the price of a fill node whose residual sits on a merit-order
            step. "matched" is meant for use with the polish, which leaves flows on such steps.
        device: where the tensor stages run ("cpu" or "cuda"); see the module docstring.
        warm_up: do the one-off setup (node LP builds, device initialization) now; see `warm_up`.

    Fails if the run was trained for another block length, other ramp-limited technologies, or another system
    (costs, VOLL, line limits, topology), or if `data` and `gep` disagree on the system.
    """

    def __init__(self, run_dir, data, gep, weights="model_best.pt", solver="gurobi", gurobi_env=None,
                 net_dtype=torch.float64, polish_sweeps=0, price_tol=1e-2, copies=64, device="cpu", warm_up=True,
                 cut_prices="both", step_price="upper"):
        a = json.load(open(Path(run_dir) / "args.json"))
        B = int(gep.ramp_block_hours_)
        if int(a["block_hours"]) != B:
            raise ValueError(f"{run_dir} was trained on blocks of {a['block_hours']} h, this run has {B} h.")
        frac = ramp_frac(gep)
        slow = [list(g) for g, r in zip(gep.G, frac.tolist()) if r < 1.0]
        if slow != [list(g) for g in a["slow_technologies"]]:
            raise ValueError(f"{run_dir} was trained with ramp-limited technologies {a['slow_technologies']}; "
                             f"this run's ramp rates make {slow} ramp-limited.")
        self.system = BlockSystem.from_gep(gep, B, solver)
        self._check_same_system(data)
        self.device = torch.device(device)
        #! The operational data's tensors are in the dtype of the device in its config: float32 when that resolves
        #! to cuda (devices.DEVICE_DTYPES), so a pickle built on the cluster is float32. The pipeline is float64:
        #! cast every floating tensor of a copy (a no-op for float64 data), then move what the stages read.
        grid = copy.copy(data)
        for name, value in vars(data).items():
            if torch.is_tensor(value) and value.is_floating_point():
                setattr(grid, name, value.to(torch.float64))
        self.net = load_time_expanded(run_dir, grid, gep, weights=weights, device=self.device)
        for name in ("node_to_gen_mask", "lineflow_mask", "cost_vec"):   # the pipeline, polish and price recovery
            setattr(grid, name, getattr(grid, name).to(self.device))     # work where these tensors are
        if net_dtype != torch.float64:
            self.net = cast_layers(self.net, net_dtype)
        self.pipe = BlockPipeline(grid, frac, B, solver=solver, copies=copies, gurobi_env=gurobi_env)
        self.recovery = DualRecovery(grid, tol=price_tol)
        self.polish, self.polish_sweeps = Polish(grid), int(polish_sweeps)
        if cut_prices not in CUT_PRICES or step_price not in STEP_PRICES:
            raise ValueError(f"cut_prices must be one of {CUT_PRICES} and step_price one of {STEP_PRICES}, "
                             f"got {cut_prices!r} and {step_price!r}")
        self.cut_prices, self.step_price = cut_prices, step_price
        self.name, self.weights, self.net_dtype, self.B = Path(run_dir).name, weights, net_dtype, B
        self.warm_up_time, self.warm_up_node_lps = (self.warm_up() if warm_up else (0.0, 0))

    def warm_up(self, K=64):
        """One-off setup, done here so the Benders timer never sees it: build and first-solve every node LP
        (NodeDispatch.prebuild), then run the whole pipeline once on made-up blocks so the device is initialized
        (on a GPU: the CUDA context, library handles and kernels) before the first iteration. The made-up
        blocks only need the right shapes; their result is thrown away. Returns (seconds, node LPs built)."""
        t0 = time.perf_counter()
        n_lp = self.pipe.dispatch.prebuild()
        N, G = np.asarray(self.system.M).shape
        self(np.full((K, self.B, N), 50.0), np.full((K, self.B, G), 100.0), np.ones((K, G)))
        return time.perf_counter() - t0, n_lp

    def _check_same_system(self, data):
        """The repair and dispatch read `data`, the cut reads `gep`: they must describe one system."""
        s = self.system
        f_lb, f_ub = line_bounds(data)
        pairs = {"variable costs": (s.V, data.cost_vec), "VOLL": (s.voll, data.pVOLL),
                 "generator nodes": (s.M, data.node_to_gen_mask), "lines": (s.A, data.lineflow_mask),
                 "import limits": (s.f_lb, f_lb), "export limits": (s.f_ub, f_ub)}
        bad = [k for k, (x, y) in pairs.items() if not np.allclose(np.asarray(x, dtype=float), _np(y))]
        if bad:
            raise ValueError(f"The operational problem and the GEP instance differ in: {', '.join(bad)}.")

    def __call__(self, D, apmax, u):
        """Every block at its investment: D [K, B, N], apmax [K, B, G], u [K, G] (numpy).

        Returns U [K] and L [K] (upper and lower bound on each block's cost), slopes [K, G] (gamma: the cut is
        theta_b >= L_b + slopes_b (u' - u_b)), lam [K, B, N] (the dispatch's node prices), times {stage: s}
        and stats: the share of hours the repair scaled (beta_t < 1), of blocks it scaled (k* < 1), of
        node-blocks that needed the node LP, and of blocks whose cut took the node prices."""
        K = D.shape[0]
        u = np.asarray(u, dtype=float)
        cap = apmax * u[:, None, :]
        t = {}
        #! On a GPU the kernels run asynchronously: wait for them before reading the clock, or a stage's time would
        #! land in whichever later stage first copies a result back to the CPU.
        sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)
        with torch.no_grad():
            t0 = time.perf_counter()
            X = torch.as_tensor(np.concatenate([D.reshape(K, -1), cap.reshape(K, -1), self.system.rho(u)], axis=1),
                                dtype=torch.float64, device=self.device)
            Dt, capt, rhot = self.net.split(X)
            f0 = self.net(X)[0]
            sync()
            t["network"] = time.perf_counter() - t0          # with the copy of the blocks to the device
            t0 = time.perf_counter()
            if self.polish_sweeps:
                f0 = self.polish(self.net.hours(Dt, capt), f0.reshape(K * self.B, -1),
                                 self.polish_sweeps)[0].reshape(f0.shape)
            sync()
            t["polish"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            rep = self.pipe.repair(f0, Dt, capt, rhot)
            sync()
            t["repair"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            out = self.pipe.dispatch(Dt - rep["imp2"], Dt, capt, rhot)
            sync()
            t["dispatch"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            L, slopes, node_prices = pipeline_bound(self.system, self.recovery, {**rep, **out}, D, apmax, u,
                                                    prices=self.cut_prices, step_price=self.step_price)
            sync()
            t["cut"] = time.perf_counter() - t0
        share = lambda x: float(x.sum()) / x.numel()          # boolean masks; no float64 cast
        stats = {"hours_scaled": share(rep["beta"] < 1), "blocks_scaled": share(rep["k"] < 1),
                 "node_lp_share": share(out["lp"]), "node_price_share": node_prices}
        return dict(U=out["U"].cpu().numpy(), L=L, slopes=slopes, lam=out["lam"].cpu().numpy(), times=t, stats=stats)
