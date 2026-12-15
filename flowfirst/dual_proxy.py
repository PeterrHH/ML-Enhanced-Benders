"""Learned block dual (paper Section 13.4): the bound q_b, the two dual readouts, and refinements at inference.

The block network (a trained Time-Expanded GNN, frozen) gives hidden states for every node-hour h, line-hour e,
slow-unit-hour g and ramp edge r (`TimeExpandedGNN.states`). Two readouts on top of them predict

  lam [K, B, N]       node prices (price convention: positive, d cost / d demand), and
  eta [K, B-1, S]     net ramp multipliers nu_up - nu_dn of the slow units, row j = the step from hour j to
                      hour j+1 (0-based), the same row order as BlockSystem's nu_up / nu_dn.

Every other multiplier is completed in closed form (eq. 5), so any (lam, eta) is dual feasible and q_b(lam, eta)
(eq. 6) is a valid lower bound on the block's optimal cost; `DualBound` computes it, exactly (tau = 0) or smoothed
(eq. 9, tau > 0), which is what the readouts are trained on. The exact value equals `BlockSystem.dual_bound` with
nu_up = eta^+, nu_dn = eta^- on the slow units and 0 elsewhere.

Units: the data's (costs and VOLL in k EUR/MWh, power in MW).
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linprog


def _t(x, **kw):
    return torch.as_tensor(np.asarray(x, dtype=float), **kw)


class DualBound(nn.Module):
    """q_b(lam, eta) of eq. (6), or its smoothed version (9), batched over blocks.

    Args:
        system: a BlockSystem (costs V, VOLL, unit nodes, line ends and limits).
        slow: generator index of each slow unit [S] (the network's `slow` buffer).
    """

    def __init__(self, system, slow):
        super().__init__()
        self.register_buffer("V", _t(system.V))
        self.register_buffer("gen_node", torch.as_tensor(np.asarray(system.gen_node), dtype=torch.long))
        self.register_buffer("l_from", torch.as_tensor(np.asarray(system.fr), dtype=torch.long))
        self.register_buffer("l_to", torch.as_tensor(np.asarray(system.to), dtype=torch.long))
        self.register_buffer("f_ub", _t(system.f_ub))                         # export limit F_exp
        self.register_buffer("f_imp", _t(-np.asarray(system.f_lb)))           # import limit F_imp >= 0
        self.register_buffer("slow", torch.as_tensor(slow, dtype=torch.long).flatten())
        self.register_buffer("levels", torch.unique(_t(system.V)))           # c_1 < ... < c_C
        self.register_buffer("node_of_gen", _t(np.asarray(system.M)))        # [N, G]
        self.voll = float(system.voll)
        self.N, self.G = self.node_of_gen.shape

    @property
    def spread(self):
        """c_C - c_1: the scale of the price offsets and of eta."""
        return float(self.levels[-1] - self.levels[0])

    def full_eta(self, eta):
        """[K, B-1, S] -> [K, B-1, G], zero for units that are not slow."""
        w = eta.new_zeros(eta.shape[:2] + (self.G,))
        return w.index_copy(2, self.slow, eta)

    def forward(self, lam, eta, D, cap, rho, tau=0.0):
        """q_b [K] for prices lam [K, B, N], eta [K, B-1, S], demand D [K, B, N], available capacity cap [K, B, G]
        and ramp room rho [K, G]. tau = 0: the exact bound (6); tau > 0: the smoothed bound (9), at most q_b."""
        w = self.full_eta(eta)
        z = w.new_zeros(w.shape[0], 1, self.G)
        w_in, w_out = torch.cat([z, w], dim=1), torch.cat([w, z], dim=1)     # edge into / out of hour t
        m = lam[:, :, self.gen_node] - self.V - w_in + w_out                  # generator margin, eq. (4)
        dl = lam[:, :, self.l_to] - lam[:, :, self.l_from]                          # Delta lambda of every line
        eta_rho = rho[:, None, self.slow]                                     # [K, 1, S]
        if tau > 0:
            soft = lambda x: tau * F.softplus(x / tau)
            demand = -tau * torch.logaddexp(-lam / tau, lam.new_tensor(-self.voll / tau))
            lines = soft(dl) * self.f_ub + soft(-dl) * self.f_imp
            capr = soft(m) * cap
            ramp = torch.sqrt(eta ** 2 + tau ** 2) * eta_rho
        else:
            demand = torch.clamp(lam, max=self.voll)
            lines = torch.relu(dl) * self.f_ub + torch.relu(-dl) * self.f_imp
            capr = torch.relu(m) * cap
            ramp = eta.abs() * eta_rho
        return (demand * D).sum((1, 2)) - lines.sum((1, 2)) - capr.sum((1, 2)) - ramp.sum((1, 2))

    # ------------------------------------------------------------------ features of the price readout
    def copper_plate_price(self, D, cap):
        """lam_cp [K, B]: the merit-order price of each hour with no lines and no ramps (all units sorted by cost
        fill the total demand), VOLL if demand exceeds the capacity."""
        order = torch.argsort(self.V)
        cum = torch.cumsum(cap[:, :, order], dim=2)
        k = (cum < D.sum(dim=2, keepdim=True)).sum(dim=2)                     # first unit whose cumulative cap covers D
        price = torch.cat([self.V[order], self.V.new_tensor([self.voll])])
        return price[k]

    def level_index(self, price):
        """Index of each price among the C+1 levels (c_1..c_C, VOLL); C for VOLL."""
        lv = torch.cat([self.levels, self.levels.new_tensor([self.voll])])
        return torch.argmin((price[..., None] - lv).abs(), dim=-1)

    def adequacy(self, D, cap):
        """Local margin [K, B, N] (capacity at the node + largest possible import - demand) and system margin
        [K, B] (all capacity - all demand), both divided by the hour's total demand."""
        tot = D.sum(dim=2).clamp_min(1e-6)
        imp = torch.zeros(self.N, dtype=D.dtype, device=D.device)
        imp = imp.index_add(0, self.l_to, self.f_ub).index_add(0, self.l_from, self.f_imp)
        local = cap @ self.node_of_gen.T + imp - D
        system = cap.sum(dim=2) - D.sum(dim=2)
        return local / tot[..., None], system / tot

    def copper_plate_cost(self, D, cap, rho):
        """q_b at lam = lam_cp at every node and eta = 0: the optimal cost without line limits and ramps [K]."""
        lam = self.copper_plate_price(D, cap)[:, :, None].expand_as(D)
        eta = D.new_zeros(D.shape[0], D.shape[1] - 1, len(self.slow))
        return self(lam, eta, D, cap, rho)


def _mlp(i, h, o):
    net = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class DualReadouts(nn.Module):
    """The two dual readouts of Section 13.4.6 on a Time-Expanded GNN's states.

    Node readout, per node-hour, input [h(n,t), mean_n h(., t), local and system margin, one-hot of lam_cp]
    + (line_states) the summed states of the lines into and out of the node, Sum e_in and Sum e_out
    + (n_extra > 0) extra per-node-hour features, e.g. `flow_features` of the frozen run:
      head="split" (eqs. 15-16): C+2 logits, a scarcity gate a, level logits z over the C cost levels and an
          offset o; lam = (1-s) (sum_k softmax(z)_k c_k + delta tanh(o)) + s VOLL, s = 1[sigmoid(a) >= 1/2]
          with a straight-through gradient; delta = c_C - c_1.
      head="regression" (eq. 14): one output d; lam = min(lam_cp + (c_C - c_1) d, VOLL).
    Ramp readout, per ramp edge, input [r(s, t), g(s, t-1), g(s, t)]: eta = (c_C - c_1) u.

    Last layers start at zero and fixed priors are added: kappa0 on the copper-plate level, and +gate_prior on the
    gate where scarcity is expected, -gate_prior elsewhere. gate_mode="hour" expects scarcity in the hours whose
    copper-plate price is VOLL (the whole system is short); gate_mode="node" also at the node-hours whose local
    margin is negative (the node cannot cover its demand even with every line importing at its limit).

    line_mask: (A_in, A_out) [N, L] incidence of the lines into / out of each node (TimeExpandedGNN.hourly.A_in /
    A_out); needed when line_states.
    """

    HEADS = ("split", "regression")
    GATE_MODES = ("hour", "node")

    def __init__(self, bound, hidden, head="split", kappa0=5.0, gate_prior=4.0, gate_mode="hour",
                 line_states=False, line_mask=None, n_extra=0):
        super().__init__()
        if head not in self.HEADS:
            raise ValueError(f"head must be one of {self.HEADS}, got {head!r}")
        if gate_mode not in self.GATE_MODES:
            raise ValueError(f"gate_mode must be one of {self.GATE_MODES}, got {gate_mode!r}")
        self.bound, self.head, self.kappa0, self.gate_prior = bound, head, float(kappa0), float(gate_prior)
        self.gate_mode, self.line_states, self.n_extra = gate_mode, bool(line_states), int(n_extra)
        if self.line_states:
            if line_mask is None:
                raise ValueError("line_states needs line_mask = (A_in, A_out)")
            self.register_buffer("A_in", torch.as_tensor(line_mask[0], dtype=torch.get_default_dtype()))
            self.register_buffer("A_out", torch.as_tensor(line_mask[1], dtype=torch.get_default_dtype()))
        C = len(bound.levels)
        width = 2 * hidden + 2 + C + 1 + (2 * hidden if self.line_states else 0) + self.n_extra
        self.node = _mlp(width, hidden, C + 2 if head == "split" else 1)
        self.ramp = _mlp(3 * hidden, hidden, 1)

    def forward(self, states, D, cap, extra=None):
        """states = TimeExpandedGNN.states(X); extra [K, B, N, n_extra] if n_extra > 0. Returns dict lam [K, B, N],
        eta [K, B-1, S], and for the split head lam_norm [K, B, N] (the normal price), gate [K, B, N] (1 where the
        price is VOLL) and gate_logit [K, B, N] (a, prior included)."""
        h, e, g, r = states
        K, B, N = D.shape
        b = self.bound
        H = h.shape[-1]
        lam_cp = b.copper_plate_price(D, cap)                                  # [K, B]
        lv = b.level_index(lam_cp)                                             # [K, B] in 0..C
        C = len(b.levels)
        onehot = F.one_hot(lv, C + 1).to(h.dtype)
        local, system = b.adequacy(D, cap)
        parts = []
        if self.line_states:
            A_in, A_out = self.A_in.to(e.dtype), self.A_out.to(e.dtype)
            parts += [torch.einsum("nl,blh->bnh", A_in, e).reshape(K, B, N, H),
                      torch.einsum("nl,blh->bnh", A_out, e).reshape(K, B, N, H)]
        if self.n_extra:
            if extra is None or extra.shape[-1] != self.n_extra:
                raise ValueError(f"this head reads {self.n_extra} extra features per node-hour; pass extra")
            parts.append(extra.to(h.dtype))
        h = h.reshape(K, B, N, H)
        x = torch.cat([h, h.mean(dim=2, keepdim=True).expand_as(h), local[..., None].to(h.dtype),
                       system[:, :, None, None].expand(K, B, N, 1).to(h.dtype),
                       onehot[:, :, None, :].expand(K, B, N, C + 1)] + parts, dim=-1)
        out = self.node(x).to(D.dtype)
        spread = b.spread
        res = {}
        if self.head == "split":
            scarce = (lv == C)[:, :, None].expand(K, B, N)                     # copper plate already sheds
            if self.gate_mode == "node":
                scarce = scarce | (local < 0)                                  # the node must shed
            a = out[..., 0] + torch.where(scarce, self.gate_prior, -self.gate_prior)
            z = out[..., 1:C + 1] + self.kappa0 * onehot[:, :, None, :C].to(D.dtype)
            lam_norm = (torch.softmax(z, dim=-1) * b.levels).sum(-1) + spread * torch.tanh(out[..., C + 1])
            soft = torch.sigmoid(a)
            hard = (soft >= 0.5).to(D.dtype)
            s = hard + soft - soft.detach()                                    # straight-through gate
            res.update(lam=(1 - s) * lam_norm + s * b.voll, lam_norm=lam_norm, gate=hard, gate_logit=a)
        else:
            res["lam"] = torch.clamp(lam_cp[:, :, None] + spread * out[..., 0], max=b.voll)
        u = self.ramp(torch.cat([r, g[:, :-1], g[:, 1:]], dim=-1)).squeeze(-1)
        res["eta"] = spread * u.to(D.dtype)
        return res


FLOW_FEATURES = ("shed share of the frozen dispatch", "share of the node's lines at a limit")


@torch.no_grad()
def features_from(net, res, D, tol=1e-2):
    """FLOW_FEATURES [K, B, N, 2] from a BlockPipeline result `res` on demand D [K, B, N]:
      0  unserved demand / demand of the frozen run's dispatch (0 to 1; > 0 means it sheds there),
      1  share of the node's lines whose repaired flow f2 is within `tol` of its range from a limit (the
         congestion rule of flowfirst.dual.DualRecovery)."""
    hn = net.hourly
    inc = (hn.A_in + hn.A_out).to(D.dtype)                                    # [N, L] lines at each node
    rng = (hn.f_ub - hn.f_lb).clamp_min(1e-9)
    f = res["f2"].to(D.dtype)
    at_limit = (((f - hn.f_lb) / rng < tol) | ((hn.f_ub - f) / rng < tol)).to(D.dtype)     # [K, B, L]
    congested = (at_limit @ inc.T) / inc.sum(dim=1).clamp_min(1.0)
    shed = (res["md"].to(D.dtype) / D.clamp_min(1e-9)).clamp(0.0, 1.0)
    return torch.stack([shed, congested], dim=-1)


@torch.no_grad()
def flow_features(net, pipe, X, chunk=1024):
    """features_from on block rows X, running the frozen run's pipeline `pipe` (a flowfirst.dispatch.BlockPipeline
    for the run's data) in chunks of `chunk` blocks."""
    out = []
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk]
        D, cap, rho = net.split(x)
        out.append(features_from(net, pipe(net(x)[0], D, cap, rho), D))
    return torch.cat(out)


def predict(net, head, X, extra=None):
    """The readouts on block rows X (no gradient): the dict of DualReadouts.forward."""
    D, cap, _ = net.split(X)
    with torch.no_grad():
        return head(net.states(X), D, cap, extra)


# ---------------------------------------------------------------------- refinements at inference
def eta_repair(bound, lam, D, cap, rho, chunk=4000):
    """The best eta for fixed prices (Proposition 6), numpy in and out: lam [K, B, N], cap [K, B, G], rho [K, G]
    -> eta [K, B-1, S].

    For fixed lam, eta of slow unit s enters q_b only through its own capacity and ramp rents, whose minimum is
    the profit of the unit as a price-taker, max sum_t (lam_t - V) p_t s.t. 0 <= p_t <= cap_t,
    |p_t - p_{t-1}| <= rho; the minimiser is that LP's ramp multipliers nu_up - nu_dn. All K*S unit LPs of a
    chunk are solved as one block-diagonal LP (HiGHS)."""
    lam, cap, rho = (np.asarray(x, dtype=float) for x in (lam, cap, rho))
    K, B, _ = lam.shape
    slow = bound.slow.cpu().numpy()
    node = bound.gen_node.cpu().numpy()[slow]
    V = bound.V.cpu().numpy()[slow]
    S = len(slow)
    c = (lam[:, :, node] - V).transpose(0, 2, 1).reshape(K * S, B)            # profit per MW, unit-major
    ub = cap[:, :, slow].transpose(0, 2, 1).reshape(K * S, B)
    rr = np.repeat(rho[:, slow].reshape(K * S, 1), B - 1, axis=1)
    diff = sp.diags([-np.ones(B - 1), np.ones(B - 1)], [0, 1], shape=(B - 1, B))   # p_{t+1} - p_t
    A1 = sp.vstack([diff, -diff]).tocsr()                                     # up rows, then down rows
    eta = np.zeros((K * S, B - 1))
    for s0 in range(0, K * S, chunk):
        n = min(chunk, K * S - s0)
        A = sp.kron(sp.identity(n), A1, format="csr")
        b = np.concatenate([np.concatenate([x, x]) for x in rr[s0:s0 + n]])
        bounds = np.stack([np.zeros(n * B), ub[s0:s0 + n].ravel()], axis=1)
        res = linprog(-c[s0:s0 + n].ravel(), A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"unit price-taker LPs failed: {res.message}")
        nu = -res.ineqlin.marginals.reshape(n, 2, B - 1)                       # d profit / d rhs >= 0
        eta[s0:s0 + n] = nu[:, 0] - nu[:, 1]
    return eta.reshape(K, S, B - 1).transpose(0, 2, 1)


@torch.no_grad()
def gate_refine(bound, lam_norm, gate, eta, D, cap, rho, rounds=10):
    """Greedy gate flips (split head): per block, flip the single node-hour gate that raises the exact q most,
    as long as one does, at most `rounds` times. Returns (lam, gate, q). Torch tensors in and out."""
    gate = gate.clone()
    voll = bound.voll
    price = lambda gt: (1 - gt) * lam_norm + gt * voll
    q = bound(price(gate), eta, D, cap, rho)
    K, B, N = gate.shape
    for _ in range(rounds):
        best_q, best_i = q.clone(), torch.full((K,), -1, dtype=torch.long, device=q.device)
        for i in range(B * N):
            t, n = divmod(i, N)
            trial = gate.clone()
            trial[:, t, n] = 1 - trial[:, t, n]
            qi = bound(price(trial), eta, D, cap, rho)
            better = qi > best_q + 1e-12
            best_q, best_i = torch.where(better, qi, best_q), torch.where(better, i, best_i)
        k = torch.nonzero(best_i >= 0).flatten()
        if not len(k):
            break
        t, n = best_i[k] // N, best_i[k] % N
        gate[k, t, n] = 1 - gate[k, t, n]
        q = best_q
    return price(gate), gate, q


def ascent_polish(bound, lam, eta, D, cap, rho, steps=50, tau=5e-4, lr=1e-3):
    """Adam on the smoothed bound in (lam, eta), keeping per block the iterate with the best exact q.
    Every iterate is a valid bound, so the result can only be better. Returns (lam, eta, q)."""
    lam_v = lam.detach().clone().requires_grad_(True)
    eta_v = eta.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([lam_v, eta_v], lr=lr)
    with torch.no_grad():
        best_q = bound(lam_v, eta_v, D, cap, rho)
    best_lam, best_eta = lam_v.detach().clone(), eta_v.detach().clone()
    for _ in range(steps):
        opt.zero_grad()
        (-bound(lam_v, eta_v, D, cap, rho, tau=tau).sum()).backward()
        opt.step()
        with torch.no_grad():
            q = bound(lam_v, eta_v, D, cap, rho)
            better = q > best_q
            best_q = torch.where(better, q, best_q)
            best_lam[better], best_eta[better] = lam_v[better], eta_v[better]
    return best_lam, best_eta, best_q


def load_dual(run_dir, device="cpu", weights="model_best.pt"):
    """A flowfirst/train_dual.py run: (frozen primal network, DualReadouts, DualBound, block set path).
    If head.n_extra > 0 the readouts need `flow_features(net, pipe, X)` as `extra` (see `predict`)."""
    import json
    import pickle
    from pathlib import Path

    from flowfirst.block import BlockSystem
    from flowfirst.TimeExpandedGNN import load_time_expanded

    a = json.load(open(Path(run_dir) / "args.json"))
    ds = pickle.load(open(a["block_data"], "rb"))
    net = load_time_expanded(a["primal_run"], ds, ds, weights=a["primal_weights"], device=device)
    net.requires_grad_(False)
    system = BlockSystem.from_operational(ds, ds.ramp_limits(), ds.ramp_block_hours_)
    bound = DualBound(system, net.slow.cpu()).to(device)
    head = build_readouts(a, bound, net).to(device)
    head.load_state_dict(torch.load(Path(run_dir) / weights, map_location=device, weights_only=True))
    return net, head.eval(), bound, a["block_data"]


def build_readouts(a, bound, net):
    """DualReadouts for a train_dual run's args `a` (dict). Runs from before a setting existed get its old default."""
    line_states = bool(a.get("line_states", False))
    return DualReadouts(bound, a["hidden"], a["head"], a["kappa0"], gate_mode=a.get("gate_prior", "hour"),
                        line_states=line_states,
                        line_mask=(net.hourly.A_in.cpu(), net.hourly.A_out.cpu()) if line_states else None,
                        n_extra=len(FLOW_FEATURES) if a.get("flow_features", False) else 0)
