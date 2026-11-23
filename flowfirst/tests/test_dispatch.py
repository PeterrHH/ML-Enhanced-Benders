"""Checks of the dispatch with fixed flows (flowfirst/dispatch.py, the paper's Section 13.3) and of the
training signal (Section 13.4), on the 3-node B = 4 block set.

Run from the repo root: venv/bin/python3 -m pytest flowfirst/tests/test_dispatch.py
"""
import os
import pickle
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.getcwd())
torch.set_default_dtype(torch.float64)

from flowfirst.block import BlockLadder, BlockSystem  # noqa: E402
from flowfirst.dataset import load_or_create  # noqa: E402
from flowfirst.dispatch import BlockPipeline, NodeLP, pipeline_bound  # noqa: E402
from flowfirst.rampdp import RampDP  # noqa: E402
from flowfirst.TimeExpandedGNN import build_time_expanded, ramp_frac  # noqa: E402
from flowfirst.train import line_bounds  # noqa: E402
import solver_backend as sb  # noqa: E402

BLOCKS = "data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl"
CONFIG = "flowfirst/configs/config-3node-blockhours.json"
GNN = {"gnn_hidden": 32, "gnn_rounds": 3, "gnn_no_id_embed": False, "gnn_layernorm": False, "gnn_antisym": False}


@pytest.fixture(scope="module")
def setting():
    if not os.path.exists(BLOCKS):
        pytest.skip(f"{BLOCKS} not built")
    data, _ = load_or_create(CONFIG)
    ds = pickle.load(open(BLOCKS, "rb"))
    B, N, G, L = ds.ramp_block_hours_, ds.num_n, ds.num_g, ds.num_l
    idx = np.arange(1500)
    X = ds.X[idx]
    D, cap, rho = X[:, :B * N].reshape(-1, B, N), X[:, B * N:B * (N + G)].reshape(-1, B, G), X[:, B * (N + G):]
    f_opt = ds.opt_targets["y_operational"][idx].reshape(-1, B, G + L + N)[..., G:G + L]
    f_lb, f_ub = line_bounds(data)
    g = torch.Generator().manual_seed(0)
    f_rand = f_lb + (f_ub - f_lb) * torch.sigmoid(3 * torch.randn(len(idx), B, L, generator=g))
    bi = ds.block_info
    return dict(data=data, ds=ds, X=X, D=D, cap=cap, rho=rho, f_opt=f_opt, f_rand=f_rand,
                Q=ds.opt_targets["obj"].numpy()[idx], apmax=bi["apmax"][idx], u=bi["u"][idx],
                system=BlockSystem.from_operational(ds, ds.ramp_limits(), B),
                pipe=BlockPipeline(data, ramp_frac(ds), B))


def test_node_lp_toy():
    """The toy of the DP tests as a node LP: nuclear (cost 1, 60 MW, ramp 10) and solar (cost 0), demand 50.
    Nuclear 50, 40, 40, 50 with 10 MW of solar spilled in hours 2-3: cost 180, prices 2, 0, 0, 2."""
    lp = NodeLP([1.0, 0.0], 100.0, [0], 4, copies=3, solver="gurobi",
                options=sb.solver_options("gurobi", threads=1, seed=0, lp_optimality_tol=1e-9, feasibility_tol=1e-9))
    cap = np.array([[[60, 0], [60, 20], [60, 20], [60, 0]]], dtype=float)
    p, md, lam, nu_up, nu_dn = lp.solve(cap, np.full((1, 4), 50.0), np.array([[10.0]]), np.full((1, 4), 50.0))
    assert p[0, :, 0].tolist() == pytest.approx([50, 40, 40, 50], abs=1e-7)
    assert (p[0] @ np.array([1.0, 0.0])).sum() + 100 * md.sum() == pytest.approx(180.0, abs=1e-7)
    assert lam[0].tolist() == pytest.approx([2, 0, 0, 2], abs=1e-7)
    assert nu_dn[0, 0, 0] == pytest.approx(1.0, abs=1e-7) and nu_up[0, 2, 0] == pytest.approx(1.0, abs=1e-7)


def test_exact_flows_give_the_block_optimum(setting):
    """On the exact block LP's flows the repair changes nothing and the dispatch costs exactly Q*."""
    s = setting
    res = s["pipe"](s["f_opt"], s["D"], s["cap"], s["rho"])
    assert torch.equal(res["f2"], s["f_opt"])
    assert np.allclose(res["U"].numpy(), s["Q"], rtol=1e-10, atol=1e-8)


def test_random_flows_end_feasible(setting):
    """Random flows: the dispatch meets every row of the block LP and costs at least Q*."""
    s = setting
    res = s["pipe"](s["f_rand"], s["D"], s["cap"], s["rho"])
    viol = s["system"].max_violation(res["p"].numpy(), res["f2"].numpy(), res["md"].numpy(), s["D"].numpy(),
                                     s["apmax"], s["u"])
    assert viol.max() <= 1e-8
    assert (res["U"].numpy() >= s["Q"] - 1e-9 * np.abs(s["Q"])).all()
    assert res["lp"].any() and not res["lp"].all()


def test_screen_and_node_lp_are_the_node_optimum(setting):
    """The screen + node LP cost equals solving every node-block by LP and the exact node program (one
    traditional unit per node on 3 nodes)."""
    s = setting
    res = s["pipe"](s["f_rand"], s["D"], s["cap"], s["rho"])
    r = res["r"].detach()
    disp = s["pipe"].dispatch
    screen = disp.screen
    disp.screen = lambda *a: screen(*a)[:3] + (torch.ones_like(screen(*a)[3]),)
    try:
        all_lp = disp(r, s["D"], s["cap"], s["rho"])
    finally:
        disp.screen = screen
    assert torch.allclose(all_lp["U"], res["U"], rtol=1e-10)
    dp = RampDP.from_data(s["data"], ramp_frac(s["ds"]))
    out = dp(torch.clamp(r, min=0), s["cap"], s["rho"], s["D"], hard=True)
    assert out["ok"].all() and torch.allclose(out["cost"], res["U"], rtol=1e-10)


def test_cost_gradient_is_the_price_difference(setting):
    """The training signal: autograd of `cost` along a random direction of the flows equals the central
    difference of U, on the blocks where the step does not cross a kink (all but a few)."""
    s = setting
    f0 = (0.5 * (s["f_rand"] + s["f_opt"])).clone().requires_grad_(True)
    res = s["pipe"](f0, s["D"], s["cap"], s["rho"])
    res["cost"].sum().backward()
    d = torch.randn(f0.shape, generator=torch.Generator().manual_seed(4))
    eps = 1e-4
    with torch.no_grad():
        up = s["pipe"](f0 + eps * d, s["D"], s["cap"], s["rho"])["U"]
        dn = s["pipe"](f0 - eps * d, s["D"], s["cap"], s["rho"])["U"]
    fd, an = ((up - dn) / (2 * eps)).numpy(), (f0.grad * d).sum(dim=(1, 2)).numpy()
    ok = np.abs(fd - an) <= 1e-6 * (1 + np.abs(fd))
    assert ok.mean() >= 0.99
    lp = res["lp"].any(dim=1).numpy()
    assert lp.any() and ok[lp].mean() >= 0.99


def test_cut_is_a_lower_bound(setting):
    """pipeline_bound gives L <= Q* on every block (any prices give a valid dual)."""
    s = setting
    res = s["pipe"](s["f_rand"][:300], s["D"][:300], s["cap"][:300], s["rho"][:300])
    rec = BlockLadder(s["system"], s["data"]).recovery
    L, slopes, _ = pipeline_bound(s["system"], rec, res, s["D"][:300].numpy(), s["apmax"][:300], s["u"][:300])
    Q = s["Q"][:300]
    assert (L <= Q + 1e-6 * np.maximum(1, np.abs(Q))).all() and slopes.shape == (300, s["ds"].num_g)


def test_training_step_reaches_the_weights(setting):
    """One forward/backward of the paper's loss (no optimiser step): the gradient reaches the flow readout and
    the cross-hour connections, and is finite."""
    s = setting
    X = s["X"][:256]
    net = build_time_expanded(GNN, s["data"], s["ds"], X)
    res = s["pipe"](net(X)[0], *net.split(X))
    v = torch.stack([res["v_imp"], res["v_exp"], res["v_ramp"]], dim=1)
    (res["cost"] + v @ torch.ones(3) + 0.005 * (v ** 2).sum(dim=1)).mean().backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert net.hourly.readout[-1].weight.grad.abs().sum() > 0
    assert net.tech_to_node[0][-1].weight.grad.abs().sum() > 0
