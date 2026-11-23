"""Checks of the flow repair (flowfirst/repair.py, the paper's Section 13.2) on the 3-node B = 4 block set.

Run from the repo root: venv/bin/python3 -m pytest flowfirst/tests/test_repair.py
"""
import os
import pickle
import sys

import pytest
import torch

sys.path.insert(0, os.getcwd())
torch.set_default_dtype(torch.float64)

from flowfirst.dataset import load_or_create  # noqa: E402
from flowfirst.dispatch import NodeDispatch  # noqa: E402
from flowfirst.repair import FlowRepair  # noqa: E402
from flowfirst.TimeExpandedGNN import ramp_frac  # noqa: E402
from flowfirst.train import line_bounds  # noqa: E402

BLOCKS = "data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl"
CONFIG = "flowfirst/configs/config-3node-blockhours.json"


@pytest.fixture(scope="module")
def setting():
    if not os.path.exists(BLOCKS):
        pytest.skip(f"{BLOCKS} not built")
    data, _ = load_or_create(CONFIG)
    ds = pickle.load(open(BLOCKS, "rb"))
    B, N, G, L = ds.ramp_block_hours_, ds.num_n, ds.num_g, ds.num_l
    X = ds.X[:2000]
    D, cap, rho = X[:, :B * N].reshape(-1, B, N), X[:, B * N:B * (N + G)].reshape(-1, B, G), X[:, B * (N + G):]
    f_opt = ds.opt_targets["y_operational"][:2000].reshape(-1, B, G + L + N)[..., G:G + L]
    f_lb, f_ub = line_bounds(data)
    g = torch.Generator().manual_seed(0)
    f_rand = f_lb + (f_ub - f_lb) * torch.sigmoid(3 * torch.randn(X.shape[0], B, L, generator=g))
    return dict(data=data, ds=ds, D=D, cap=cap, rho=rho, f_opt=f_opt, f_rand=f_rand,
                repair=FlowRepair(data, ramp_frac(ds), B))


def path_exists(rep, f, D, cap, rho):
    """Lemma of Section 13.2 directly: the lowest path p_t = max_s (pmin_s - rho |t - s|) fits under pmax."""
    P_ren, _, C, rho_T = rep.aggregate(cap, rho)
    r = D - rep.imports(f)
    pmin, pmax = torch.clamp(r - D - P_ren, min=0), torch.minimum(C, r)
    t = torch.arange(D.shape[1], dtype=f.dtype)
    gap = (t[:, None] - t[None, :]).abs()
    path = (pmin[:, None] - rho_T[:, None, None, :] * gap[None, :, :, None]).amax(dim=2)
    return ((path <= pmax + 1e-9) & (pmax >= -1e-9)).flatten(1).all(dim=1)


def test_every_hour_pair_can_bind_on_three_nodes(setting):
    """French nuclear ramps 0.2 of its unit per hour: pairs up to 1/0.2 - 1 = 4 > B - 1 hours apart can bind."""
    assert setting["repair"].max_gap == setting["ds"].ramp_block_hours_ - 1


def test_rows_hold_exactly_when_a_dispatch_exists(setting):
    """With one traditional unit per node the rows (45) are necessary and sufficient (eq. 44)."""
    rep, s = setting["repair"], setting
    for f in (s["f_rand"], rep(s["f_rand"], s["D"], s["cap"], s["rho"])["f1"], s["f_opt"]):
        rows_ok = rep.max_row_violation(f, s["D"], s["cap"], s["rho"]) <= 1e-9
        assert torch.equal(rows_ok, path_exists(rep, f, s["D"], s["cap"], s["rho"]))


def test_random_flows_end_feasible(setting):
    """Whatever the flows, f2 meets every row (45), and both factors lie in [0, 1]."""
    rep, s = setting["repair"], setting
    out = rep(s["f_rand"], s["D"], s["cap"], s["rho"])
    assert rep.max_row_violation(s["f_rand"], s["D"], s["cap"], s["rho"]).max() > 100     # the test has work to do
    assert rep.max_row_violation(out["f2"], s["D"], s["cap"], s["rho"]).max() <= 1e-9
    assert path_exists(rep, out["f2"], s["D"], s["cap"], s["rho"]).all()
    assert ((out["beta"] >= 0) & (out["beta"] <= 1)).all() and ((out["k"] >= 0) & (out["k"] <= 1)).all()
    assert (out["beta"] < 1).any()


def test_feasible_flows_pass_unchanged(setting):
    """The exact block LP's flows break no row (up to rounding): beta = k = 1 and no violation."""
    rep, s = setting["repair"], setting
    out = rep(s["f_opt"], s["D"], s["cap"], s["rho"])
    assert torch.equal(out["f2"], s["f_opt"])
    assert (out["beta"] == 1).all() and (out["k"] == 1).all()
    for k in ("v_imp", "v_exp", "v_ramp"):
        assert out[k].max() <= 1e-9


def test_step2_example(setting):
    """The paper's example: a node with demand 1000 MW that imports 1500 MW sets beta_t = 2/3."""
    data, rep = setting["data"], setting["repair"]
    A = data.lineflow_mask
    N, L = A.shape
    B, G = rep.B, data.num_g
    D = torch.full((1, B, N), 1e5)
    D[0, 1, 0] = 1000.0
    cap = torch.full((1, B, G), 1e5)
    rho = torch.full((1, G), 1e5)
    f = torch.zeros(1, B, L)
    into0 = [l for l in range(L) if A[0, l] != 0]
    for l in into0:                                     # every line at node 0 carries 1500 / n into it
        f[0, 1, l] = float(A[0, l]) * 1500.0 / len(into0)
    out = rep(f, D, cap, rho)
    assert rep.imports(f)[0, 1, 0].item() == pytest.approx(1500.0)
    assert out["beta"][0].tolist() == pytest.approx([1.0, 2.0 / 3.0, 1.0, 1.0], rel=1e-8)
    assert out["v_imp"].item() == pytest.approx(500.0)


def test_gradient_through_the_repair(setting):
    """Autograd through beta_t and k* equals finite differences (blocks where both factors act)."""
    rep, s = setting["repair"], setting
    out = rep(s["f_rand"], s["D"], s["cap"], s["rho"])
    idx = torch.nonzero((out["k"] < 1) & (out["beta"] < 1).any(dim=1)).flatten()[:6]
    assert len(idx) > 0
    w = torch.randn(len(idx), *s["f_rand"].shape[1:], generator=torch.Generator().manual_seed(2))
    D, cap, rho = s["D"][idx], s["cap"][idx], s["rho"][idx]
    fn = lambda f: (w * rep(f, D, cap, rho)["f2"]).sum()
    assert torch.autograd.gradcheck(fn, (s["f_rand"][idx].clone().requires_grad_(True),), eps=1e-6, atol=1e-5)


def test_several_traditional_units_stay_feasible(setting):
    """Every technology made traditional (two per node, one with hourly-varying capacity, ramp 0.3 of its
    largest capacity): the aggregate rows still guarantee a dispatch, which the node LP then finds."""
    data, ds, s = setting["data"], setting["ds"], setting
    G = data.num_g
    frac = torch.full((G,), 0.3)
    rho = 0.3 * s["cap"].amax(dim=1)
    rep, disp = FlowRepair(data, frac, ds.ramp_block_hours_), NodeDispatch(data, frac, ds.ramp_block_hours_)
    D, cap = s["D"][:600], s["cap"][:600]
    out = rep(s["f_rand"][:600], D, cap, rho[:600])
    r = D - out["imp2"]
    d = disp(r, D, cap, rho[:600])
    p, md = d["p"], d["md"]
    assert d["lp"].any()
    step = (p[:, 1:] - p[:, :-1]).abs() - rho[:600, None, :]
    assert step.max() <= 1e-6
    assert p.min() >= -1e-7 and (p - cap).max() <= 1e-6 and md.min() >= -1e-7 and (md - D).max() <= 1e-6
    balance = p @ data.node_to_gen_mask.T.to(p.dtype) + md - torch.clamp(r, min=0)
    assert balance.abs().max() <= 1e-6
