"""Checks of flowfirst/dual_proxy.py (learned block dual, paper Section 13.4) on the 3-node B = 4 block set.

Run from the repo root: python -m pytest flowfirst/tests/test_dual_proxy.py
"""
import os
import pickle
import sys

import numpy as np
import pytest
import torch
from scipy.optimize import linprog

sys.path.insert(0, os.getcwd())
torch.set_default_dtype(torch.float64)

from flowfirst.block import BlockSystem  # noqa: E402
from flowfirst.dispatch import BlockPipeline  # noqa: E402
from flowfirst.dual_proxy import (FLOW_FEATURES, DualBound, DualReadouts, ascent_polish, eta_repair,  # noqa: E402
                                  flow_features, gate_refine)
from flowfirst.TimeExpandedGNN import build_time_expanded, ramp_frac  # noqa: E402

BLOCKS = "data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl"
GNN = {"gnn_hidden": 16, "gnn_rounds": 2, "gnn_no_id_embed": False, "gnn_layernorm": False, "gnn_antisym": False}


@pytest.fixture(scope="module")
def s():
    if not os.path.exists(BLOCKS):
        pytest.skip(f"{BLOCKS} not built")
    ds = pickle.load(open(BLOCKS, "rb"))
    B = ds.ramp_block_hours_
    system = BlockSystem.from_operational(ds, ds.ramp_limits(), B)
    torch.manual_seed(0)
    bi = ds.block_info
    binding = np.flatnonzero(bi["binding"])[:16]
    idx = np.concatenate([binding, np.random.default_rng(0).choice(len(bi["u"]), 16, replace=False)])
    net = build_time_expanded(GNN, ds, ds, ds.X[:256])
    with torch.no_grad():                                  # a trained-looking backbone
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    D, cap, rho = net.split(ds.X[idx])
    bound = DualBound(system, net.slow)
    ex = system.exact(bi["D"][idx], bi["apmax"][idx], bi["u"][idx])
    return dict(ds=ds, system=system, net=net, bound=bound, idx=idx, D=D, cap=cap, rho=rho, ex=ex,
                apmax=bi["apmax"][idx], u=bi["u"][idx], Q=ds.opt_targets["obj"].numpy()[idx])


def random_duals(s, seed=0):
    g = torch.Generator().manual_seed(seed)
    K, B, N = s["D"].shape
    lam = 0.06 * torch.rand(K, B, N, generator=g) - 0.005
    lam[torch.rand(K, B, N, generator=g) < 0.05] = s["bound"].voll
    eta = 0.02 * torch.randn(K, B - 1, len(s["bound"].slow), generator=g)
    return lam, eta


def test_inputs_match_block_info(s):
    """The network's split of X gives the block set's D, A*UnitCap*u and the system's ramp room R*u."""
    sys_, D = s["system"], s["ds"].block_info["D"][s["idx"]]
    assert np.allclose(s["D"].numpy(), D)
    assert np.allclose(s["cap"].numpy(), s["apmax"] * s["u"][:, None, :])
    assert np.allclose(s["rho"].numpy(), sys_.rho(s["u"]))


def test_exact_q_matches_dual_bound(s):
    """tau = 0 is the numpy completion BlockSystem.dual_bound with nu_up = eta^+, nu_dn = eta^- on the slow units."""
    lam, eta = random_duals(s)
    w = s["bound"].full_eta(eta).numpy()
    L, _ = s["system"].dual_bound(lam.numpy(), np.maximum(w, 0), np.maximum(-w, 0), s["D"].numpy(), s["apmax"], s["u"])
    q = s["bound"](lam, eta, s["D"], s["cap"], s["rho"]).numpy()
    assert np.allclose(q, L, rtol=1e-10, atol=1e-10)


def test_q_is_a_lower_bound(s):
    for seed in range(3):
        lam, eta = random_duals(s, seed)
        q = s["bound"](lam, eta, s["D"], s["cap"], s["rho"]).numpy()
        assert np.all(q <= s["Q"] + 1e-7 * np.maximum(1, np.abs(s["Q"])))


def test_exact_duals_give_the_optimum(s):
    """The exact LP's lam and nu reach Q* (sign and row-order check of the bound)."""
    ex, slow = s["ex"], s["bound"].slow.numpy()
    eta = torch.as_tensor((ex["nu_up"] - ex["nu_dn"])[:, :, slow])
    q = s["bound"](torch.as_tensor(ex["lam"]), eta, s["D"], s["cap"], s["rho"]).numpy()
    assert np.allclose(q, ex["Q"], rtol=1e-6, atol=1e-6)


def test_smoothing_brackets_the_bound(s):
    """Proposition 5: q - tau K <= q^tau <= q."""
    b, D, cap, rho = s["bound"], s["D"], s["cap"], s["rho"]
    lam, eta = random_duals(s, 4)
    q = b(lam, eta, D, cap, rho)
    Kb = (np.log(2) * (D.sum((1, 2)) + D.shape[1] * (b.f_ub + b.f_imp).sum() + cap.sum((1, 2)))
          + (D.shape[1] - 1) * rho[:, b.slow].sum(1))
    for tau in (1e-2, 1e-3):
        qt = b(lam, eta, D, cap, rho, tau=tau)
        assert torch.all(qt <= q + 1e-9) and torch.all(qt >= q - tau * Kb - 1e-9)


def test_gradients_are_the_soft_residuals(s):
    """Eqs. (10)-(11): d q^tau / d lam = D - soft supply - soft import; d q^tau / d eta = soft ramp - rho eta/abs."""
    b, D, cap, rho = s["bound"], s["D"], s["cap"], s["rho"]
    tau = 5e-3
    lam, eta = random_duals(s, 5)
    lam.requires_grad_(True)
    eta.requires_grad_(True)
    b(lam, eta, D, cap, rho, tau=tau).sum().backward()
    with torch.no_grad():
        w = b.full_eta(eta)
        z = w.new_zeros(w.shape[0], 1, b.G)
        m = lam[:, :, b.gen_node] - b.V - torch.cat([z, w], 1) + torch.cat([w, z], 1)
        p = cap * torch.sigmoid(m / tau)
        ploss = D * torch.sigmoid((lam - b.voll) / tau)
        dl = lam[:, :, b.l_to] - lam[:, :, b.l_from]
        f = b.f_ub * torch.sigmoid(dl / tau) - b.f_imp * torch.sigmoid(-dl / tau)
        imp = torch.zeros_like(D).index_add(2, b.l_to, f).index_add(2, b.l_from, -f)
        g_lam = D - p @ b.node_of_gen.T - ploss - imp
        ps = p[:, :, b.slow]
        g_eta = ps[:, 1:] - ps[:, :-1] - rho[:, None, b.slow] * eta / torch.sqrt(eta ** 2 + tau ** 2)
    assert torch.allclose(lam.grad, g_lam, atol=1e-8) and torch.allclose(eta.grad, g_eta, atol=1e-8)


def test_eta_repair_is_optimal_for_the_prices(s):
    """Proposition 6: at the exact prices the repaired eta reaches Q*; at any prices it beats coordinate ascent."""
    b, sys_ = s["bound"], s["system"]
    args = (s["D"], s["cap"], s["rho"])
    eta = torch.as_tensor(eta_repair(b, s["ex"]["lam"], *(x.numpy() for x in (s["D"], s["cap"], s["rho"]))))
    q = b(torch.as_tensor(s["ex"]["lam"]), eta, *args).numpy()
    assert np.allclose(q, s["ex"]["Q"], rtol=1e-6, atol=1e-6)
    lam, _ = random_duals(s, 6)
    eta = torch.as_tensor(eta_repair(b, lam.numpy(), *(x.numpy() for x in args)))
    q_rep = b(lam, eta, *args).numpy()
    K, B, _ = lam.shape
    z = np.zeros((K, B - 1, b.G))
    nu_u, nu_d = sys_.ramp_ascent(lam.numpy(), z.copy(), z.copy(), s["apmax"], s["u"])
    q_asc, _ = sys_.dual_bound(lam.numpy(), nu_u, nu_d, s["D"].numpy(), s["apmax"], s["u"])
    assert np.all(q_rep >= q_asc - 1e-8)


def copper_plate_lp(D, cap, voll, V):
    """min sum V p + voll * shed, sum p + shed = sum D, 0 <= p <= cap, 0 <= shed <= sum D, per hour."""
    total = 0.0
    for t in range(D.shape[0]):
        G = cap.shape[1]
        res = linprog(np.append(V, voll), A_eq=np.ones((1, G + 1)), b_eq=[D[t].sum()],
                      bounds=[(0, c) for c in cap[t]] + [(0, D[t].sum())], method="highs")
        total += res.fun
    return total


@pytest.mark.parametrize("head", DualReadouts.HEADS)
def test_untrained_readouts_give_the_copper_plate_bound(s, head):
    """At initialisation lam ~ lam_cp and eta = 0: the bound without line limits and ramps (exact for the
    split head, up to the softmax leak of the prior: tested with a strong prior, kappa0 = 20; the default 5 leaks
    e^-5 per level, which moves single blocks noticeably but the total hardly)."""
    b, D, cap, rho = s["bound"], s["D"], s["cap"], s["rho"]
    cp = b.copper_plate_cost(D, cap, rho).numpy()
    lp = np.array([copper_plate_lp(D[k].numpy(), cap[k].numpy(), b.voll, b.V.numpy()) for k in range(4)])
    assert np.allclose(cp[:4], lp, rtol=1e-8, atol=1e-8)
    head_ = DualReadouts(b, GNN["gnn_hidden"], head, kappa0=20.0)
    with torch.no_grad():
        out = head_(s["net"].states(s["ds"].X[s["idx"]]), D, cap)
    q = b(out["lam"], out["eta"], D, cap, rho).numpy()
    assert torch.all(out["eta"] == 0)
    tol = 1e-10 if head == "regression" else 1e-3
    assert np.allclose(q, cp, rtol=tol, atol=tol)


def test_one_step_moves_only_the_readouts(s):
    net, b, D, cap, rho = s["net"], s["bound"], s["D"], s["cap"], s["rho"]
    net.requires_grad_(False)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    head = DualReadouts(b, GNN["gnn_hidden"], "split")
    h0 = {k: v.clone() for k, v in head.state_dict().items()}
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    with torch.no_grad():
        st = net.states(s["ds"].X[s["idx"]])
    out = head(st, D, cap)
    loss = -b(out["lam"], out["eta"], D, cap, rho, tau=0.02).sum() / b.copper_plate_cost(D, cap, rho).sum()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    assert any(not torch.equal(h0[k], v) for k, v in head.state_dict().items())


def test_refinements_never_lower_the_bound(s):
    b, D, cap, rho = s["bound"], s["D"], s["cap"], s["rho"]
    lam, eta = random_duals(s, 7)
    q0 = b(lam, eta, D, cap, rho)
    gate = (lam == b.voll).to(lam.dtype)
    lam_norm = torch.where(gate > 0, torch.full_like(lam, 0.03), lam)
    q_start = b((1 - gate) * lam_norm + gate * b.voll, eta, D, cap, rho)
    _, _, q_gate = gate_refine(b, lam_norm, gate, eta, D, cap, rho)
    assert torch.all(q_gate >= q_start - 1e-12)
    _, _, q_asc = ascent_polish(b, lam, eta, D, cap, rho, steps=10)
    assert torch.all(q_asc >= q0 - 1e-12)


def test_gate_prior_per_node(s):
    """Untrained split head: gate_mode "hour" is on exactly in the hours the copper plate sheds; "node" also at the
    node-hours with negative local margin."""
    b, D, cap = s["bound"], s["D"], s["cap"]
    st = s["net"].states(s["ds"].X[s["idx"]])
    lv = b.level_index(b.copper_plate_price(D, cap))
    local, _ = b.adequacy(D, cap)
    system_short = (lv == len(b.levels))[:, :, None].expand_as(local)
    for mode, expect in (("hour", system_short), ("node", system_short | (local < 0))):
        head = DualReadouts(b, GNN["gnn_hidden"], "split", gate_mode=mode)
        with torch.no_grad():
            out = head(st, D, cap)
        assert torch.equal(out["gate"] > 0, expect)
        assert torch.equal(out["gate_logit"] > 0, expect)


@pytest.fixture(scope="module")
def full_head(s):
    """The split head with every addition: node prior, line states and the frozen run's flow features."""
    ds, net = s["ds"], s["net"]
    pipe = BlockPipeline(ds, ramp_frac(ds), ds.ramp_block_hours_)
    extra = flow_features(net, pipe, ds.X[s["idx"]], chunk=20)
    head = DualReadouts(s["bound"], GNN["gnn_hidden"], "split", gate_mode="node", line_states=True,
                        line_mask=(net.hourly.A_in, net.hourly.A_out), n_extra=len(FLOW_FEATURES))
    return head, extra


def test_flow_features_and_input_width(s, full_head):
    head, extra = full_head
    K, B, N = s["D"].shape
    H, C = GNN["gnn_hidden"], len(s["bound"].levels)
    assert extra.shape == (K, B, N, len(FLOW_FEATURES))
    assert torch.all((extra >= 0) & (extra <= 1))
    assert head.node[0].in_features == 4 * H + 2 + C + 1 + len(FLOW_FEATURES)
    with pytest.raises(ValueError):
        head(s["net"].states(s["ds"].X[s["idx"]]), s["D"], s["cap"])          # extra missing


def test_one_step_with_warmup_and_block_loss(s, full_head):
    """The trainer's step with the gate cross-entropy and the per-block loss: finite, moves only the readouts."""
    import copy as _copy
    import torch.nn.functional as F
    net, b, D, cap, rho = s["net"], s["bound"], s["D"], s["cap"], s["rho"]
    head, extra = full_head
    head = _copy.deepcopy(head)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    h0 = {k: v.clone() for k, v in head.state_dict().items()}
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    with torch.no_grad():
        st = net.states(s["ds"].X[s["idx"]])
    out = head(st, D, cap, extra)
    q = b(out["lam"], out["eta"], D, cap, rho, tau=0.02)
    loss = -(q / b.copper_plate_cost(D, cap, rho).clamp_min(1e-9)).mean()
    target = (extra[..., 0] > 1e-6).to(D.dtype)
    pos = target.mean().clamp(1e-3, 1 - 1e-3)
    bce = F.binary_cross_entropy_with_logits(out["gate_logit"], target,
                                             weight=torch.where(target > 0, 0.5 / pos, 0.5 / (1 - pos)))
    (loss + bce).backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()
    assert torch.isfinite(loss) and torch.isfinite(bce)
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    assert any(not torch.equal(h0[k], v) for k, v in head.state_dict().items())
