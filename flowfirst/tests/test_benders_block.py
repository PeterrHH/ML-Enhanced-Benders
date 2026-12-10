"""Checks of the block surrogate inside Benders (flowfirst/benders_block.py and gep_benders.py's inexact ramping
path), on the 3-node 120-hour samples with blocks of 4 hours and the repair-trained Time-Expanded GNN run.

Run from the repo root: venv/bin/python3 -m pytest flowfirst/tests/test_benders_block.py
"""
import copy
import os
import pickle
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.getcwd())

from data_wrangling import ramping_rates  # noqa: E402
from gep_benders import (BendersSolver, LP_PHASE_TOL, REFINE_GAP_TOL, SampleStructure,  # noqa: E402
                         compute_per_unit_cuts)
from gep_config_parser import parse_config  # noqa: E402

RUN = "flowfirst/runs/flowfirst-spacetime-repair-h64r4-e100"
ED = "data/ED_data/ED_NB-G-F_GB2-G2-F2_L3_c0_s0_p0_smp15.pkl"
GEP = "data/GEP_data/sample_duration:120_N:B-G-F_G:B2-G2-F2_L:L3.pkl"
B = 4
U_OPT = np.array([86.0, 35.0, 220.0, 0.0, 62.0, 0.0])      # exact Benders' plan for sample 0


@pytest.fixture(scope="module")
def setting():
    for path in (RUN, ED, GEP):
        if not os.path.exists(path):
            pytest.skip(f"{path} not found")
    from flowfirst.benders_block import BlockSurrogate
    exp = parse_config("configs/config.toml")["experiment"]["experiments"][0]
    ed = pickle.load(open(ED, "rb"))
    gep = pickle.load(open(GEP, "rb"))
    gep.set_ramping(B)
    gep.pRamping = ramping_rates(exp["generation_data"], exp["ramping_value"])   # as gep_benders.py does
    return dict(ed=ed, gep=gep, struct=SampleStructure(gep, 0),
                plain=BlockSurrogate(RUN, ed, gep), polished=BlockSurrogate(RUN, ed, gep, polish_sweeps=1))


def investments(rng, n=4):
    """Plans around exact Benders' optimum, from far below to far above it, plus zero."""
    return [np.zeros(6), U_OPT] + [np.round(U_OPT * rng.uniform(0.3, 1.7, 6) + rng.integers(0, 3000, 6) * [0, 0, 0, 1, 0, 1])
                                   for _ in range(n)]


def solver_for(s, **kw):
    kw.setdefault("cut_selection", "single")
    return BendersSolver(s["gep"], s["ed"], sample=0, exact=False, exact_refinement=True, **kw)


@pytest.mark.parametrize("which", ["plain", "polished"])
def test_bounds_and_cuts_are_valid(setting, which):
    """At every investment U >= Q* and L <= Q* on every block, and each block's cut stays below Q* at other
    investments: theta_b >= L_b + gamma_b (u' - u) is a valid Benders cut, not only a local estimate."""
    from flowfirst.block import sample_blocks
    sur, s = setting[which], setting["struct"]
    rng = np.random.default_rng(0)
    plans = investments(rng)
    exact = {}
    for u in plans:
        D, ap, uk = sample_blocks(s, u)
        exact[tuple(u)] = sur.system.exact(D, ap, uk)["Q"]
    for u in plans:
        D, ap, uk = sample_blocks(s, u)
        out, Q = sur(D, ap, uk), exact[tuple(u)]
        tol = 1e-7 * np.maximum(1.0, Q)
        assert (out["U"] >= Q - tol).all() and (out["L"] <= Q + tol).all()
        for v in plans:
            cut = out["L"] + (out["slopes"] * (v - u)[None, :]).sum(axis=1)
            assert (cut <= exact[tuple(v)] + 1e-7 * np.maximum(1.0, exact[tuple(v)])).all()


def test_polish_closes_the_cost_gap(setting):
    """On these samples the network leaves binding lines short in hours that shed load; one polish sweep moves
    them onto the limit (the plain pipeline is around 1e-3 above Q* in total, the polished one below 1e-5)."""
    from flowfirst.block import sample_blocks
    D, ap, uk = sample_blocks(setting["struct"], U_OPT)
    Q = setting["plain"].system.exact(D, ap, uk)["Q"].sum()
    plain = (setting["plain"](D, ap, uk)["U"].sum() - Q) / Q
    polished = (setting["polished"](D, ap, uk)["U"].sum() - Q) / Q
    assert polished <= 1e-5 and polished < plain


@pytest.fixture(scope="module")
def dispatch_only(setting):
    """Surrogates that build the cut from the dispatch's prices alone: plain, and polished with each step price."""
    from flowfirst.benders_block import BlockSurrogate
    ed, gep = setting["ed"], setting["gep"]
    return {"plain": BlockSurrogate(RUN, ed, gep, cut_prices="dispatch"),
            "polish_upper": BlockSurrogate(RUN, ed, gep, polish_sweeps=1, cut_prices="dispatch"),
            "polish_matched": BlockSurrogate(RUN, ed, gep, polish_sweeps=1, cut_prices="dispatch",
                                             step_price="matched")}


@pytest.mark.parametrize("which", ["plain", "polish_upper", "polish_matched"])
def test_dispatch_price_cuts_are_valid(setting, dispatch_only, which):
    """With the dispatch's prices alone, L <= Q* on every block and each block's cut stays below Q* at the other
    investments, with or without the polish and for both step prices."""
    from flowfirst.block import sample_blocks
    sur, s = dispatch_only[which], setting["struct"]
    plans = investments(np.random.default_rng(1), n=3)
    exact = {tuple(u): sur.system.exact(*sample_blocks(s, u))["Q"] for u in plans}
    for u in plans:
        D, ap, uk = sample_blocks(s, u)
        out = sur(D, ap, uk)
        Q = exact[tuple(u)]
        assert (out["L"] <= Q + 1e-7 * np.maximum(1.0, Q)).all() and out["stats"]["node_price_share"] == 1.0
        for v in plans:
            cut = out["L"] + (out["slopes"] * (v - u)[None, :]).sum(axis=1)
            assert (cut <= exact[tuple(v)] + 1e-7 * np.maximum(1.0, exact[tuple(v)])).all()


def test_matched_step_price_only_raises_the_bound(setting, dispatch_only):
    """After the polish, the matched step price gives a bound at least as high as the upper price on every block,
    and a much higher total (the upper price puts VOLL next to lines with room on these samples)."""
    from flowfirst.block import sample_blocks
    D, ap, uk = sample_blocks(setting["struct"], U_OPT)
    up, mt = dispatch_only["polish_upper"](D, ap, uk), dispatch_only["polish_matched"](D, ap, uk)
    assert np.allclose(up["U"], mt["U"])
    assert (mt["L"] >= up["L"] - 1e-9 * np.maximum(1.0, np.abs(up["L"]))).all()
    assert mt["L"].sum() > up["L"].sum()


def test_ramp_step_cannot_raise_the_dispatch_bound(setting):
    """The dispatch's own nu is already the best for its prices: raising it by coordinate ascent changes nothing,
    which is why prices='dispatch' skips that step."""
    from flowfirst.block import sample_blocks
    from flowfirst.dispatch import pipeline_bound
    sur = setting["plain"]
    for u in investments(np.random.default_rng(2), n=3):
        D, ap, uk = sample_blocks(setting["struct"], u)
        K = D.shape[0]
        cap = ap * uk[:, None, :]
        with torch.no_grad():
            X = torch.as_tensor(np.concatenate([D.reshape(K, -1), cap.reshape(K, -1), sur.system.rho(uk)], axis=1))
            Dt, capt, rhot = sur.net.split(X)
            rep = sur.pipe.repair(sur.net(X)[0], Dt, capt, rhot)
            out = sur.pipe.dispatch(Dt - rep["imp2"], Dt, capt, rhot)
        L, _, _ = pipeline_bound(sur.system, sur.recovery, {**rep, **out}, D, ap, uk, prices="dispatch")
        lam, nu_u, nu_d = (out[k].numpy() for k in ("lam", "nu_up", "nu_dn"))
        nu_u, nu_d = sur.system.ramp_ascent(lam, nu_u.copy(), nu_d.copy(), ap, uk)
        L_asc, _ = sur.system.dual_bound(lam, nu_u, nu_d, D, ap, uk)
        assert np.allclose(L, L_asc, rtol=1e-9, atol=1e-7)


def test_equilibrium_price_cuts_are_valid_and_not_above_both(setting):
    """With the hourly equilibrium prices alone, L <= Q* on every block, each cut stays below Q* at the other
    investments, and L never exceeds the default (which keeps the better of these and the dispatch's prices)."""
    from flowfirst.benders_block import BlockSurrogate
    from flowfirst.block import sample_blocks
    s = setting["struct"]
    eq = BlockSurrogate(RUN, setting["ed"], setting["gep"], cut_prices="equilibrium", warm_up=False)
    both = setting["plain"]
    plans = investments(np.random.default_rng(3), n=3)
    exact = {tuple(u): eq.system.exact(*sample_blocks(s, u))["Q"] for u in plans}
    for u in plans:
        D, ap, uk = sample_blocks(s, u)
        out, ref = eq(D, ap, uk), both(D, ap, uk)
        Q = exact[tuple(u)]
        assert (out["L"] <= Q + 1e-7 * np.maximum(1.0, Q)).all() and out["stats"]["node_price_share"] == 0.0
        assert (out["L"] <= ref["L"] + 1e-9 * np.maximum(1.0, np.abs(ref["L"]))).all()
        for v in plans:
            cut = out["L"] + (out["slopes"] * (v - u)[None, :]).sum(axis=1)
            assert (cut <= exact[tuple(v)] + 1e-7 * np.maximum(1.0, exact[tuple(v)])).all()


def test_bad_cut_options_are_refused(setting):
    from flowfirst.benders_block import BlockSurrogate
    with pytest.raises(ValueError, match="cut_prices"):
        BlockSurrogate(RUN, setting["ed"], setting["gep"], cut_prices="flows", warm_up=False)


def test_benders_cuts_are_the_surrogate_cuts(setting):
    """solve_subproblems on an inexact iteration: the totals are pWeight times the surrogate's bounds, and the
    single cut at the investment equals the lower bound (slope @ u - rhs = pWeight sum L)."""
    from flowfirst.block import sample_blocks
    s, sur = setting["struct"], setting["plain"]
    solver = solver_for(setting, block_surrogate=sur)
    ub, lb, cuts, t = solver.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=False)
    out = sur(*sample_blocks(s, U_OPT))
    w = setting["gep"].pWeight
    assert ub == pytest.approx(w * out["U"].sum(), rel=1e-12) and lb == pytest.approx(w * out["L"].sum(), rel=1e-12)
    (lhs, rhs), = cuts
    assert lhs[0, :-1] @ U_OPT - rhs == pytest.approx(lb, rel=1e-10)
    assert lhs[0, -1] == -1.0 and solver._ub_valid and t > 0
    assert set(solver._last_surr) >= {"surr_t_network", "surr_t_cut", "surr_node_lp_share"}


@pytest.mark.parametrize("mode", ["full", "kmeans_dynamic_shared"])
def test_cut_modes(setting, mode):
    """Grouped modes over blocks: one theta per block (full) or per group (dynamic shared, price features);
    the group cuts sum to the single cut."""
    s, sur = setting["struct"], setting["plain"]
    single = solver_for(setting, block_surrogate=sur)
    (lhs1, rhs1), = single.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=False)[2]
    solver = solver_for(setting, block_surrogate=sur, cut_selection=mode, cut_selection_k=5,
                        dynamic_cluster_features="price")
    cuts = solver.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=False)[2]
    n_alpha = s.K if mode == "full" else 5
    assert all(lhs.shape == (1, 6 + n_alpha) for lhs, _ in cuts)
    assert np.allclose(sum(lhs[0, :6] for lhs, _ in cuts), lhs1[0, :6])
    assert sum(r for _, r in cuts) == pytest.approx(rhs1, rel=1e-10)


def test_gate_at_zero_gives_the_exact_answer(setting):
    """A gap gate at 0 re-solves every block the surrogate is not exact on: totals and cut become the exact ones."""
    exact = solver_for(setting)
    ub_x, lb_x, (cut_x,), _ = exact.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=True)
    gated = solver_for(setting, block_surrogate=setting["plain"], gap_gate_threshold=0.0)
    ub, lb, (cut,), _ = gated.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=False)
    assert gated._last_gate_stats["n_resolved"] > 0
    assert ub == pytest.approx(ub_x, rel=1e-9) and lb == pytest.approx(lb_x, rel=1e-9)
    assert cut[0][0, :-1] @ U_OPT - cut[1] == pytest.approx(cut_x[0][0, :-1] @ U_OPT - cut_x[1], rel=1e-9)


def test_audit_matches_the_exact_blocks(setting):
    """The audit's exact cost is the exact LPs' total, and its cost gap is (UB - exact) / exact."""
    exact = solver_for(setting)
    ub_x = exact.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=True)[0]
    solver = solver_for(setting, block_surrogate=setting["plain"], surrogate_audit=True)
    ub = solver.solve_subproblems(setting["gep"], False, 0, torch.tensor(U_OPT), exact=False)[0]
    st = solver._last_surr
    assert st["audit_Q"] == pytest.approx(ub_x, rel=1e-10)
    assert st["audit_cost_gap"] == pytest.approx((ub - ub_x) / ub_x, rel=1e-8, abs=1e-14)


def test_wrong_runs_are_refused(setting):
    """A run for another block length, or Benders data that disagree with the training system, fail at load."""
    from flowfirst.benders_block import BlockSurrogate
    gep2 = copy.deepcopy(setting["gep"])
    gep2.set_ramping(2)
    with pytest.raises(ValueError, match="blocks of"):
        BlockSurrogate(RUN, setting["ed"], gep2)
    ed2 = copy.copy(setting["ed"])
    ed2.cost_vec = setting["ed"].cost_vec * 2
    with pytest.raises(ValueError, match="differ"):
        BlockSurrogate(RUN, ed2, setting["gep"])


def test_inexact_refine_reaches_the_exact_optimum(setting):
    """Whole runs on sample 0: Inexact_Refine with the surrogate (LP phase, gap switch) ends at the plan and cost
    of exact Benders, within the stopping tolerance, using far fewer exact iterations."""
    kw = dict(cut_selection="kmeans_dynamic_shared", cut_selection_k=10, dynamic_cluster_features="capacity",
              lp_phase_tol=LP_PHASE_TOL, refine_gap_tol=REFINE_GAP_TOL)
    exact = BendersSolver(setting["gep"], setting["ed"], sample=0, exact=True, exact_refinement=False, **kw)
    ub_x, lb_x = exact.solve_with_benders(setting["gep"], False, 0)[:2]
    inexact = BendersSolver(setting["gep"], setting["ed"], sample=0, exact=False, exact_refinement=True,
                            block_surrogate=setting["polished"], **kw)
    ub, lb = inexact.solve_with_benders(setting["gep"], False, 0)[:2]
    assert (ub - lb) / ub <= 1e-4 and abs(ub - ub_x) / ub_x <= 1e-4
    assert inexact.inexact_iterations > 0 and inexact.exact_iterations < exact.exact_iterations
    assert inexact.best_ub_source == "exact"
    cols = inexact.surrogate_diagnostics()
    assert len(cols["surr_t_network"]) == len(inexact.iter_hist)
