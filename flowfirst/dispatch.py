"""Dispatch and block cost with the repaired flows fixed: the paper's Section 13.3, and the training hook of 13.4.

With the flows fixed every node only covers its residual r_{n,t} = D_{n,t} - imp_{n,t}, and the nodes decouple.

  screen   per hour, the merit-order fill (networks.MeritOrderFill: cheapest unit first, the rest shed). If no
           traditional unit (ramp_frac < 1) breaks its ramp limit between consecutive hours, that dispatch is the
           node's optimum over the block; its price is the cost of the unit that serves the next MW (VOLL when
           all units are full).
  node LP  the node-blocks where the screen breaks a ramp limit solve the LP (50), B (|G_n| + 1) variables; their
           prices are the balance duals. `NodeLP` keeps `copies` node-blocks of one node side by side in one
           persistent solver model (solver_backend.MatrixLP, Gurobi by default), so a batch takes a few solves
           that only change right-hand sides.

`BlockPipeline` puts Steps 2-3 of the repair (flowfirst/repair.py) and this dispatch together. Its `cost` has the
value U_b and the gradient lambda in the residual (`block_cost`): by the envelope theorem dU_n/dr_{n,t} =
lambda_{n,t}, and autograd carries it through r = D - imp(f2), f2 = k* beta_t f0 and the sigmoid to the weights.

`pipeline_bound` turns a pipeline result into a cut: the better per block of the
hourly equilibrium prices of the repaired flows and the node prices, each with ramp multipliers by ramp_ascent.

Shapes: D, r [K, B, N]; cap = A U i [K, B, G]; rho = R U i [K, G]; f [K, B, L]. nu_up / nu_dn [K, B-1, G], row j
the edge from hour j to hour j+1 (the BlockSystem convention).
"""
import numpy as np
import scipy.sparse as sp
import torch

import solver_backend as sb
from flowfirst.repair import FlowRepair
from networks import MeritOrderFill


def block_cost(U, lam, r):
    """Value U [K], gradient lam [K, B, N] in the residual r [K, B, N] (which carries the graph)."""
    return U + (lam * (r - r.detach())).sum(dim=(1, 2))


class NodeLP:
    """The node LP (50) of one node, `copies` node-blocks side by side in one persistent model.

    Variables per node-block, hour-major: p_{t, 1..m}, p^loss_t. Rows per node-block: -x <= 0, p <= Pbar,
    p^loss <= D, ramp up p_t - p_{t-1} <= rho and down p_{t-1} - p_t <= rho for the traditional units, and the
    balance sum_g p_t + p^loss_t = r_t. Unused copies get all-zero right-hand sides (the zero dispatch).
    """

    def __init__(self, V, voll, trad_pos, B, copies, solver, options, gurobi_env=None):
        m, tau = len(V), list(trad_pos)
        self.m, self.tau, self.B, self.copies = m, tau, B, copies
        nv = B * (m + 1)
        var = lambda t, j: t * (m + 1) + j
        rows, cols, vals = [], [], []

        def row(entries):
            i = row.n
            for c, v in entries:
                rows.append(i), cols.append(c), vals.append(v)
            row.n += 1
        row.n = 0
        for v in range(nv):
            row([(v, -1.0)])
        for t in range(B):
            for j in range(m):
                row([(var(t, j), 1.0)])
        for t in range(B):
            row([(var(t, m), 1.0)])
        for sgn in (1.0, -1.0):
            for t in range(1, B):
                for j in tau:
                    row([(var(t, j), sgn), (var(t - 1, j), -sgn)])
        n_ineq = row.n
        A1 = sp.csr_matrix((vals, (rows, cols)), shape=(n_ineq, nv))
        E1 = sp.csr_matrix(([1.0] * nv, ([t for t in range(B) for _ in range(m + 1)], list(range(nv)))), shape=(B, nv))
        obj1 = np.tile(np.append(np.asarray(V, dtype=float), voll), B)
        I = sp.identity(copies, format="csr")
        self.lp = sb.MatrixLP(solver, np.tile(obj1, copies), sp.kron(I, A1), sp.kron(I, E1), options,
                              gurobi_env=gurobi_env)
        self.nv, self.n_ineq = nv, n_ineq
        self.o_ramp = nv + B * m + B                       # first ramp-up row of a copy
        self.n_ramp = (B - 1) * len(tau)

    def solve(self, cap, D, rho, r):
        """cap [n, B, m], D [n, B], rho [n, |tau|], r [n, B] for n <= copies node-blocks (numpy). Returns
        p [n, B, m], md [n, B], lam [n, B], nu_up / nu_dn [n, B-1, |tau|]."""
        n, B, m, M = cap.shape[0], self.B, self.m, self.copies
        pad = lambda x: np.concatenate([x, np.zeros((M - n,) + x.shape[1:])]) if n < M else x
        cap, D, rho, r = pad(cap), pad(D), pad(rho), pad(r)
        ramp = np.tile(rho, (1, B - 1))                    # rows ordered (t, j)
        b_ineq = np.concatenate([np.zeros((M, self.nv)), cap.reshape(M, B * m), D, ramp, ramp], axis=1)
        _, x, duals, _ = self.lp.solve(b_ineq.ravel(), r.ravel())
        x = x.reshape(M, B, m + 1)[:n]
        d_ineq = duals[:M * self.n_ineq].reshape(M, self.n_ineq)[:n]
        lam = duals[M * self.n_ineq:].reshape(M, B)[:n]
        o, nr, k = self.o_ramp, self.n_ramp, len(self.tau)
        nu_up = np.maximum(-d_ineq[:, o:o + nr], 0.0).reshape(n, B - 1, k)
        nu_dn = np.maximum(-d_ineq[:, o + nr:o + 2 * nr], 0.0).reshape(n, B - 1, k)
        return x[:, :, :m], x[:, :, m], lam, nu_up, nu_dn


class NodeDispatch:
    """Screen, then the node LP where the screen breaks a ramp limit.

    Args:
        data: the flow-first operational problem (cost_vec, pVOLL, node_to_gen_mask).
        ramp_frac: ramp limit as a share of unit size per technology [G]; below 1 = traditional.
        B: hours per block.
        solver: LP solver of solver_backend ("gurobi" or "highs").
        copies: node-blocks per node LP solve.
        tol: a ramp step counts as broken when it exceeds rho by more than tol (1 + rho) MW.
        gurobi_env: a gurobipy Env to share (gep_benders passes its own, so the node LPs use the run's licence
            session); None lets solver_backend open one.
    """

    def __init__(self, data, ramp_frac, B, solver="gurobi", copies=64, tol=1e-6, gurobi_env=None):
        self.fill = MeritOrderFill(data)
        self.B, self.solver, self.copies, self.tol = B, solver, copies, tol
        self.V = data.cost_vec.detach().cpu().numpy().astype(float)
        self.voll = float(data.pVOLL)
        Mg = data.node_to_gen_mask.detach().cpu().numpy()
        trad = np.asarray(torch.as_tensor(ramp_frac).cpu().numpy()) < 1.0
        self.M = data.node_to_gen_mask.to(torch.get_default_dtype())
        self.trad = torch.as_tensor(trad, device=data.node_to_gen_mask.device)
        self.gens_at = [np.flatnonzero(Mg[n]) for n in range(Mg.shape[0])]
        self.trad_pos = [np.flatnonzero(trad[g]) for g in self.gens_at]
        self.options = sb.solver_options(solver, threads=1, seed=0, lp_optimality_tol=1e-9, feasibility_tol=1e-9)
        self.gurobi_env = gurobi_env
        self._lps = {}

    def node_lp(self, n):
        if n not in self._lps:
            g = self.gens_at[n]
            self._lps[n] = NodeLP(self.V[g], self.voll, self.trad_pos[n], self.B, self.copies, self.solver, self.options,
                                  self.gurobi_env)
        return self._lps[n]

    def prebuild(self):
        """Build the node LP of every node that has a traditional unit (only those can break a ramp limit) and
        solve it once with zero right-hand sides. The first solve of a MatrixLP goes through Pyomo, which
        translates the model into the solver; later solves only write right-hand sides. Doing it here keeps
        that one-off cost out of the Benders iterations. Returns the number of node LPs built."""
        B = self.B
        for n, pos in enumerate(self.trad_pos):
            if len(pos):
                self.node_lp(n).solve(np.zeros((1, B, len(self.gens_at[n]))), np.zeros((1, B)),
                                      np.zeros((1, len(pos))), np.zeros((1, B)))
        return len(self._lps)

    def screen(self, r, cap, rho):
        """Merit-order fill per hour, its prices, and the node-blocks [K, N] where it breaks a ramp limit."""
        K, B, N = r.shape
        rh, ch = r.reshape(K * B, N), cap.reshape(K * B, -1)
        p, md = self.fill.dispatch(rh, ch)
        _, lam = self.fill.price_interval(rh, ch)
        p, md, lam = p.reshape(K, B, -1), md.reshape(K, B, N), lam.reshape(K, B, N)
        step = (p[:, 1:] - p[:, :-1]).abs() - rho[:, None, :]
        broken = (step > self.tol * (1.0 + rho[:, None, :])) & self.trad
        fail = (broken.any(dim=1).to(self.M.dtype) @ self.M.T) > 0
        return p, md, lam, fail

    def __call__(self, r, D, cap, rho):
        """Optimal dispatch of every node over the block for residuals r. Returns numpy-free torch tensors:
        p [K, B, G], md [K, B, N], lam [K, B, N], nu_up / nu_dn [K, B-1, G], U [K], lp [K, N] (node-blocks
        that needed the LP)."""
        with torch.no_grad():
            r = torch.clamp(r, min=0.0)                    # the repair keeps r >= 0; this removes rounding only
            p, md, lam, fail = self.screen(r, cap, rho)
        K, B, N = r.shape
        dt, dev = r.dtype, r.device
        p, md, lam = p.cpu().numpy(), md.cpu().numpy(), lam.cpu().numpy()
        nu_up, nu_dn = np.zeros((K, B - 1, p.shape[2])), np.zeros((K, B - 1, p.shape[2]))
        fail_np = fail.cpu().numpy()
        if fail_np.any():
            r_np, D_np, cap_np, rho_np = (x.detach().cpu().numpy() for x in (r, D, cap, rho))
            hours, steps = np.arange(B), np.arange(B - 1)
            for n in range(N):
                ks = np.flatnonzero(fail_np[:, n])
                if not len(ks):
                    continue
                lp, gens = self.node_lp(n), self.gens_at[n]
                tau = gens[self.trad_pos[n]]
                for i in range(0, len(ks), self.copies):
                    kk = ks[i:i + self.copies]
                    pn, mdn, lamn, nuu, nud = lp.solve(cap_np[kk][:, :, gens], D_np[kk, :, n], rho_np[kk][:, tau],
                                                       r_np[kk, :, n])
                    p[np.ix_(kk, hours, gens)] = pn
                    md[kk, :, n], lam[kk, :, n] = mdn, lamn
                    nu_up[np.ix_(kk, steps, tau)], nu_dn[np.ix_(kk, steps, tau)] = nuu, nud
        U = (p @ self.V).sum(axis=1) + self.voll * md.sum(axis=(1, 2))
        tt = lambda x: torch.as_tensor(x, dtype=dt, device=dev)
        return dict(p=tt(p), md=tt(md), lam=tt(lam), nu_up=tt(nu_up), nu_dn=tt(nu_dn), U=tt(U), lp=fail)


class BlockPipeline:
    """Repair (Steps 2-3) and dispatch for flows f0 that already passed Step 1 (the network's sigmoid)."""

    def __init__(self, data, ramp_frac, B, solver="gurobi", copies=64, gurobi_env=None):
        self.repair = FlowRepair(data, ramp_frac, B)
        self.dispatch = NodeDispatch(data, ramp_frac, B, solver=solver, copies=copies, gurobi_env=gurobi_env)

    def __call__(self, f0, D, cap, rho):
        """Everything FlowRepair and NodeDispatch return, plus r [K, B, N] (the residual at f2, with its graph)
        and cost [K]: value U_b, gradient lambda in r."""
        rep = self.repair(f0, D, cap, rho)
        r = D - rep["imp2"]
        out = self.dispatch(r.detach(), D, cap, rho)
        return {**rep, **out, "r": r, "cost": block_cost(out["U"], out["lam"], r)}


CUT_PRICES = ("both", "dispatch", "equilibrium")
STEP_PRICES = ("upper", "matched")
STEP_RTOL = 1e-9          # a residual this close (relative) to a merit-order step counts as on it


def match_step_prices(system, lam, lo, hi, f, sweeps=3):
    """Prices inside each node's interval [lo, hi] that shrink the line term of the bound (numpy [K, B, N]).

    Every price in [lo, hi] is an optimal dual of that node's own problem at the fixed flows, so the node part of
    the bound is the same for all of them and only the line term
        sum_l (dl)^+ (F_exp - f) + (-dl)^+ (f + F_imp),   dl = lam_to - lam_from,
    changes. Coordinate steps over the nodes, every hour at once: each node tries lo, hi and every neighbour's
    current price clipped into its own interval, and keeps the one with the smallest line term on its own lines.
    A node with lo == hi (inside a unit's range, or priced by the node LP) cannot move. Each step can only
    shrink the line term, so the bound can only rise.
    """
    lam = np.clip(lam, lo, hi)
    fr, to = np.asarray(system.fr), np.asarray(system.to)
    room_exp, room_imp = system.f_ub - f, f - system.f_lb                     # [K, B, L]
    lines_at = [np.flatnonzero((fr == n) | (to == n)) for n in range(lam.shape[2])]
    for _ in range(sweeps):
        for n, ls in enumerate(lines_at):
            if not len(ls) or np.all(lo[:, :, n] == hi[:, :, n]):
                continue
            other = np.where(fr[ls] == n, to[ls], fr[ls])
            cands = [lo[:, :, n], hi[:, :, n]] + [np.clip(lam[:, :, m], lo[:, :, n], hi[:, :, n]) for m in other]
            best, best_cost = lam[:, :, n], None
            for c in [lam[:, :, n]] + cands:
                lam_to = np.where(to[ls] == n, c[:, :, None], lam[:, :, to[ls]])
                lam_fr = np.where(fr[ls] == n, c[:, :, None], lam[:, :, fr[ls]])
                dl = lam_to - lam_fr
                cost = (np.maximum(dl, 0) * room_exp[:, :, ls] + np.maximum(-dl, 0) * room_imp[:, :, ls]).sum(axis=2)
                if best_cost is None:
                    best, best_cost = c, cost
                else:
                    better = cost < best_cost - 1e-12
                    best, best_cost = np.where(better, c, best), np.where(better, cost, best_cost)
            lam[:, :, n] = best
    return lam


def pipeline_bound(system, recovery, res, D, apmax, u, prices="both", step_price="upper", price_sweeps=3,
                   ramp_sweeps=3):
    """Cut of a pipeline result `res` (numpy D [K, B, N], apmax [K, B, G], u [K, G]). Returns L [K],
    slopes [K, G], and the share of blocks whose cut took the dispatch's prices.

    prices="both" (default): the better per block of (i) the hourly equilibrium prices of the repaired flows
    (flowfirst.dual.DualRecovery) and (ii) the dispatch's node prices with the node LP's ramp multipliers, each
    raised by ramp_ascent.

    prices="equilibrium": (i) alone, raised by ramp_ascent, as it enters "both" (the dispatch's prices are not used).

    prices="dispatch": (ii) alone, without ramp_ascent. For these prices it cannot raise the bound: on fill nodes
    nu = 0 is optimal for the node's own problem, and on node-LP nodes the LP's nu is the best for its lambda, and a
    unit's nu enters the block's bound only through the same generator and ramp terms as in its node's problem.

    step_price: how a node priced by the merit-order fill whose residual sits exactly on a step (a unit just full)
    picks its price, which can be anything in [lo, hi]. "upper" (default) keeps the dispatch's price, the cost of
    the first unit not yet full. "matched" chooses inside [lo, hi] to shrink the line term (match_step_prices);
    the polish leaves flows on such steps, where "upper" can put VOLL next to a line with room.

    price_sweeps: sweeps of DualRecovery.node_ascent over the nodes (0: the region prices as they come).
    ramp_sweeps: sweeps of BlockSystem.ramp_ascent over the ramp edges (0: the starting multipliers as they come).
    """
    if prices not in CUT_PRICES:
        raise ValueError(f"prices must be one of {CUT_PRICES}, got {prices!r}")
    if step_price not in STEP_PRICES:
        raise ValueError(f"step_price must be one of {STEP_PRICES}, got {step_price!r}")
    K, B, N = D.shape
    G = apmax.shape[2]
    f2 = res["f2"].detach()
    cap = torch.as_tensor(apmax * u[:, None, :], dtype=f2.dtype, device=f2.device)
    Dt = torch.as_tensor(D, dtype=f2.dtype, device=f2.device)
    lam_d = res["lam"].cpu().numpy()
    nu_up, nu_dn = res["nu_up"].cpu().numpy(), res["nu_dn"].cpu().numpy()
    if step_price == "matched" and prices != "equilibrium":
        r = (Dt - res["imp2"].detach()).clamp(min=0.0)                  # the residual NodeDispatch priced
        lo, hi = recovery.fill.price_interval(r.reshape(K * B, N), cap.reshape(K * B, G), rtol=STEP_RTOL)
        lo, hi = lo.cpu().numpy().reshape(K, B, N), hi.cpu().numpy().reshape(K, B, N)
        on_lp = res["lp"].cpu().numpy()[:, None, :]                      # node-blocks priced by the node LP stay
        lo, hi = np.where(on_lp, lam_d, lo), np.where(on_lp, lam_d, hi)
        lam_d = match_step_prices(system, lam_d, lo, hi, f2.cpu().numpy())
    if prices == "dispatch":
        L, slopes = system.dual_bound(lam_d, nu_up, nu_dn, D, apmax, u)
        return L, slopes, 1.0
    X = torch.cat([Dt.reshape(K * B, N), cap.reshape(K * B, G)], dim=1)
    lam_h = recovery.prices(X, f2.reshape(K * B, -1), price_sweeps).detach().cpu().numpy().reshape(K, B, N)
    zero = np.zeros((K, B - 1, G))
    if prices == "equilibrium":
        nu_u, nu_d = system.ramp_ascent(lam_h, zero.copy(), zero.copy(), apmax, u, ramp_sweeps)
        L, slopes = system.dual_bound(lam_h, nu_u, nu_d, D, apmax, u)
        return L, slopes, 0.0
    cands = []
    for lam, nu_u, nu_d in ((lam_h, zero, zero), (lam_d, nu_up, nu_dn)):
        nu_u, nu_d = system.ramp_ascent(lam, nu_u.copy(), nu_d.copy(), apmax, u, ramp_sweeps)
        cands.append(system.dual_bound(lam, nu_u, nu_d, D, apmax, u))
    pick = cands[1][0] > cands[0][0]
    L = np.where(pick, cands[1][0], cands[0][0])
    slopes = np.where(pick[:, None], cands[1][1], cands[0][1])
    return L, slopes, float(pick.mean())
