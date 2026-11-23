"""Post-processing of the predicted flows: the paper's Section 13.2 (Steps 1-3) and the violations of eq. (52).

Step 1 is the network's own output layer (networks.TimeExpandedGNN: f0 = -F^imp + (F^exp + F^imp) sigmoid(f_raw)).
This module takes f0 and applies

  Step 2  per hour t, beta_t = min(1, min_{imp>0} D / imp, min_{imp<0} P^tot / (-imp)), f1 = beta_t f0, so every node
          imports at most its demand and exports at most its available capacity (eq. 46-47);
  Step 3  per block, k* = min(1, min over violated rows j of b_j / a_j(f1)), f2 = k* f1, over the cross-hour rows (45b)
          and (45c) (eq. 48-49).

Both factors are closed-form and differentiable almost everywhere, so a loss on f2 trains the network through
the repair. After Step 3 a ramp-feasible dispatch of every node exists (proof in Section 13.2: zero flows meet
every row, scaling toward them keeps the satisfied rows and fixes the violated ones).

Traditional technologies are those with a ramp limit below their unit size (ramp_frac R < 1); the others are
never limited by a ramp row (rho = R U i >= U i >= cap when A <= 1) and count as renewable in (43). Node n with
traditional set T_n uses one aggregate traditional unit in (45):

    c_g = mean_t Pbar_{g,t},   C_{n,t} = (sum_{T_n} c_g) min_{g in T_n, c_g > 0} Pbar_{g,t} / c_g,
    rho_n^T = (sum_{T_n} c_g) min_{g in T_n, c_g > 0} rho_g / c_g.

Any aggregate path then splits into unit paths p_g = (c_g / sum c) P that meet every unit's capacity and ramp
limit, so the rows stay sufficient. With one traditional unit, or constant capacities, C = sum Pbar^T exactly;
with one unit rho^T = rho exactly, and the rows are then also necessary.

Only hour pairs with |s - t| < 1/R_min can bind after Step 2 (for |s - t| >= 1/R, rho^T |s - t| >= C, so the
row follows from the single-hour rows); the others are left out. This needs A <= 1 for traditional units.

Shapes: f0 [K, B, L]; D [K, B, N]; cap = A U i [K, B, G]; rho = R U i [K, G] (the block rows of the block set).
"""
import math

import torch


class FlowRepair:
    """Steps 2 and 3 for one network.

    Args:
        data: the flow-first operational problem (lineflow_mask [N, L], node_to_gen_mask [N, G]).
        ramp_frac: ramp limit as a share of unit size per technology [G] (flowfirst/TimeExpandedGNN.py, ramp_frac).
        B: hours per block.
        margin: relative safety margin on beta and k* when they are below 1 (keeps the repaired rows
            strictly satisfied under rounding; 1e-9 of a row is far below any solver tolerance that matters).
        keep: a factor above 1 - keep counts as 1, so flows that break a row only by rounding pass unchanged.
    """

    def __init__(self, data, ramp_frac, B, margin=1e-9, keep=1e-12):
        ramp_frac = torch.as_tensor(ramp_frac, dtype=torch.get_default_dtype())
        dev = data.node_to_gen_mask.device
        self.B, self.margin, self.keep = B, margin, keep
        self.A = data.lineflow_mask.to(torch.get_default_dtype())             # [N, L], +1 to-node, -1 from-node
        M = data.node_to_gen_mask.to(self.A.dtype)                             # [N, G]
        trad = (ramp_frac < 1.0).to(dev)
        self.M = M
        self.M_trad = M * trad[None, :].to(M.dtype)
        self.M_ren = M * (~trad)[None, :].to(M.dtype)
        self.trad = trad
        gap = 0
        if trad.any():
            r_min = float(ramp_frac[trad.cpu()].min())
            gap = B - 1 if r_min <= 0 else min(B - 1, math.ceil(1.0 / r_min - 1e-12) - 1)
        self.max_gap = gap
        hours = torch.arange(B, device=dev)
        s, t = torch.meshgrid(hours, hours, indexing="ij")
        dist = (s - t).abs()
        keep_b = dist <= gap                                    # (45b), s = t included (see aggregate())
        keep_c = (dist >= 1) & (dist <= gap)                    # (45c)
        self.b_s, self.b_t, self.b_d = s[keep_b], t[keep_b], dist[keep_b].to(M.dtype)
        self.c_s, self.c_t, self.c_d = s[keep_c], t[keep_c], dist[keep_c].to(M.dtype)

    # ------------------------------------------------------------------ inputs of the rows
    def aggregate(self, cap, rho):
        """Per node: P^ren [K, B, N], P^tot [K, B, N], the aggregate traditional capacity C [K, B, N] and
        ramp room rho^T [K, N] (module docstring). With C below sum Pbar^T (several traditional units whose
        capacities change within the block), the row (45b) with s = t is tighter than (46); Step 3 keeps it."""
        P_ren = cap @ self.M_ren.T
        P_tot = cap @ self.M.T
        c = cap.mean(dim=1)                                                    # [K, G]
        use = self.M_trad[None, :, :].bool() & (c[:, None, :] > 0)             # [K, N, G]
        c_sum = (c @ self.M_trad.T)                                            # [K, N]
        inf = torch.tensor(float("inf"), dtype=cap.dtype, device=cap.device)
        c_safe = torch.where(c > 0, c, torch.ones_like(c))
        cap_ratio = torch.where(use[:, None], (cap / c_safe[:, None, :])[:, :, None, :], inf).amin(dim=3)  # [K, B, N]
        rho_ratio = torch.where(use, (rho / c_safe)[:, None, :], inf).amin(dim=2)                         # [K, N]
        has = use.any(dim=2)                                                   # [K, N]
        C = torch.where(has[:, None, :], c_sum[:, None, :] * cap_ratio, torch.zeros_like(P_tot))
        rho_T = torch.where(has, c_sum * rho_ratio, torch.zeros_like(c_sum))
        return P_ren, P_tot, C, rho_T

    def imports(self, f):
        """Net import per node, [K, B, N] for flows [K, B, L]."""
        return f @ self.A.T

    def ramp_rows(self, imp, D, P_ren, C, rho_T):
        """Left and right sides of the cross-hour rows (45b) and (45c): a [K, J, N], b [K, J, N]."""
        a_b = -imp[:, self.b_s]
        b_b = P_ren[:, self.b_s] + C[:, self.b_t] + rho_T[:, None, :] * self.b_d[None, :, None]
        a_c = imp[:, self.c_t] - imp[:, self.c_s]
        b_c = D[:, self.c_t] + P_ren[:, self.c_s] + rho_T[:, None, :] * self.c_d[None, :, None]
        return torch.cat([a_b, a_c], dim=1), torch.cat([b_b, b_c], dim=1)

    # ------------------------------------------------------------------ the repair
    def __call__(self, f0, D, cap, rho):
        """Returns a dict with f1, f2 [K, B, L], beta [K, B], k [K], imp2 [K, B, N] (net import at f2) and
        the violations of eq. (52), per block [K]: v_imp, v_exp at f0, v_ramp at f1."""
        P_ren, P_tot, C, rho_T = self.aggregate(cap, rho)
        one = torch.ones((), dtype=f0.dtype, device=f0.device)
        inf = torch.tensor(float("inf"), dtype=f0.dtype, device=f0.device)

        imp0 = self.imports(f0)
        v_imp = torch.relu(imp0 - D).sum(dim=(1, 2))
        v_exp = torch.relu(-imp0 - P_tot).sum(dim=(1, 2))

        # Step 2: per-hour factor (46)-(47)
        pos, neg = imp0 > 0, imp0 < 0
        ratio = torch.where(pos, D / torch.where(pos, imp0, one),
                            torch.where(neg, P_tot / torch.where(neg, -imp0, one), inf))
        beta = self._factor(ratio.amin(dim=2))
        f1 = beta[:, :, None] * f0
        imp1 = beta[:, :, None] * imp0

        # Step 3: block factor over the cross-hour rows (48)-(49)
        a, b = self.ramp_rows(imp1, D, P_ren, C, rho_T)
        v_ramp = torch.relu(a - b).sum(dim=(1, 2))
        bad = a > b
        k = torch.where(bad, b / torch.where(bad, a, one), inf).flatten(1).amin(dim=1)
        k = self._factor(k)
        f2 = k[:, None, None] * f1
        return dict(f1=f1, f2=f2, beta=beta, k=k, imp2=k[:, None, None] * imp1,
                    v_imp=v_imp, v_exp=v_exp, v_ramp=v_ramp)

    def _factor(self, x):
        """min(1, x), with x within `keep` of 1 set to 1 and the margin applied where it shrinks."""
        one = torch.ones_like(x)
        return torch.where(x >= 1.0 - self.keep, one, x * (1.0 - self.margin))

    def max_row_violation(self, f, D, cap, rho):
        """Largest violation in MW of any row (45) (single-hour (46) included) per block [K]; <= 0 means the
        flows admit a ramp-feasible dispatch."""
        P_ren, P_tot, C, rho_T = self.aggregate(cap, rho)
        imp = self.imports(f)
        a, b = self.ramp_rows(imp, D, P_ren, C, rho_T)
        single = torch.maximum(imp - D, -imp - P_tot).flatten(1).amax(dim=1)
        return torch.maximum(single, (a - b).flatten(1).amax(dim=1))
