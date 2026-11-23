"""The block pipeline offline on the labelled block dataset.

Reads one split of the block problem set (gen_GEP/solve_for_train.py --ramp-block-hours 4; default the test split),
runs a flow network (a Time-Expanded GNN run of flowfirst/train_block.py, or an hourly flow-first network on the
blocks' hours) through two block pipelines, and for every block compares against its exact labels

  * level A:        the hourly pipeline on the same flows (merit-order fill and hourly prices, ramp rows
                    unchecked, so U may be infeasible)
  * plan A dp:      the dynamic-programming pipeline (window step, per-node program, flow shrink, cut)
  * plan A repair:  the paper's pipeline (flowfirst/dispatch.py: per-hour and block-wide flow scaling, merit-order
                    screen, node LP where the screen breaks a ramp limit; cut = the better of the hourly and the
                    node prices, flowfirst.dispatch.pipeline_bound)

reporting the cost gap (U - Q*)/Q*, the bound gap (Q* - L)/Q*, the cut-slope error, how each block
finished and the time, split into the hard cases:
  binding       Q* > Q_free (the ramp rows change the optimum), bucketed by ramp impact (Q* - Q_free)/Q*
  violated      the hourly sorted dispatch breaks a ramp row (level A is infeasible)
  class         instance class of the manifest
and a list of the worst blocks. The output keys are those of the earlier evaluation folders.

Run from the repo root:
  venv/bin/python3 flowfirst/eval_block_ladder.py --run-dir flowfirst/runs/flowfirst-spacetime-dp-e250 \
      --weights model_best.pt --out flowfirst/runs/ramp-ladder-eval/dp-e250
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
torch.set_default_dtype(torch.float64)

from flowfirst.block import (BlockLadder, BlockSystem, RUNG_FILL, RUNG_R4, RUNG_SHRINK,  # noqa: E402
                             block_inputs, network_flows)
from flowfirst.rampdp import RampDP  # noqa: E402
from flowfirst.dataset import load_or_create  # noqa: E402
from flowfirst.dispatch import BlockPipeline, pipeline_bound  # noqa: E402
from flowfirst.fill import MeritOrderFill  # noqa: E402
from flowfirst.TimeExpandedGNN import VARIANTS, load_time_expanded, ramp_frac, time_expanded_dispatch  # noqa: E402
from flowfirst.dual import build_net_for_data  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl")
p.add_argument("--split", default="test", choices=("train", "valid", "test", "all"))
p.add_argument("--run-dir", default="flowfirst/runs/flowfirst-harvest", help="flow-first run whose network predicts the flows")
p.add_argument("--weights", default="model.pt")
p.add_argument("--solver", default="gurobi")
p.add_argument("--polish-sweeps", type=int, default=None,
               help="default 0 for a Time-Expanded GNN run (as its validation), else 1")
p.add_argument("--worst", type=int, default=15, help="worst blocks to list")
p.add_argument("--out", default="flowfirst/runs/ramp-ladder-eval")
a = p.parse_args()

ds = pickle.load(open(a.data, "rb"))             # a GEPOperationalProblemSet after set_ramping(B)
bi, B, N = ds.block_info, ds.ramp_block_hours_, ds.num_n
sel = np.ones(len(bi["split"]), dtype=bool) if a.split == "all" else bi["split"] == a.split
K = int(sel.sum())
D = ds.X[torch.as_tensor(sel)][:, :B * N].numpy().reshape(K, B, N)
apmax, u = bi["apmax"][sel], bi["u"][sel]
Q = ds.opt_targets["obj"].numpy()[sel]
Q_free, bind, impact = bi["Q_free"][sel], bi["binding"][sel], bi["ramp_impact"][sel]
slope_x, cls = bi["slope"][sel], bi["class"][sel]
inst, start = bi["inst"][sel], bi["start_hour"][sel]

run_args = json.load(open(os.path.join(a.run_dir, "args.json")))
data, _ = load_or_create(run_args["config"])
# A Time-Expanded GNN run (flowfirst/train_block.py) reads whole block rows; every other run is an hourly network
# on the blocks' hours. Both give hourly flows [K*B, L].
time_expanded = run_args["variant"] in VARIANTS
if a.polish_sweeps is None:
    a.polish_sweeps = 0 if time_expanded else 1
MODE = "dp"
if time_expanded:
    net = load_time_expanded(a.run_dir, data, ds, weights=a.weights)
else:
    net = build_net_for_data(run_args, data, a.run_dir, weights=a.weights)
X_blocks = ds.X[torch.as_tensor(sel)]


def flows(sweeps):
    """Hourly flows [K*B, L] of the network after `sweeps` polish sweeps."""
    if time_expanded:
        return time_expanded_dispatch(net, data, X_blocks, sweeps)
    return network_flows(net, data, block_inputs(D, apmax, u), sweeps)


system = BlockSystem.from_operational(ds, ds.ramp_limits(), B, solver=a.solver)
os.makedirs(a.out, exist_ok=True)

t0 = time.perf_counter()
f = flows(a.polish_sweeps)
t_net = time.perf_counter() - t0
res = {MODE: BlockLadder(system, data).run_dp(D, apmax, u, f, RampDP.from_data(data, ramp_frac(ds)))}
print(f"{MODE}: {res[MODE].stats['times']['total']:.1f}s", flush=True)
a.modes = [MODE]

# the paper's pipeline on the same flows
G = ds.num_g
t0 = time.perf_counter()
pipe = BlockPipeline(data, ramp_frac(ds), B, solver=a.solver)
tt = lambda z: torch.as_tensor(np.asarray(z, dtype=float))
with torch.no_grad():
    rep = pipe(f.reshape(K, B, -1), tt(D), tt(apmax * u[:, None, :]), X_blocks[:, B * (N + G):])
t_rep = time.perf_counter() - t0
L_rep, slopes_rep, share_node_prices = pipeline_bound(system, BlockLadder(system, data).recovery, rep, D, apmax, u)
t_rep_cut = time.perf_counter() - t0 - t_rep
viol_rep = system.max_violation(rep["p"].numpy(), rep["f2"].numpy(), rep["md"].numpy(), D, apmax, u)
print(f"repair: {t_rep:.1f}s (+ cut {t_rep_cut:.1f}s)", flush=True)

# The hourly pipeline before the window step: the merit-order fill on the network's flows straight out of the
# sigmoid ("clip") and after the polish. Ramp rows are not checked here, so a dispatch may break them, or leave
# md outside [0, D]; `feasible` says whether every row of the block LP holds.
fill = MeritOrderFill(data)
X_h = block_inputs(D, apmax, u)


def stage(fl):
    with torch.no_grad():
        p_s, md_s, _ = fill(X_h[:, :N], X_h[:, N:], fl)
    p_s, md_s = p_s.numpy().reshape(K, B, -1), md_s.numpy().reshape(K, B, N)
    U_s = (p_s @ system.V).sum(1) + system.voll * np.abs(md_s).sum((1, 2))
    return U_s, system.max_violation(p_s, fl.numpy().reshape(K, B, -1), md_s, D, apmax, u) <= 1e-6


stages = {"clip": stage(flows(0)), "polish": stage(f)}
st = res[MODE].stats
violated = ~stages["polish"][1]          # the hourly sorted dispatch broke a ramp row (or md bounds)

scale = np.maximum(np.abs(Q), 1e-9)


# floor: a block whose exact slope is ~0 (no capacity or ramp row binds) would divide by ~0
slope_floor = 1e-2 * np.median(np.abs(slope_x).sum(1)[np.abs(slope_x).sum(1) > 0])


def slope_err(sl):
    return np.abs(sl - slope_x).sum(1) / np.maximum(np.abs(slope_x).sum(1), slope_floor)


def measures(U, L, slopes, rung=None):
    out = dict(cost_gap=(U - Q) / scale, bound_gap=(Q - L) / scale, slope_err=slope_err(slopes))
    if rung is not None:
        out["rung"] = rung
    return out


methods = {"level A": measures(st["U_hourly"], st["L_hourly"], st["slopes_hourly"])}
for m in a.modes:
    methods[f"plan A {m}"] = measures(res[m].U, res[m].L, res[m].slopes, res[m].rung)
methods["plan A repair"] = measures(rep["U"].numpy(), L_rep, slopes_rep)

buckets = [("non-binding", ~bind),
           ("binding, impact <= 0.1%", bind & (impact <= 1e-3)),
           ("binding, 0.1% - 1%", bind & (impact > 1e-3) & (impact <= 1e-2)),
           ("binding, 1% - 5%", bind & (impact > 1e-2) & (impact <= 5e-2)),
           ("binding, > 5%", bind & (impact > 5e-2)),
           ("binding (all)", bind),
           ("violated", violated),
           ("violated, non-binding", violated & ~bind),
           ("all", np.ones(K, dtype=bool))]
buckets += [(f"class {c}", cls == c) for c in np.unique(cls)]
buckets += [(f"class {c}, binding", (cls == c) & bind) for c in np.unique(cls)]


def stats(x, mask):
    x = x[mask]
    if x.size == 0:
        return None
    return dict(mean=float(x.mean()), p50=float(np.median(x)), p90=float(np.quantile(x, 0.9)),
                p99=float(np.quantile(x, 0.99)), max=float(x.max()))


summary = dict(data=a.data, split=a.split, blocks=K, binding_share=float(bind.mean()),
               violated_share=float(violated.mean()), run_dir=a.run_dir,
               network_ms_per_block=1e3 * t_net / K, buckets={})
for name, mask in buckets:
    entry = dict(n=int(mask.sum()))
    for meth, ms in methods.items():
        entry[meth] = {k: stats(v, mask) for k, v in ms.items() if k != "rung"}
        entry[meth]["total_cost_gap"] = float(((ms["cost_gap"] * scale)[mask]).sum() / max(Q[mask].sum(), 1e-9))
        if "rung" in ms:
            entry[meth]["rung_share"] = {r: float((ms["rung"][mask] == v).mean()) if mask.any() else None
                                         for r, v in (("fill", RUNG_FILL), ("R4", RUNG_R4), ("shrink", RUNG_SHRINK))}
    summary["buckets"][name] = entry
for m in a.modes:
    s = res[m].stats
    summary[f"plan A {m}"] = dict(ladder_ms_per_block=1e3 * s["times"]["total"] / K,
                                  times_s={k: float(v) for k, v in s["times"].items()},
                                  n_r2=s["n_r2"], n_r3=s["n_r3"], n_r4=s["n_r4"],
                                  share_dual_repaired=s["share_dual_repaired"],
                                  max_rel_violation=s["max_rel_violation"],
                                  md_added_share=float((res[m].md.sum((1, 2)) - st["md_hourly"]).sum()
                                                       / max(st["md_hourly"].sum(), 1e-9)))

summary["plan A repair"] = dict(ms_per_block=1e3 * t_rep / K, cut_ms_per_block=1e3 * t_rep_cut / K,
                               hours_scaled=float((rep["beta"] < 1).double().mean()),
                               blocks_k_scaled=float((rep["k"] < 1).double().mean()),
                               node_lp_share=float(rep["lp"].double().mean()),
                               share_node_prices=share_node_prices, max_rel_violation=float(viol_rep.max()),
                               v_mean_mw={n: float(rep[f"v_{n}"].mean()) for n in ("imp", "exp", "ramp")})
json.dump(summary, open(os.path.join(a.out, f"summary_{a.split}.json"), "w"), indent=2)
np.savez_compressed(os.path.join(a.out, f"blocks_{a.split}.npz"), idx=np.flatnonzero(sel), Q=Q, Q_free=Q_free,
                    binding=bind, violated=violated, impact=impact,
                    **{f"{meth.replace(' ', '_').replace('/', '_')}_{k}": v for meth, ms in methods.items() for k, v in ms.items()},
                    **{f"stage_{s}_cost_gap": (U_s - Q) / scale for s, (U_s, _) in stages.items()},
                    **{f"stage_{s}_feasible": ok for s, (_, ok) in stages.items()})


def pct(x, w=8):
    return f"{'-':>{w}s}" if x is None else f"{100 * x:{w}.2f}%"


print(f"\n{K} {a.split} blocks: {100 * bind.mean():.2f}% binding ({int(bind.sum())}), "
      f"{100 * violated.mean():.2f}% violated by the hourly dispatch ({int(violated.sum())}); network {summary['network_ms_per_block']:.3f} ms/block")
for m in a.modes:
    s = summary[f"plan A {m}"]
    print(f"plan A {m}: {s['ladder_ms_per_block']:.3f} ms/block, blocks with shrunk flows {s['n_r3']}, "
          f"zero-flow fallback {s['n_r4']}, max violation {s['max_rel_violation']:.1e}, "
          f"unmet demand added {100 * s['md_added_share']:.1f}%")

s = summary["plan A repair"]
print(f"plan A repair: {s['ms_per_block']:.3f} ms/block (+ cut {s['cut_ms_per_block']:.3f}), hours scaled "
      f"{100 * s['hours_scaled']:.2f}%, blocks scaled block-wide {100 * s['blocks_k_scaled']:.2f}%, node-blocks "
      f"through the LP {100 * s['node_lp_share']:.2f}%, max violation {s['max_rel_violation']:.1e}, cut from node "
      f"prices {100 * s['share_node_prices']:.1f}%")

for meas, title in (("cost_gap", "cost gap (U - Q*)/Q*"), ("bound_gap", "bound gap (Q* - L)/Q*"),
                    ("slope_err", "cut-slope error |s - s*|_1 / max(|s*|_1, 1% of median)")):
    print(f"\n{title}: mean / p50 / p99 / max")
    print(f"{'bucket':30s} {'n':>5s} " + " ".join(f"{meth:>40s}" for meth in methods))
    for name, _ in buckets:
        e = summary["buckets"][name]
        cells = []
        for meth in methods:
            sv = e[meth][meas]
            cells.append(f"{'-':>40s}" if sv is None else
                         f"{pct(sv['mean'], 7)} {pct(sv['p50'], 7)} {pct(sv['p99'], 7)} {pct(sv['max'], 7)}"[-40:].rjust(40))
        print(f"{name:30s} {e['n']:5d} " + " ".join(cells))

print(f"\naggregate cost gap sum(U - Q*)/sum(Q*)")
print(f"{'bucket':30s} {'n':>5s} " + " ".join(f"{meth:>24s}" for meth in methods))
for name, _ in buckets:
    e = summary["buckets"][name]
    print(f"{name:30s} {e['n']:5d} " + " ".join(f"{pct(e[meth]['total_cost_gap'], 23)}" for meth in methods))

print("\nhow each block finished (the program at the network's flows / zero-flow fallback / shrunk flows)")
for name in ("non-binding", "binding (all)", "binding, > 5%", "violated", "all"):
    e = summary["buckets"][name]
    print(f"{name:30s} " + "   ".join(f"{m}: " + " ".join(pct(e[f'plan A {m}']['rung_share'][r], 6) for r in ('fill', 'R4', 'shrink'))
                                       for m in a.modes))

m0 = f"plan A {a.modes[0]}"
cg = methods[m0]["cost_gap"]
for title, mask in (("all blocks", np.ones(K, dtype=bool)), ("binding blocks", bind)):
    print(f"\nworst {a.worst} {title} by {m0} cost gap")
    print(f"{'inst':>4s} {'class':16s} {'hour':>5s} {'bind':>5s} {'impact':>8s} {'viol':>5s} {'rung':>4s} "
          f"{'cost gap':>9s} {'bound gap':>9s} {'slope err':>9s} {'lvlA cost':>9s} {'Q*':>10s}")
    for k in np.flatnonzero(mask)[np.argsort(-cg[mask])][:a.worst]:
        print(f"{inst[k]:4d} {cls[k]:16s} {start[k]:5d} {str(bool(bind[k])):>5s} {pct(impact[k], 7)} {str(bool(violated[k])):>5s} "
              f"{methods[m0]['rung'][k]:4d} {pct(cg[k], 8)} {pct(methods[m0]['bound_gap'][k], 8)} "
              f"{pct(methods[m0]['slope_err'][k], 8)} {pct(methods['level A']['cost_gap'][k], 8)} {Q[k]:10.3f}")
print(f"\nsaved {a.out}/summary_{a.split}.json and blocks_{a.split}.npz")
