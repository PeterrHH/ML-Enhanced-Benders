"""Train the Time-Expanded GNN on the ramping block set (paper Section 13.4).

Unsupervised, like the hourly flow-first runs. The network predicts line flows only. Two versions:

  default        eq. (51) without the Lagrangian terms: U_b(f2), the block cost of the repaired flows
                 (flowfirst/repair.py Steps 2-3, then flowfirst/dispatch.py: merit-order screen, node LP where the
                 screen breaks a ramp limit), gradient = the node prices, carried through the repair by autograd.
  --lagrangian   eq. (51) in full: U_b(f2) + sum_k (mu_k v_bk + kappa/2 v_bk^2), k in {imp, exp, ramp},
                 v_imp and v_exp at the flows before Step 2, v_ramp after it (eq. 52). mu starts at
                 --mu-init and after every epoch moves by dual ascent, mu_k <- max(0, mu_k + kappa v_k),
                 v_k the epoch's mean violation per block in MW (eq. 53).

Validation runs the paper's pipeline (repair + screen + node LP) on the valid split every evaluation, for every
version. The labels are only read there. model_best.pt is the epoch with the lowest val/gap_total, sum(U - Q*) / sum(Q*)
of the paper's pipeline.

Weights start at random. --init-from a flowfirst-gnn run instead loads its weights into the
per-hour part (the cross-hour connections start at zero, so epoch 0 is that hourly network's flows).

--device picks where the network, the repair and the merit-order screen run: cuda, cpu, or auto (default: cuda
when present, else cpu). Always float64. The node LPs and the labels stay on the CPU. Weights
are initialised and batches drawn on the CPU, so a seed starts the same run on either device.

Run from the repo root:
  venv/bin/python3 -m flowfirst.train_block --tag e100
  venv/bin/python3 -m flowfirst.train_block --lagrangian --tag e100
Writes flowfirst/runs/flowfirst-time-expanded-{repair,repair-lagr}[-tag]/ with the same files as flowfirst/train.py.

--repeat N trains N times on the same data with seeds --seed, --seed+1, ... (starting weights and batch order) to
show the result is not one lucky run. The run folder then holds one complete run per repeat, repeat-<i>/ (seed --seed+i), each loadable
on its own like a single run, and a summary.json with the mean, std, min and max of the validation gap over the seeds.
"""
import argparse
import copy
import csv
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from devices import resolve_device_name
from flowfirst.dataset import resolve_config
from flowfirst.dispatch import BlockPipeline
from flowfirst.TimeExpandedGNN import VARIANT, build_time_expanded, ramp_frac
from flowfirst.train import RUNS_DIR, Tee, init_wandb, make_run_dir
from paths import resolve_roots, topology_tag, under_root

torch.set_default_dtype(torch.float64)
GNN_KEYS = ("gnn_hidden", "gnn_rounds", "gnn_no_id_embed", "gnn_layernorm", "gnn_antisym")
KINDS = ("imp", "exp", "ramp")


def find_block_data(args):
    """The block set gen_GEP/solve_for_train.py built for a config: its system and its ramp_block_hours."""
    B = int(args["Benders_args"].get("ramp_block_hours") or 1)
    if B == 1:
        raise SystemExit("The config's ramp_block_hours is 1 (hourly). This trainer needs blocks: set it above 1, or "
                         "train an hourly network with flowfirst.train or main.py.")
    stem = under_root(f"data/ED_data_gen/GEP_block_data_{topology_tag(args)}_H*_B{B}_*.pkl", resolve_roots(args)["data_root"])
    found = sorted(f for f in glob.glob(stem) if not f.endswith("_hourly.pkl"))
    if len(found) != 1:
        raise SystemExit(f"{'No' if not found else 'Several'} block sets match {stem}"
                         + "".join(f"\n  {f}" for f in found) + "\nBuild it with gen_GEP/, or pass --block-data.")
    return found[0]


def violations(res):
    """[K, 3] violations of eq. (52) in MW, columns KINDS."""
    return torch.stack([res["v_imp"], res["v_exp"], res["v_ramp"]], dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.json",
                    help="run config: its system and ramp_block_hours pick the block set; also the wandb settings")
    ap.add_argument("--block-data", default=None, help="block set to train on; default: the one built for --config")
    ap.add_argument("--system-data", default=None, help="ignored: the block set holds the grid. Kept for older job scripts.")
    ap.add_argument("--lagrangian", action="store_true", help="add the augmented-Lagrangian terms")
    ap.add_argument("--kappa", type=float, default=1e-2,
                    help="weight of the quadratic term and step of the dual ascent, per MW of violation")
    ap.add_argument("--mu-init", type=float, default=0.0, help="starting price of one MW of violation, every kind")
    ap.add_argument("--init-from", default=None, help="flowfirst-gnn run whose weights start the per-hour part; default random")
    ap.add_argument("--init-weights", default="model_best.pt")
    ap.add_argument("--gnn-hidden", type=int, default=None, help="default: the --init-from run's, else 128")
    ap.add_argument("--gnn-rounds", type=int, default=None, help="default: the --init-from run's, else 3")
    ap.add_argument("--gnn-no-id-embed", action="store_true")
    ap.add_argument("--gnn-layernorm", action="store_true")
    ap.add_argument("--gnn-antisym", action="store_true")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=512, help="blocks per step (512 blocks = 2048 hours)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                    help="auto: cuda when present, else cpu. cuda fails if there is no GPU.")
    ap.add_argument("--solver", default="gurobi", help="LP solver of the node LPs")
    ap.add_argument("--copies", type=int, default=64, help="node-blocks per node-LP solve")
    ap.add_argument("--eval-batch-size", type=int, default=1024,
                    help="blocks per validation pass (validation runs in chunks so large grids fit on the GPU)")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1,
                    help="train this many times with seeds --seed, --seed+1, ...; above 1 each run is a subfolder "
                         "repeat-<i> (seed --seed+i) of one run folder, whose summary.json has the mean and spread over the seeds")
    ap.add_argument("--tag", default="")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-mode", default=None)
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument("--wandb-group", default=None)
    cli = ap.parse_args()
    cli.variant = VARIANT
    cli.device = resolve_device_name(cli.device)
    version = "repair-lagr" if cli.lagrangian else "repair"

    with open(resolve_config(cli.config)) as fh:
        args = json.load(fh)
    cli.block_data = cli.block_data or find_block_data(args)
    ds = pickle.load(open(cli.block_data, "rb"))           # GEPOperationalProblemSet after set_ramping(B)
    bi, B = ds.block_info, ds.ramp_block_hours_
    X, Q = ds.X, ds.opt_targets["obj"].numpy()
    split = bi["split"]
    train_idx = torch.as_tensor(np.flatnonzero(split == "train"))
    valid = split == "valid"
    X_train, X_valid = X[train_idx], X[torch.as_tensor(valid)]
    n_train = len(train_idx)

    init_args = None
    if cli.init_from is not None:
        init_args = json.load(open(Path(cli.init_from) / "args.json"))
        if init_args["variant"] != "flowfirst-gnn":
            raise SystemExit(f"--init-from needs a flowfirst-gnn run, got {init_args['variant']}")
    for k, default in (("gnn_hidden", 128), ("gnn_rounds", 3)):
        if getattr(cli, k) is None:
            setattr(cli, k, init_args[k] if init_args else default)
    if init_args:
        for k in ("gnn_no_id_embed", "gnn_layernorm", "gnn_antisym"):
            setattr(cli, k, bool(init_args.get(k, False)))
        if init_args["gnn_hidden"] != cli.gnn_hidden or init_args["gnn_rounds"] != cli.gnn_rounds:
            raise SystemExit("--gnn-hidden / --gnn-rounds must match the --init-from run")

    if cli.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    root = Path(cli.runs_dir or RUNS_DIR)
    if cli.repeat == 1:
        runs = [(cli.seed, make_run_dir(root, f"{VARIANT}-{version}", cli.tag))]
    else:
        parent = make_run_dir(root, f"{VARIANT}-{version}", cli.tag)
        runs = [(cli.seed + i, parent / f"repeat-{i}") for i in range(cli.repeat)]
        for _, d in runs:
            d.mkdir()
        cli.wandb_group = cli.wandb_group or parent.name         # the repeats side by side in W&B

    base_stdout, summaries = sys.stdout, []
    for seed, run_dir in runs:
        run_cli = copy.copy(cli)
        run_cli.seed = seed
        try:
            summaries.append(train_one(run_cli, args, ds, B, version, init_args, X_train, X_valid, valid, Q, bi,
                                       n_train, run_dir))
        finally:
            if sys.stdout is not base_stdout:
                sys.stdout.file.close()
                sys.stdout = base_stdout
    if len(runs) > 1:
        write_repeat_summary(parent, summaries)


def write_repeat_summary(parent, summaries):
    """parent/summary.json: every seed's summary, and mean / std / min / max over the seeds of the gaps."""
    out = {"n_runs": len(summaries), "runs": summaries}
    for key in ("best_gap_total", "final_gap_total", "best_epoch"):
        x = np.array([s[key] for s in summaries], dtype=float)
        out[key] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max())}
    with open(parent / "summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    b = out["best_gap_total"]
    print(f"{len(summaries)} seeds: best val gap total {b['mean']:.5f} +- {b['std']:.5f} "
          f"(min {b['min']:.5f}, max {b['max']:.5f}); saved in {parent}")


def train_one(cli, args, ds, B, version, init_args, X_train, X_valid, valid, Q, bi, n_train, run_dir):
    """One training run with seed cli.seed, written to run_dir. Returns its summary (summary.json)."""
    torch.manual_seed(cli.seed)
    net = build_time_expanded({k: getattr(cli, k) for k in GNN_KEYS}, ds, ds, X_train)
    if init_args:
        net.hourly.load_state_dict(torch.load(Path(cli.init_from) / cli.init_weights, map_location="cpu", weights_only=True))
    net.to(cli.device)                                     # before the optimizer, after the CPU initialisation
    opt = torch.optim.Adam(net.parameters(), lr=cli.lr)
    grid = copy.copy(ds)                                 # the pipeline works where its grid tensors are
    for name in ("node_to_gen_mask", "lineflow_mask", "cost_vec"):
        setattr(grid, name, getattr(ds, name).to(cli.device))
    pipe = BlockPipeline(grid, ramp_frac(ds), B, solver=cli.solver, copies=cli.copies)
    slow_names = ["_".join(ds.G[g]) for g in net.slow.tolist()]
    mu = torch.full((len(KINDS),), cli.mu_init if cli.lagrangian else 0.0, device=cli.device)

    # validation: the paper's pipeline on the valid split
    Q_v, bind_v = Q[valid], bi["binding"][valid]
    scale_v = np.maximum(np.abs(Q_v), 1e-9)
    X_train, X_valid = X_train.to(cli.device), X_valid.to(cli.device)

    def validate():
        net.eval()
        keys, parts = ("U", "beta", "k", "lp", "v_ramp"), []
        with torch.no_grad():
            for i in range(0, X_valid.shape[0], cli.eval_batch_size):
                xb = X_valid[i:i + cli.eval_batch_size]
                out = pipe(net(xb)[0], *net.split(xb))
                parts.append({key: out[key] for key in keys})
                del out
        res = {key: torch.cat([p[key] for p in parts]) for key in keys}
        U = res["U"].cpu().numpy()
        total = lambda x, m: float(((x - Q_v)[m]).sum() / np.abs(Q_v[m]).sum())
        every = np.ones_like(bind_v)
        gap = (U - Q_v) / scale_v
        k = res["k"]
        return {"val/gap_total": total(U, every), "val/gap_total_binding": total(U, bind_v),
                "val/gap_total_nonbinding": total(U, ~bind_v), "val/gap_mean": float(gap.mean()),
                "val/gap_median": float(np.median(gap)),
                "val/hours_scaled": float((res["beta"] < 1).double().mean()),
                "val/blocks_k_scaled": float((k < 1).double().mean()),
                "val/k_min": float(k.min()),
                "val/node_lp_share": float(res["lp"].double().mean()),
                "val/v_ramp": float(res["v_ramp"].mean())}

    sys.stdout = Tee(run_dir / "train.log")
    print("command:", " ".join(sys.argv))
    writer = SummaryWriter(log_dir=str(run_dir))
    wandb_run = init_wandb(cli, args, run_dir, None)
    n_params = sum(p.numel() for p in net.parameters())
    with open(run_dir / "args.json", "w") as fh:
        json.dump({**vars(cli), "version": version, "block_hours": B, "n_train": n_train,
                   "n_valid": int(valid.sum()), "n_params": n_params,
                   "slow_technologies": [list(ds.G[g]) for g in net.slow.tolist()]}, fh, indent=2)
    dev = next(net.parameters()).device
    print("training on: " + ("CPU" if dev.type == "cpu" else f"GPU ({dev}, {torch.cuda.get_device_name(dev)})"))
    print(f"run dir: {run_dir}   params: {n_params}   train/valid blocks: {n_train}/{int(valid.sum())}   "
          f"ramp-limited: {slow_names}   version: {version}   init: {cli.init_from or 'random'}")

    csv_rows, best = [], {"epoch": -1, "val/gap_total": float("inf")}

    def log(epoch, train_stats, do_eval):
        row = {"epoch": epoch, **train_stats}
        if do_eval:
            row.update(validate())
        for k, v in row.items():
            if k != "epoch":
                writer.add_scalar(k, v, epoch)
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        csv_rows.append(row)
        if do_eval and row["val/gap_total"] < best["val/gap_total"]:
            best.update(epoch=epoch, **{"val/gap_total": row["val/gap_total"]})
            torch.save(net.state_dict(), run_dir / "model_best.pt")
        if do_eval and (epoch % cli.log_every == 0 or epoch == cli.epochs):
            train = f"{row['loss/train_total']:12.2f}" if "loss/train_total" in row else " " * 12
            lagr = (" mu " + " ".join(f"{n}={float(m):.3g}" for n, m in zip(KINDS, mu, strict=True))
                    if cli.lagrangian else "")
            print(f"epoch {epoch:4d} | train {train}{lagr} | val gap total {row['val/gap_total']:.5f} "
                  f"(binding {row['val/gap_total_binding']:.4f}) mean {row['val/gap_mean']:.4f} | "
                  f"hours scaled {row['val/hours_scaled']:.4f}, "
                  f"blocks k<1 {row['val/blocks_k_scaled']:.4f}, node LP {row['val/node_lp_share']:.4f} | "
                  f"v MW ramp {row['val/v_ramp']:.2f}", flush=True)

    log(0, {}, True)
    shuffle_gen = torch.Generator().manual_seed(cli.seed)
    t0 = time.time()
    for epoch in range(1, cli.epochs + 1):
        net.train()
        sums, v_sum, count = {}, torch.zeros(len(KINDS), device=cli.device), 0
        perm = torch.randperm(n_train, generator=shuffle_gen).to(cli.device)
        for i in range(0, n_train, cli.batch_size):
            xb = X_train[perm[i:i + cli.batch_size]]
            opt.zero_grad()
            res = pipe(net(xb)[0], *net.split(xb))
            v = violations(res)
            lagr = (v @ mu + 0.5 * cli.kappa * (v ** 2).sum(dim=1)) if cli.lagrangian else torch.zeros_like(res["cost"])
            loss = (res["cost"] + lagr).mean()
            parts = {"loss/train_total": loss, "loss/train_cost": res["U"].mean(), "loss/train_lagrangian": lagr.mean(),
                     "train/v_ramp": res["v_ramp"].mean(),
                     "train/node_lp_share": res["lp"].double().mean(),
                     "train/hours_scaled": (res["beta"] < 1).double().mean(),
                     "train/blocks_k_scaled": (res["k"] < 1).double().mean()}
            v_sum += v.detach().sum(dim=0)
            loss.backward()
            opt.step()
            for name, x in parts.items():
                sums[name] = sums.get(name, 0.0) + float(x.detach()) * xb.shape[0]
            count += xb.shape[0]
        stats = {**{name: s / count for name, s in sums.items()}, "train/lr": opt.param_groups[0]["lr"]}
        if cli.lagrangian:
            stats.update({f"train/mu_{n}": float(m) for n, m in zip(KINDS, mu, strict=True)})
            mu = torch.relu(mu + cli.kappa * v_sum / count)               # dual ascent, eq. (53)
        do_eval = epoch % cli.eval_every == 0 or epoch == cli.epochs
        log(epoch, stats, do_eval)

    print(f"training time: {time.time() - t0:.1f}s")
    torch.save(net.state_dict(), run_dir / "model.pt")
    final = next(r for r in reversed(csv_rows) if "val/gap_total" in r)
    summary = {"version": version, "final_epoch": final["epoch"], "final_gap_total": final["val/gap_total"],
               "best_epoch": best["epoch"], "best_gap_total": best["val/gap_total"],
               "final_mu": dict(zip(KINDS, mu.tolist(), strict=True))}
    with open(run_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    keys = list(dict.fromkeys(k for r in csv_rows for k in r))
    with open(run_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    writer.close()
    if wandb_run is not None:
        wandb_run.summary.update(summary)
        wandb_run.finish()
    print(f"final val gap total {final['val/gap_total']:.5f} at epoch {final['epoch']}; best "
          f"{best['val/gap_total']:.5f} at epoch {best['epoch']} (model_best.pt); saved in {run_dir}")
    return {"seed": cli.seed, "run_dir": str(run_dir), **summary}


if __name__ == "__main__":
    main()
