"""Train the Time-Expanded GNN on the ramping block set (paper Section 13.4).

Unsupervised, like the hourly flow-first runs. The network predicts line flows only. --loss picks the training
signal; the three versions of the experiment are

  --loss dp                    the dynamic-programming loss: cost of the best ramp-feasible dispatch given the raw
                               flows (flowfirst/rampdp.py), gradient = the program's node prices. The baseline.
  --loss repair                eq. (51) without the Lagrangian terms: U_b(f2), the block cost of the repaired
                               flows (flowfirst/repair.py Steps 2-3, then flowfirst/dispatch.py: merit-order screen,
                               node LP where the screen breaks a ramp limit), gradient = the node prices, carried
                               through the repair by autograd.
  --loss repair --lagrangian   eq. (51) in full: U_b(f2) + sum_k (mu_k v_bk + kappa/2 v_bk^2), k in {imp, exp, ramp},
                               v_imp and v_exp at the flows before Step 2, v_ramp after it (eq. 52). mu starts at
                               --mu-init and after every epoch moves by dual ascent, mu_k <- max(0, mu_k + kappa v_k),
                               v_k the epoch's mean violation per block in MW (eq. 53).

Validation runs the paper's pipeline (repair + screen + node LP) on the valid split every evaluation, for every
version, and also the earlier dynamic-programming pipeline (BlockLadder.run_dp) on the same flows for reference.
The labels are only read there. model_best.pt is the epoch with the lowest val/gap_total, sum(U - Q*) / sum(Q*)
of the paper's pipeline.

Weights start at random. --init-from a flowfirst-gnn run instead loads its weights into the
per-hour part (the cross-hour connections start at zero, so epoch 0 is that hourly network's flows).

--device picks where the network, the repair and the merit-order screen run: cuda, cpu, or auto (default: cuda
when present, else cpu). Always float64. The node LPs, the dynamic program and the labels stay on the CPU. Weights
are initialised and batches drawn on the CPU, so a seed starts the same run on either device.

Run from the repo root:
  venv/bin/python3 -m flowfirst.train_block --loss dp --tag e100
  venv/bin/python3 -m flowfirst.train_block --loss repair --tag e100
  venv/bin/python3 -m flowfirst.train_block --loss repair --lagrangian --tag e100
Writes flowfirst/runs/flowfirst-time-expanded-{dp,repair,repair-lagr}[-tag]/ with the same files as flowfirst/train.py.
"""
import argparse
import copy
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from devices import resolve_device_name
from flowfirst.block import BlockLadder, BlockSystem
from flowfirst.dataset import load_or_create, resolve_config
from flowfirst.dispatch import BlockPipeline
from flowfirst.rampdp import RampDP
from flowfirst.TimeExpandedGNN import VARIANT, build_time_expanded, dp_loss, ramp_frac
from flowfirst.train import RUNS_DIR, Tee, init_wandb, make_run_dir
from networks import line_bounds

torch.set_default_dtype(torch.float64)
GNN_KEYS = ("gnn_hidden", "gnn_rounds", "gnn_no_id_embed", "gnn_layernorm", "gnn_antisym")
KINDS = ("imp", "exp", "ramp")


def system_differences(data, ds):
    """Grid quantities on which `data` (where the network, repair and dispatch read the grid) and the block set
    `ds` (labels and validation) differ; empty when they describe one system."""
    as_np = lambda x: np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=float)
    (lb_d, ub_d), (lb_s, ub_s) = line_bounds(data), line_bounds(ds)
    pairs = {"variable costs": (data.cost_vec, ds.cost_vec), "VOLL": (data.pVOLL, ds.pVOLL),
             "generator nodes": (data.node_to_gen_mask, ds.node_to_gen_mask),
             "lines": (data.lineflow_mask, ds.lineflow_mask), "import limits": (lb_d, lb_s), "export limits": (ub_d, ub_s)}
    return [k for k, (x, y) in pairs.items() if as_np(x).shape != as_np(y).shape or not np.allclose(as_np(x), as_np(y))]


def violations(res):
    """[K, 3] violations of eq. (52) in MW, columns KINDS."""
    return torch.stack([res["v_imp"], res["v_exp"], res["v_ramp"]], dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block-data", default="data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl")
    ap.add_argument("--config", default="flowfirst/configs/config-3node-blockhours.json",
                    help="flow-first config of the same system, for the merit-order fill and the hourly GNN")
    ap.add_argument("--system-data", default=None,
                    help="pickle the grid (costs, VOLL, line limits, topology) is read from, e.g. the block set's "
                         "_hourly.pkl; default: the --config's direct_data_path. Only the grid is read from it.")
    ap.add_argument("--loss", choices=("repair", "dp"), default="repair")
    ap.add_argument("--lagrangian", action="store_true", help="add the augmented-Lagrangian terms (--loss repair)")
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
    ap.add_argument("--solver", default="gurobi", help="LP solver of the node LPs and of the BlockSystem")
    ap.add_argument("--copies", type=int, default=64, help="node-blocks per node-LP solve")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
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
    if cli.lagrangian and cli.loss != "repair":
        raise SystemExit("--lagrangian goes with --loss repair")
    version = "dp" if cli.loss == "dp" else "repair-lagr" if cli.lagrangian else "repair"

    if cli.system_data:
        with open(cli.system_data, "rb") as fh:
            data = pickle.load(fh)
        with open(resolve_config(cli.config)) as fh:
            args = json.load(fh)                           # only its wandb settings are read
    else:
        data, args = load_or_create(cli.config)
    ds = pickle.load(open(cli.block_data, "rb"))           # GEPOperationalProblemSet after set_ramping(B)
    differ = system_differences(data, ds)
    if differ:
        raise SystemExit(f"{cli.system_data or cli.config} and {cli.block_data} describe different systems "
                         f"({', '.join(differ)} differ); pass a grid file of the block set's system.")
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

    torch.manual_seed(cli.seed)
    net = build_time_expanded({k: getattr(cli, k) for k in GNN_KEYS}, data, ds, X_train)
    if init_args:
        net.hourly.load_state_dict(torch.load(Path(cli.init_from) / cli.init_weights, map_location="cpu", weights_only=True))
    net.to(cli.device)                                     # before the optimizer, after the CPU initialisation
    opt = torch.optim.Adam(net.parameters(), lr=cli.lr)
    grid = copy.copy(data)                                 # the pipeline works where its grid tensors are
    for name in ("node_to_gen_mask", "lineflow_mask", "cost_vec"):
        setattr(grid, name, getattr(data, name).to(cli.device))
    pipe = BlockPipeline(grid, ramp_frac(ds), B, solver=cli.solver, copies=cli.copies)
    dp = RampDP.from_data(data, ramp_frac(ds))
    slow_names = ["_".join(ds.G[g]) for g in net.slow.tolist()]
    mu = torch.full((len(KINDS),), cli.mu_init if cli.lagrangian else 0.0, device=cli.device)

    # validation: the paper's pipeline, and the earlier DP pipeline on the same flows, on the valid split
    ladder = BlockLadder(BlockSystem.from_operational(ds, ds.ramp_limits(), B, solver=cli.solver), data)
    D_v = X_valid[:, :B * ds.num_n].numpy().reshape(-1, B, ds.num_n)
    apmax_v, u_v, Q_v, bind_v = bi["apmax"][valid], bi["u"][valid], Q[valid], bi["binding"][valid]
    scale_v = np.maximum(np.abs(Q_v), 1e-9)
    X_train, X_valid = X_train.to(cli.device), X_valid.to(cli.device)

    def validate():
        net.eval()
        with torch.no_grad():
            f0 = net(X_valid)[0]
            res = pipe(f0, *net.split(X_valid))
            dp_cost = dp_loss(dp, net, X_valid).numpy()
        U = res["U"].cpu().numpy()
        old = ladder.run_dp(D_v, apmax_v, u_v, f0.cpu().reshape(-1, f0.shape[-1]), dp)
        total = lambda x, m: float(((x - Q_v)[m]).sum() / np.abs(Q_v[m]).sum())
        every = np.ones_like(bind_v)
        gap = (U - Q_v) / scale_v
        v = violations(res).mean(dim=0).tolist()
        k = res["k"]
        return {"val/gap_total": total(U, every), "val/gap_total_binding": total(U, bind_v),
                "val/gap_total_nonbinding": total(U, ~bind_v), "val/gap_mean": float(gap.mean()),
                "val/gap_median": float(np.median(gap)),
                "val/hours_scaled": float((res["beta"] < 1).double().mean()),
                "val/blocks_k_scaled": float((k < 1).double().mean()),
                "val/k_min": float(k.min()),
                "val/node_lp_share": float(res["lp"].double().mean()),
                **{f"val/v_{n}": x for n, x in zip(KINDS, v, strict=True)},
                "val/dp_pipeline_gap_total": total(old.U, every), "val/dp_pipeline_gap_total_binding": total(old.U, bind_v),
                "val/dp_loss_gap_total": total(dp_cost, every)}

    run_dir = make_run_dir(Path(cli.runs_dir or RUNS_DIR), f"{VARIANT}-{version}", cli.tag)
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
                  f"dp pipeline {row['val/dp_pipeline_gap_total']:.5f} | hours scaled {row['val/hours_scaled']:.4f}, "
                  f"blocks k<1 {row['val/blocks_k_scaled']:.4f}, node LP {row['val/node_lp_share']:.4f} | "
                  "v MW " + " ".join(f"{n} {row[f'val/v_{n}']:.2f}" for n in KINDS), flush=True)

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
            if cli.loss == "dp":
                loss = dp_loss(dp, net, xb).mean()
                parts = {"loss/train_total": loss}
            else:
                res = pipe(net(xb)[0], *net.split(xb))
                v = violations(res)
                lagr = (v @ mu + 0.5 * cli.kappa * (v ** 2).sum(dim=1)) if cli.lagrangian else torch.zeros_like(res["cost"])
                loss = (res["cost"] + lagr).mean()
                parts = {"loss/train_total": loss, "loss/train_cost": res["U"].mean(), "loss/train_lagrangian": lagr.mean(),
                         **{f"train/v_{n}": x for n, x in zip(KINDS, v.mean(dim=0), strict=True)},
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


if __name__ == "__main__":
    main()
