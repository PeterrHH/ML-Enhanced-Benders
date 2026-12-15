"""Train the dual readouts (paper Section 13.4) on a frozen Time-Expanded GNN run.

The primal run (backbone and flow head, a flowfirst/train_block.py run) is loaded and frozen: none of its weights
move, so its flows, its dispatch and its primal gap stay exactly as they were. Only two new readouts on top of its
hidden states are trained (flowfirst/dual_proxy.py, DualReadouts):

  node readout       prices lam for every node and hour (--head split: scarcity gate + softmax over the cost
                     levels + ramp offset, eqs. 15-16; --head regression: copper-plate price + offset, eq. 14),
  ramp-edge readout  net ramp multipliers eta for every slow unit and hour-to-hour step.

Every (lam, eta) completes to a feasible dual, so q_b(lam, eta) is a valid lower bound on the block's cost. The loss
is the smoothed bound (9), -sum_b q^tau_b / sum_b s_b over a batch, s_b the block's copper-plate cost (a fixed scale:
the cost without line limits and ramps). No labels, no LP and no repair in training. tau falls each epoch,
tau = max(tau0 * tau_decay^(epoch-1), tau_min), in the data's price unit (k EUR/MWh).

Additions after the first run (all on by default; old runs load with the old behaviour):
  --gate-prior node   the gate starts "on" also at node-hours whose local margin is negative (they cannot cover
                      their demand even importing at every line limit), not only in hours the whole system is short.
  flow features       two inputs per node-hour from the frozen run's own pipeline, computed once: the share of demand
                      its dispatch sheds there and the share of the node's lines at a limit (--no-flow-features).
  line states         the summed hidden states of the lines into and out of the node (--no-line-states).
  gate warm-up        for the first --gate-warmup-epochs epochs, add a class-balanced binary cross-entropy of the gate
                      logit against "the frozen dispatch sheds here" (no labels: the frozen run's own output).
  --lr-schedule cosine (lr falls to lr/100 by the last epoch), --grad-clip (gradient norm), --loss-norm block (mean
                      of -q_b/s_b per block, so normal blocks count as much as shedding ones).
  --refine-every      also log val/dual_gap_total_refined, the bound after the gate refinement and the eta repair
                      used at inference.

Validation (labels read only here) evaluates the exact bound (6) on the valid split: val/dual_gap_total =
sum(Q* - q) / sum(Q*), also on ramp-binding and other blocks. model_best.pt (readout weights only) is the epoch with
the lowest val/dual_gap_total. Once, before training, the frozen run's own pipeline on the valid split gives the
yardsticks: its primal gap and the bound gaps of the duals rebuilt from its flows (equilibrium = method A,
dispatch = method B, both), logged as ref/*; with them val/cert_gap_total = sum(U - q) / sum(Q*).

Run from the repo root:
  python -m flowfirst.train_dual --primal-run flowfirst/runs/<time-expanded run> --tag e100
Writes flowfirst/runs/flowfirst-time-expanded-dual-<head>[-tag]/: args.json, model_best.pt, model.pt, metrics.csv,
summary.json, train.log, TensorBoard events. flowfirst.dual_proxy.load_dual(run_dir) loads a run back.
--repeat N trains N times (seeds --seed, --seed+1, ...) into repeat-<i>/ subfolders, as in train_block.py.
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
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from devices import resolve_device_name
from flowfirst.block import BlockSystem
from flowfirst.dataset import resolve_config
from flowfirst.dispatch import BlockPipeline, pipeline_bound
from flowfirst.dual import DualRecovery
from flowfirst.dual_proxy import (FLOW_FEATURES, DualBound, DualReadouts, build_readouts, eta_repair,
                                  features_from, flow_features, gate_refine)
from flowfirst.TimeExpandedGNN import load_time_expanded, ramp_frac
from flowfirst.train import RUNS_DIR, Tee, init_wandb, make_run_dir
from flowfirst.train_block import write_repeat_summary

torch.set_default_dtype(torch.float64)
VARIANT = "flowfirst-time-expanded-dual"
REF_PRICES = ("equilibrium", "dispatch", "both")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primal-run", required=True, help="frozen flowfirst/train_block.py run")
    ap.add_argument("--primal-weights", default="model_best.pt")
    ap.add_argument("--config", default=None, help="default: the primal run's (only wandb settings are read)")
    ap.add_argument("--block-data", default=None, help="default: the primal run's block set")
    ap.add_argument("--head", default="split", choices=DualReadouts.HEADS)
    ap.add_argument("--kappa0", type=float, default=5.0, help="split head: prior on the copper-plate level's logit")
    ap.add_argument("--gate-prior", default="node", choices=DualReadouts.GATE_MODES,
                    help="split head: where the gate starts on. hour: hours whose copper-plate price is VOLL (the "
                         "first run); node: also node-hours whose local margin is negative")
    ap.add_argument("--no-flow-features", action="store_true",
                    help="do not feed the frozen run's shed share and line-at-limit share to the node readout")
    ap.add_argument("--no-line-states", action="store_true",
                    help="do not feed the summed states of the node's lines to the node readout")
    ap.add_argument("--gate-warmup-epochs", type=int, default=5,
                    help="split head: epochs with the gate cross-entropy against the frozen dispatch's shedding")
    ap.add_argument("--gate-warmup-weight", type=float, default=1.0)
    ap.add_argument("--lr-schedule", default="cosine", choices=("cosine", "none"),
                    help="cosine: lr falls to lr/100 by the last epoch")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm; 0 = off")
    ap.add_argument("--loss-norm", default="sum", choices=("sum", "block"),
                    help="sum: -sum q / sum s over the batch; block: mean of -q_b / s_b")
    ap.add_argument("--refine-every", type=int, default=5,
                    help="every this many epochs, also log the bound after gate refine + eta repair; 0 = never")
    ap.add_argument("--tau0", type=float, default=0.02, help="smoothing at epoch 1, in the price unit (k EUR/MWh)")
    ap.add_argument("--tau-min", type=float, default=5e-4)
    ap.add_argument("--tau-decay", type=float, default=0.97, help="tau factor per epoch")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512, help="blocks per step")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                    help="auto: cuda when present, else cpu. cuda fails if there is no GPU.")
    ap.add_argument("--solver", default="gurobi", help="LP solver of the node LPs in the reference pipeline")
    ap.add_argument("--copies", type=int, default=64, help="node-blocks per node-LP solve (reference pipeline)")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the frozen run's pipeline on the valid split (the ref/* yardsticks and val/cert_gap_total)")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1,
                    help="train this many times with seeds --seed, --seed+1, ...; above 1 each run is a subfolder "
                         "repeat-<i> of one run folder, whose summary.json has the mean and spread over the seeds")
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
    if cli.repeat < 1:
        raise SystemExit("--repeat must be at least 1")

    primal = json.load(open(Path(cli.primal_run) / "args.json"))
    if not str(primal.get("variant", "")).startswith(("flowfirst-time-expanded", "flowfirst-spacetime")):
        raise SystemExit(f"--primal-run needs a Time-Expanded GNN block run, got {primal.get('variant')}")
    cli.config = cli.config or primal.get("config")
    cli.block_data = cli.block_data or primal["block_data"]
    cli.hidden = int(primal["gnn_hidden"])
    cli.flow_features = not cli.no_flow_features
    cli.line_states = not cli.no_line_states
    if cli.head != "split":
        cli.gate_warmup_epochs = 0
    args = json.load(open(resolve_config(cli.config))) if cli.config else {}
    ds = pickle.load(open(cli.block_data, "rb"))
    if int(primal["block_hours"]) != ds.ramp_block_hours_:
        raise SystemExit(f"the primal run has blocks of {primal['block_hours']} h, the block set "
                         f"{ds.ramp_block_hours_} h")

    root = Path(cli.runs_dir or RUNS_DIR)
    name = f"{VARIANT}-{cli.head}"
    if cli.repeat == 1:
        runs = [(cli.seed, make_run_dir(root, name, cli.tag))]
    else:
        parent = make_run_dir(root, name, cli.tag)
        runs = [(cli.seed + i, parent / f"repeat-{i}") for i in range(cli.repeat)]
        for _, d in runs:
            d.mkdir()
        cli.wandb_group = cli.wandb_group or parent.name

    base_stdout, summaries = sys.stdout, []
    for seed, run_dir in runs:
        run_cli = copy.copy(cli)
        run_cli.seed = seed
        try:
            summaries.append(train_one(run_cli, args, ds, run_dir))
        finally:
            if sys.stdout is not base_stdout:
                sys.stdout.file.close()
                sys.stdout = base_stdout
    if len(runs) > 1:
        write_repeat_summary(parent, summaries)


def make_pipe(cli, ds):
    """The frozen run's pipeline (repair + dispatch) on cli.device, and the grid copy it uses."""
    grid = copy.copy(ds)
    for name in ("node_to_gen_mask", "lineflow_mask", "cost_vec"):
        setattr(grid, name, getattr(ds, name).to(cli.device))
    return BlockPipeline(grid, ramp_frac(ds), ds.ramp_block_hours_, solver=cli.solver, copies=cli.copies), grid


def reference(cli, ds, net, system, X, sel, chunk=1024):
    """The frozen run's pipeline on blocks `sel` (numpy bool): U [K], the bound L [K] of each rebuilt dual, and the
    flow features [K, B, N, 2] (dual_proxy.features_from). Runs in chunks of `chunk` blocks so large grids fit."""
    bi = ds.block_info
    pipe, grid = make_pipe(cli, ds)
    recovery = DualRecovery(grid, tol=1e-2)
    idx = np.flatnonzero(sel)
    U, L, feats = [], {p: [] for p in REF_PRICES}, []
    for i in range(0, len(idx), chunk):
        x, rows = X[i:i + chunk], idx[i:i + chunk]
        with torch.no_grad():
            D_t, cap_t, rho_t = net.split(x)
            res = pipe(net(x)[0], D_t, cap_t, rho_t)
        D, apmax, u = bi["D"][rows], bi["apmax"][rows], bi["u"][rows]
        for p in REF_PRICES:
            L[p].append(pipeline_bound(system, recovery, res, D, apmax, u, prices=p)[0])
        U.append(res["U"].cpu().numpy())
        feats.append(features_from(net, res, D_t))
        del res
    return np.concatenate(U), {p: np.concatenate(v) for p, v in L.items()}, torch.cat(feats)


def train_one(cli, args, ds, run_dir):
    """One training run with seed cli.seed, written to run_dir. Returns its summary (summary.json)."""
    torch.manual_seed(cli.seed)
    bi, B = ds.block_info, ds.ramp_block_hours_
    net = load_time_expanded(cli.primal_run, ds, ds, weights=cli.primal_weights, device=cli.device)
    net.requires_grad_(False)
    system = BlockSystem.from_operational(ds, ds.ramp_limits(), B, solver=cli.solver)
    bound = DualBound(system, net.slow.cpu())
    head = build_readouts(vars(cli), bound, net)                         # initialised on the CPU: same on any device
    bound, head = bound.to(cli.device), head.to(cli.device)
    opt = torch.optim.Adam(head.parameters(), lr=cli.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cli.epochs, 1), eta_min=cli.lr / 100)
             if cli.lr_schedule == "cosine" else None)

    split = bi["split"]
    train_idx = torch.as_tensor(np.flatnonzero(split == "train"))
    valid = split == "valid"
    X_train = ds.X[train_idx].to(cli.device)
    X_valid = ds.X[torch.as_tensor(valid)].to(cli.device)
    n_train, n_valid = len(train_idx), int(valid.sum())
    Q_v, bind_v = ds.opt_targets["obj"].numpy()[valid], bi["binding"][valid]
    chunk = max(cli.batch_size, 1024)

    def chunks(X):
        for i in range(0, X.shape[0], chunk):
            yield X[i:i + chunk]

    with torch.no_grad():
        s_train = torch.cat([bound.copper_plate_cost(*net.split(x)) for x in chunks(X_train)])
        cp_valid = torch.cat([bound.copper_plate_cost(*net.split(x)) for x in chunks(X_valid)]).cpu().numpy()
    total = lambda x, m: float(((Q_v - x)[m]).sum() / np.abs(Q_v[m]).sum())
    every = np.ones_like(bind_v)

    sys.stdout = Tee(run_dir / "train.log")
    print("command:", " ".join(sys.argv))
    dev = torch.device(cli.device)
    print("training on: " + ("CPU" if dev.type == "cpu" else f"GPU ({dev}, {torch.cuda.get_device_name(dev)})"))
    ref = {"ref/bound_gap_copper_plate": total(cp_valid, every)}
    U_v, F_train, F_valid = None, None, None
    need_valid_ref = not cli.no_reference or cli.flow_features
    if cli.flow_features or cli.gate_warmup_epochs > 0:
        t0 = time.time()
        F_train = flow_features(net, make_pipe(cli, ds)[0], X_train)
        print(f"flow features of the frozen run on the train split ({', '.join(FLOW_FEATURES)}): "
              f"{time.time() - t0:.1f}s; node-hours it sheds at: {float((F_train[..., 0] > 1e-6).double().mean()):.4f}")
    if need_valid_ref:
        t0 = time.time()
        U_v, L_ref, F_valid = reference(cli, ds, net, system, X_valid, valid)
        ref["ref/primal_gap_total"] = float((U_v - Q_v).sum() / np.abs(Q_v).sum())
        for p, L in L_ref.items():
            ref[f"ref/bound_gap_{p}"] = total(L, every)
            ref[f"ref/bound_gap_{p}_binding"] = total(L, bind_v)
        print(f"reference pipeline on the valid split: {time.time() - t0:.1f}s")
    print("yardsticks on the valid split (frozen run): " + ", ".join(f"{k[4:]} {v:.5f}" for k, v in ref.items()))

    extra_of = lambda F, sel: F[sel] if (cli.flow_features and F is not None) else None

    def validate(refine=False):
        head.eval()
        qs, gate, eta_abs, q_ref = [], [], [], []
        with torch.no_grad():
            for i, x in enumerate(chunks(X_valid)):
                D, cap, rho = net.split(x)
                out = head(net.states(x), D, cap, extra_of(F_valid, slice(i * chunk, i * chunk + x.shape[0])))
                qs.append(bound(out["lam"], out["eta"], D, cap, rho))
                gate.append(out.get("gate", (out["lam"] >= bound.voll).to(D.dtype)).mean().reshape(1))
                eta_abs.append(out["eta"].abs().mean().reshape(1))
                if refine:                                                 # the refinements used at inference
                    lam = out["lam"]
                    if "gate" in out:
                        lam, _, _ = gate_refine(bound, out["lam_norm"], out["gate"], out["eta"], D, cap, rho)
                    eta = eta_repair(bound, lam.cpu().numpy(), D.cpu().numpy(), cap.cpu().numpy(),
                                     rho.cpu().numpy())
                    q_ref.append(bound(lam, torch.as_tensor(eta, dtype=D.dtype, device=D.device), D, cap, rho))
        q = torch.cat(qs).cpu().numpy()
        gap = (Q_v - q) / np.maximum(np.abs(Q_v), 1e-9)
        row = {"val/dual_gap_total": total(q, every), "val/dual_gap_total_binding": total(q, bind_v),
               "val/dual_gap_total_nonbinding": total(q, ~bind_v), "val/dual_gap_mean": float(gap.mean()),
               "val/dual_gap_median": float(np.median(gap)), "val/blocks_within_1e-4": float((gap <= 1e-4).mean()),
               "val/gate_share": float(torch.cat(gate).mean()), "val/eta_abs_mean": float(torch.cat(eta_abs).mean())}
        if U_v is not None:
            row["val/cert_gap_total"] = float((U_v - q).sum() / np.abs(Q_v).sum())
            row["val/beats_equilibrium_share"] = float((q > L_ref["equilibrium"] + 1e-9).mean())
        if refine:
            qr = torch.cat(q_ref).cpu().numpy()
            row["val/dual_gap_total_refined"] = total(qr, every)
            row["val/dual_gap_total_refined_binding"] = total(qr, bind_v)
        return row

    writer = SummaryWriter(log_dir=str(run_dir))
    wandb_run = init_wandb(cli, args, run_dir, None)
    n_params = sum(p.numel() for p in head.parameters())
    with open(run_dir / "args.json", "w") as fh:
        json.dump({**vars(cli), "block_hours": B, "n_train": n_train, "n_valid": n_valid, "n_params": n_params,
                   "levels": bound.levels.tolist(), "voll": bound.voll, **ref}, fh, indent=2)
    print(f"run dir: {run_dir}   readout params: {n_params}   train/valid blocks: {n_train}/{n_valid}   "
          f"head: {cli.head}   primal run (frozen): {cli.primal_run}/{cli.primal_weights}")
    print(f"cost levels {[round(c, 6) for c in bound.levels.tolist()]}, VOLL {bound.voll}")

    csv_rows, best = [], {"epoch": -1, "val/dual_gap_total": float("inf")}

    def log(epoch, stats, do_eval):
        refine = do_eval and cli.refine_every > 0 and (epoch % cli.refine_every == 0 or epoch == cli.epochs)
        row = {"epoch": epoch, **stats, **(validate(refine) if do_eval else {})}
        if epoch == 0:
            row.update(ref)
        for k, v in row.items():
            if k != "epoch":
                writer.add_scalar(k, v, epoch)
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        csv_rows.append(row)
        if do_eval and row["val/dual_gap_total"] < best["val/dual_gap_total"]:
            best.update(epoch=epoch, **{"val/dual_gap_total": row["val/dual_gap_total"]})
            torch.save(head.state_dict(), run_dir / "model_best.pt")
        if do_eval and (epoch % cli.log_every == 0 or epoch == cli.epochs):
            train = f"{row['loss/train']:9.5f} tau {row['train/tau']:.2e}" if "loss/train" in row else " " * 22
            cert = f" | cert gap {row['val/cert_gap_total']:.5f}" if "val/cert_gap_total" in row else ""
            if "val/dual_gap_total_refined" in row:
                cert += f" | refined {row['val/dual_gap_total_refined']:.5f}"
            print(f"epoch {epoch:4d} | train {train} | val dual gap total {row['val/dual_gap_total']:.5f} "
                  f"(binding {row['val/dual_gap_total_binding']:.4f}, other {row['val/dual_gap_total_nonbinding']:.4f}) "
                  f"median {row['val/dual_gap_median']:.4f}{cert} | gate {row['val/gate_share']:.4f} "
                  f"|eta| {row['val/eta_abs_mean']:.2e}", flush=True)

    log(0, {}, True)
    shuffle_gen = torch.Generator().manual_seed(cli.seed)
    t0 = time.time()
    for epoch in range(1, cli.epochs + 1):
        head.train()
        tau = max(cli.tau0 * cli.tau_decay ** (epoch - 1), cli.tau_min)
        loss_sum, bce_sum, count = 0.0, 0.0, 0
        perm = torch.randperm(n_train, generator=shuffle_gen).to(cli.device)
        for i in range(0, n_train, cli.batch_size):
            sel = perm[i:i + cli.batch_size]
            xb = X_train[sel]
            D, cap, rho = net.split(xb)
            with torch.no_grad():
                st = net.states(xb)
            out = head(st, D, cap, extra_of(F_train, sel))
            q = bound(out["lam"], out["eta"], D, cap, rho, tau=tau)
            if cli.loss_norm == "block":
                loss = -(q / s_train[sel].clamp_min(1e-9)).mean()
            else:
                loss = -q.sum() / s_train[sel].sum()
            if epoch <= cli.gate_warmup_epochs:                        # gate vs the frozen dispatch's shedding
                target = (F_train[sel][..., 0] > 1e-6).to(D.dtype)
                pos = target.mean().clamp(1e-3, 1 - 1e-3)
                weight = torch.where(target > 0, 0.5 / pos, 0.5 / (1 - pos))
                bce = F.binary_cross_entropy_with_logits(out["gate_logit"], target, weight=weight)
                loss = loss + cli.gate_warmup_weight * bce
                bce_sum += float(bce.detach()) * xb.shape[0]
            opt.zero_grad()
            loss.backward()
            if cli.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), cli.grad_clip)
            opt.step()
            loss_sum += float(loss.detach()) * xb.shape[0]
            count += xb.shape[0]
        stats = {"loss/train": loss_sum / count, "train/tau": tau, "train/lr": opt.param_groups[0]["lr"]}
        if epoch <= cli.gate_warmup_epochs:
            stats["loss/gate_bce"] = bce_sum / count
        if sched is not None:
            sched.step()
        log(epoch, stats, epoch % cli.eval_every == 0 or epoch == cli.epochs)

    print(f"training time: {time.time() - t0:.1f}s")
    torch.save(head.state_dict(), run_dir / "model.pt")
    final = next(r for r in reversed(csv_rows) if "val/dual_gap_total" in r)
    summary = {"head": cli.head, "final_epoch": final["epoch"], "final_gap_total": final["val/dual_gap_total"],
               "best_epoch": best["epoch"], "best_gap_total": best["val/dual_gap_total"], **ref}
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
    print(f"final val dual gap total {final['val/dual_gap_total']:.5f} at epoch {final['epoch']}; best "
          f"{best['val/dual_gap_total']:.5f} at epoch {best['epoch']} (model_best.pt); saved in {run_dir}")
    return {"seed": cli.seed, "run_dir": str(run_dir), **summary}


if __name__ == "__main__":
    main()
