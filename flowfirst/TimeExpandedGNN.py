"""The Time-Expanded GNN on ramping blocks: what the block trainer (flowfirst/train_block.py) and the
block evaluation (flowfirst/eval_block_ladder.py) share.

The network is networks.TimeExpandedGNN, a GNN on the block's time-expanded graph (one copy of the grid per hour,
ramp edges between consecutive hours of each ramp-limited technology); it predicts the line flows of every hour.

  * `VARIANT` / `VARIANTS`: the name train_block.py writes into a run's args.json, and every name a run of this
    network may carry (runs saved before the rename say "flowfirst-spacetime").

  * `ramp_frac`: ramp limit as a share of unit size per technology (below 1: ramp-limited).
  * `dp_loss`: the cost of the best ramp-feasible dispatch given the network's flows (flowfirst/rampdp.py),
    with the node prices as its gradient in the flows. The baseline loss until the screen + node LP
    replaces it.
  * `build_time_expanded` / `load_time_expanded`: build the network from a run's args.json, and rebuild a
    trained run against a block set or a GEP instance (gep_benders.py), checking it was trained on
    the same system.
  * `time_expanded_dispatch`: hourly flows [K*B, L] of a trained network on block rows, polished as the
    deployed pipeline does.

Block rows are the block set's X (gen_GEP/solve_for_train.py --ramp-block-hours B):
[demand per hour, A*UnitCap*u per hour, rho = R*u per technology].
"""
import json
from pathlib import Path

import torch

from networks import TimeExpandedGNN

VARIANT = "flowfirst-time-expanded"
VARIANTS = (VARIANT, "flowfirst-spacetime")      # the second: runs saved before the rename


def ramp_frac(block_set):
    """Ramp limit as a share of unit size per technology [G]; below 1 means ramp-limited."""
    return torch.tensor([float(block_set.pRamping[g]) for g in block_set.G])


def dp_loss(dp, net, X):
    """Per-block cost [K] of the best ramp-feasible dispatch given the network's flows (dp a
    flowfirst.rampdp.RampDP; over-supply and unserved demand charged at VOLL, as in the hourly loss).
    Where no ramp limit binds it is the hourly merit-order cost; its gradient in a flow is
    lambda_from - lambda_to with the ramp-aware node prices of the program. The program runs on dp's device (the
    CPU), wherever the network is; the gradient flows back across."""
    D, cap, rho, f = (x.to(dp.cost.device) for x in (*net.split(X), net(X)[0]))
    return dp(D - f @ net.data.lineflow_mask.T.to(f), cap, rho)["cost"]


def build_time_expanded(a, data, block_set, X_train):
    """The network a run's args `a` describe. X_train (block rows) only sets the feature statistics,
    which are buffers: a checkpoint overwrites them."""
    return TimeExpandedGNN(data, ramp_frac(block_set), block_set.ramp_block_hours_, X_train,
                              hidden=a["gnn_hidden"], rounds=a["gnn_rounds"],
                              id_embed=0 if a.get("gnn_no_id_embed") else 8,
                              layernorm=a.get("gnn_layernorm", False), antisym=a.get("gnn_antisym", False))


#: buffers that describe the network itself (merit order and costs, topology, line limits, ramp-limited
#: technologies) rather than the training data: a checkpoint must carry the ones the data builds
SYSTEM_BUFFERS = ("slow", "slow_node", "tech_to_node_mask", "hourly.slot", "hourly.slot_valid", "hourly.cost_slots",
                  "hourly.from_idx", "hourly.to_idx", "hourly.A_in", "hourly.A_out", "hourly.f_lb", "hourly.f_ub",
                  "hourly.edge_feat")


def load_time_expanded(run_dir, data, block_set, weights="model.pt", device="cpu"):
    """Rebuild a trained Time-Expanded GNN run against `data` and `block_set` (anything with pRamping, G and
    ramp_block_hours_: the block set, or a GEP instance after set_ramping).

    Fails if the checkpoint was trained on another system: every buffer in SYSTEM_BUFFERS must equal the one
    `data` builds. Older runs that also predicted the ramp-limited units' output carry a `path_head`; the
    flows never read it, so it is dropped."""
    a = json.load(open(Path(run_dir) / "args.json"))
    B, N, G = block_set.ramp_block_hours_, data.num_n, data.num_g
    X0 = torch.zeros(2, B * (N + G) + G)            # feature statistics are buffers the checkpoint overwrites
    net = build_time_expanded(a, data, block_set, X0).to(device)
    built = net.state_dict()
    state = torch.load(Path(run_dir) / weights, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("path_head.")}
    differ = [k for k in SYSTEM_BUFFERS
              if built[k].shape != state[k].shape or not torch.allclose(built[k].cpu().double(), state[k].double())]
    if differ:
        raise ValueError(f"{run_dir}/{weights} was trained on another system: {', '.join(differ)} differ from "
                         f"what this data builds (costs, VOLL, line limits, topology or ramp-limited technologies)")
    net.load_state_dict(state)
    return net.eval()


def time_expanded_dispatch(net, data, X, polish_sweeps=1):
    """Hourly flows [K*B, L] of a Time-Expanded GNN on block rows X, after `polish_sweeps`
    line-polish sweeps per hour (flowfirst.dual.Polish)."""
    from flowfirst.dual import Polish
    with torch.no_grad():
        D, cap, _ = net.split(X)
        f = net(X)[0].reshape(-1, data.num_l)
        if polish_sweeps:
            f, _ = Polish(data)(net.hours(D, cap), f, polish_sweeps)
    return f
