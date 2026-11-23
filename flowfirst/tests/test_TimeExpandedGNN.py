"""Checks of the Time-Expanded GNN (networks.TimeExpandedGNN) and flowfirst/TimeExpandedGNN.py.

Run from the repo root: venv/bin/python3 -m pytest flowfirst/tests/test_TimeExpandedGNN.py
"""
import json
import os
import pickle
import sys

import pytest
import torch

sys.path.insert(0, os.getcwd())
torch.set_default_dtype(torch.float64)

from flowfirst.dataset import load_or_create  # noqa: E402
from flowfirst.fill import MeritOrderFill  # noqa: E402
from flowfirst.rampdp import RampDP  # noqa: E402
from flowfirst.TimeExpandedGNN import (VARIANT, VARIANTS, build_time_expanded, dp_loss, load_time_expanded,  # noqa: E402
                                       ramp_frac, time_expanded_dispatch)
from networks import FlowFirstGNN  # noqa: E402

BLOCKS = "data/ED_data_gen/GEP_block_data_N3_G6_L3_H876_B4_single.pkl"
CONFIG = "flowfirst/configs/config-3node-blockhours.json"
GNN = {"gnn_hidden": 32, "gnn_rounds": 3, "gnn_no_id_embed": False, "gnn_layernorm": False, "gnn_antisym": False}


@pytest.fixture(scope="module")
def setting():
    if not os.path.exists(BLOCKS):
        pytest.skip(f"{BLOCKS} not built")
    data, _ = load_or_create(CONFIG)
    ds = pickle.load(open(BLOCKS, "rb"))
    torch.manual_seed(0)
    idx = torch.randperm(ds.X.shape[0])[:64]
    return dict(data=data, ds=ds, X=ds.X[idx], idx=idx.numpy())


def perturbed(net, scale=0.05):
    """A trained-looking network: every weight moved off its initial value (zero layers included)."""
    with torch.no_grad():
        for p in net.parameters():
            p.add_(scale * torch.randn_like(p))
    return net


def test_ramp_limited_technologies(setting):
    """On 3 nodes the ramp-limited technologies are Belgian gas, German gas and French nuclear."""
    net = build_time_expanded(GNN, setting["data"], setting["ds"], setting["X"])
    assert [tuple(setting["ds"].G[g]) for g in net.slow.tolist()] == [("BEL", "Gas"), ("GER", "Gas"), ("FRA", "Nuclear")]
    assert (ramp_frac(setting["ds"])[net.slow] < 1).all()


def test_starts_as_the_hourly_gnn(setting):
    """With an hourly checkpoint loaded, the untrained cross-hour paths change nothing."""
    data, ds, X = setting["data"], setting["ds"], setting["X"]
    net = build_time_expanded(GNN, data, ds, X)
    D, cap, _ = net.split(X)
    hourly = FlowFirstGNN(None, data, net.hours(D, cap), hidden=32, rounds=3)
    with torch.no_grad():                 # a trained-looking checkpoint, not the init the Time-Expanded GNN happens to have
        for p in hourly.parameters():
            p.add_(0.05 * torch.randn_like(p))
    net.hourly.load_state_dict(hourly.state_dict())
    with torch.no_grad():
        f_st = net(X)[0]
        f_h = hourly(net.hours(D, cap))[2]
    assert torch.equal(f_st.reshape(-1, data.num_l), f_h)


def test_cross_hour_connections_learn(setting):
    """The block loss reaches the technology-to-node update and the hour embedding, which start at zero."""
    data, ds, X = setting["data"], setting["ds"], setting["X"]
    net = build_time_expanded(GNN, data, ds, X)
    dp_loss(RampDP.from_data(data, ramp_frac(ds)), net, X).mean().backward()
    assert net.tech_to_node[0][-1].weight.grad.abs().sum() > 0
    assert net.hour_emb.grad.abs().sum() > 0


def test_load_and_flows(setting, tmp_path):
    """A saved run loads back to the same flows, also with the output head of the older runs that predicted
    ramp-limited output; time_expanded_dispatch without polish is the forward pass."""
    data, ds, X = setting["data"], setting["ds"], setting["X"]
    net = perturbed(build_time_expanded(GNN, data, ds, X).eval())
    torch.save({**net.state_dict(), "path_head.0.weight": torch.zeros(3, 3)}, tmp_path / "model.pt")
    json.dump({"variant": VARIANT, **GNN, "paths": True}, open(tmp_path / "args.json", "w"))
    back = load_time_expanded(tmp_path, data, ds)
    f0 = time_expanded_dispatch(net, data, X, 0)
    assert torch.equal(time_expanded_dispatch(back, data, X, 0), f0)
    with torch.no_grad():
        assert torch.equal(f0, net(X)[0].reshape(-1, data.num_l))
    f1 = time_expanded_dispatch(net, data, X, 1)                    # the polish only lowers the fill cost
    D, cap, _ = net.split(X)
    Xh = net.hours(D, cap)
    fill = MeritOrderFill(data)
    assert (fill(Xh[:, :data.num_n], Xh[:, data.num_n:], f1)[2] <= fill(Xh[:, :data.num_n], Xh[:, data.num_n:], f0)[2] + 1e-9).all()


@pytest.mark.parametrize("variant", ["flowfirst-time-expanded", "flowfirst-spacetime"])
def test_runs_under_either_name_are_recognised(tmp_path, variant):
    """Runs saved before the rename say "flowfirst-spacetime"; gep_benders.py and the block surrogate accept both
    names, and gep_benders.py's own copy of the list (it avoids importing flowfirst) matches this module's."""
    from flowfirst.benders_block import is_time_expanded_run
    import gep_benders
    assert set(gep_benders.TIME_EXPANDED_VARIANTS) == set(VARIANTS)
    json.dump({"variant": variant}, open(tmp_path / "args.json", "w"))
    assert is_time_expanded_run(tmp_path) and gep_benders.is_time_expanded_run(str(tmp_path))
    json.dump({"variant": "flowfirst-gnn"}, open(tmp_path / "args.json", "w"))
    assert not is_time_expanded_run(tmp_path) and not gep_benders.is_time_expanded_run(str(tmp_path))
