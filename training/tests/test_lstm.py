"""The LSTM option (config key rnn): the trainer's sequence pass matches step-by-step play, done resets clear both
halves of the state, the GRU path and its saved weights are unchanged, and a GRU checkpoint cannot load into it."""

import json

import numpy as np
import pytest
import torch

from doom_env import spaces as S
from doomai.ppo import REPO

from doomnet import DoomNet, observe, stack
from landmarks import LandmarkTracker

ALL_ON = {"slots": True, "crumbs": True, "map": True, "weapon": True, "space": True, "entity_range": 4.0,
          "coarse_map": True, "memo": True, "clock": True, "ent_vel": True, "teleport": True}


def _inputs(n: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tracker = LandmarkTracker.from_config(ALL_ON)
    space = S.observation_space()
    space.seed(seed)
    obs = [observe(space.sample(), tracker, None if i == 0 else np.ones(9, np.int8)) for i in range(n)]
    x = {k: torch.from_numpy(v) for k, v in stack(obs).items()}
    x["memo"][..., 0] = 1.0
    return x


def test_lstm_state_holds_h_and_c():
    net = DoomNet.from_config(dict(ALL_ON, rnn="lstm")).eval()
    assert net.state_size == 2 * net.hidden and net.initial_state(3).shape == (3, 2 * net.hidden)
    f = net.lstm.bias_ih[net.hidden : 2 * net.hidden] + net.lstm.bias_hh[net.hidden : 2 * net.hidden]
    assert torch.equal(f, torch.ones_like(f))  # forget gate starts open
    x = _inputs(4, 0)
    with torch.no_grad():
        logits, value, h = net(x, torch.zeros(4, 9), net.initial_state(4), torch.ones(4))
    assert logits.shape[0] == 4 and value.shape == (4,) and h.shape == (4, 2 * net.hidden)
    assert not torch.equal(h[:, : net.hidden], h[:, net.hidden :])  # c is carried, not a copy of h


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_sequence_pass_matches_step_by_step_with_resets(rnn):
    """forward_sequence (the PPO update) must give the same logits and values as playing step by step
    (the rollout), with the state zeroed after an episode ends."""
    torch.manual_seed(1)
    net = DoomNet.from_config(dict(ALL_ON, rnn=rnn)).eval()
    L, N = 6, 3
    x = _inputs(L * N, 2)
    xs = {k: v.reshape(L, N, *v.shape[1:]) for k, v in x.items()}
    prev = torch.rand(L, N, 9).round()
    allowed = torch.ones(L, N)
    dones = torch.zeros(L, N)
    dones[2, 0] = dones[4, 2] = 1.0
    h0 = torch.randn(N, net.state_size)
    with torch.no_grad():
        seq_logits, seq_value = net.forward_sequence(xs, prev, h0, allowed, dones)
        h, step_logits, step_value = h0, [], []
        for t in range(L):
            lg, v, h = net({k: v[t] for k, v in xs.items()}, prev[t], h, allowed[t])
            step_logits.append(lg)
            step_value.append(v)
            h = h * (1.0 - dones[t]).unsqueeze(-1)
    assert torch.allclose(seq_logits, torch.cat(step_logits), atol=1e-5)
    assert torch.allclose(seq_value, torch.cat(step_value), atol=1e-5)


def test_gru_is_the_default_and_the_submitted_weights_still_load():
    config = json.loads((REPO / "submission" / "weights" / "config.json").read_text())
    net = DoomNet.from_config(config)
    assert net.rnn == "gru" and net.state_size == net.hidden and not hasattr(net, "lstm")
    state = torch.load(REPO / "submission" / "weights" / "model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)


def test_gru_checkpoint_does_not_load_into_an_lstm_net():
    gru, lstm = DoomNet.from_config(ALL_ON), DoomNet.from_config(dict(ALL_ON, rnn="lstm"))
    with pytest.raises(RuntimeError):
        lstm.load_state_dict(gru.state_dict(), strict=True)
    missing, unexpected = lstm.load_state_dict(gru.state_dict(), strict=False)
    assert any(k.startswith("lstm.") for k in missing) and any(k.startswith("gru.") for k in unexpected)


def test_unknown_rnn_is_refused():
    with pytest.raises(ValueError):
        DoomNet(rnn="transformer")
