"""The packaged agent: its weights load, it stays finite over a long game, and an error gives a no-op."""

import importlib.util
import json

import numpy as np
import torch

from doom_env import make_env
from doom_env import spaces as S
from doomai.maps.generate import generate
from doomai.maps.grid import write_grid_wad
from doomai.ppo import REPO

from doomnet import DoomNet

SUBMISSION = REPO / "submission"


def _agent():
    spec = importlib.util.spec_from_file_location("submission_agent_packaged", SUBMISSION / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DoomAgent(S.observation_space(), S.action_space(), "cpu")


def test_long_episode_stays_finite_and_errors_fall_back(tmp_path):
    agent = _agent()
    level = max((generate(4, s, 1.0) for s in range(40, 46)), key=lambda lv: len(lv.grid))
    env = make_env(str(write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle, looks=level.looks)), "MAP01", episode_ticks=level.episode_ticks)
    obs, _ = env.reset(seed=0)
    agent.reset()
    steps = 0
    while True:
        action = agent.act(obs)
        assert action.shape == (9,) and set(np.unique(action)) <= {0, 1}
        assert torch.isfinite(agent.h).all()
        assert np.isfinite(agent.tracker.features()).all()
        steps += 1
        obs, _, te, tr, _ = env.step(action)
        if te or tr:
            break
    env.close()
    assert steps > 100

    def broken(*args, **kwargs):
        raise RuntimeError("simulated failure")

    agent.net.forward = broken
    assert np.array_equal(agent.act(obs), np.zeros(9, np.int8))


def test_packaged_weights_load_strictly():
    config = json.loads((SUBMISSION / "weights" / "config.json").read_text())
    state = torch.load(SUBMISSION / "weights" / "model.pt", map_location="cpu", weights_only=True)
    DoomNet.from_config(config).load_state_dict(state, strict=True)
