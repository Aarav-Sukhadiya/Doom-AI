"""--timeout-penalty: running out of time costs points and is a real end of the game for the learner (off by default)."""

import json

import numpy as np
import pytest

from doomai import ppo
from doomai.dashboard import reward_rules
from doomai.envs.shaped import ShapedDoomEnv
from doomai.maps.grid import write_grid_wad

NOOP = np.zeros(9, np.int8)
FORWARD = np.eye(9, dtype=np.int8)[0]


def last_step(tmp_path, grid, action, ticks, reward):
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), episode_ticks=ticks, reward=reward)
    env.reset(seed=0)
    paid = 0.0
    for _ in range(1000):
        _, _, term, trunc, info = env.step(action)
        paid += info["reward_terms"].get("timeout", 0.0)
        if term or trunc:
            break
    env.close()
    return paid, trunc and not term, info


def test_only_running_out_of_time_costs(tmp_path):
    room = "########\n#P....E#\n########"
    paid, timed_out, info = last_step(tmp_path, room, NOOP, 80, {"timeout": -6.0})
    assert timed_out and paid == -6.0 and info["episode_terms"]["timeout"] == -6.0
    paid, timed_out, info = last_step(tmp_path, room, FORWARD, 2000, {"timeout": -6.0})
    assert info["exit_reached"] and not timed_out and paid == 0.0
    assert last_step(tmp_path, room, NOOP, 80, None)[:2] == (0.0, True)  # free unless asked for


@pytest.mark.parametrize("penalty", [0.0, 6.0])
def test_the_learner_expects_nothing_after_a_time_out_that_costs(tmp_path, monkeypatch, penalty):
    """The learner's rewards are the games' own on one scale, plus what it expected to follow where the time limit cut a game:
    with the penalty nothing is added there."""
    raw, cut, learner = [], [], []
    recv, gae = ppo.Workers.recv_step, ppo.gae

    def spy_recv(self, ws):
        out = recv(self, ws)
        raw.append([r[1] for r in out[0]])
        cut.append([r[4] is not None for r in out[0]])
        return out

    def spy_gae(rewards, *rest):
        learner.append(rewards.cpu().numpy().copy())
        return gae(rewards, *rest)

    monkeypatch.setattr(ppo.Workers, "recv_step", spy_recv)
    monkeypatch.setattr(ppo, "gae", spy_gae)
    monkeypatch.setattr(ppo, "DIAG_EVERY", 1)
    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "4", "--rollout", "544", "--tiers", "1", "--eval-every", "0", "--epochs", "1", "--max-updates", "1"]
    ppo.main(["--run", str(tmp_path / "run"), *flags, *(["--timeout-penalty", str(penalty)] if penalty else [])])
    given, cut, got = np.array(raw), np.array(cut), learner[0]
    assert given.shape == got.shape and cut.any()
    scale = np.median(got[~cut] / given[~cut])
    extra = got - given * scale
    assert np.abs(extra[~cut]).max() < 1e-4
    if penalty:
        assert np.abs(extra[cut]).max() < 1e-4 and given[cut].max() < -4
    else:
        assert np.abs(extra[cut]).min() > 1e-4 and given[cut].min() > -4
    row = json.loads((tmp_path / "run" / "diag.jsonl").read_text().splitlines()[-1])
    assert row["tick_cap_cuts"] == cut.sum()


def test_the_dashboard_shows_what_it_costs():
    assert reward_rules({"timeout_penalty": 6.0})["timeout"] == -6.0 and reward_rules({})["timeout"] == 0.0
