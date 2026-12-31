"""True position (config true_pose): exact through walking, turning and teleports, and off unless asked for."""

from pathlib import Path

import numpy as np
import pytest
import vizdoom

from doom_env import make_env
from doomai.envs.shaped import ShapedDoomEnv

from doomobs import observe
from landmarks import LandmarkTracker

FREEDOOM2 = str(Path(vizdoom.__file__).parent / "freedoom2.wad")


def true_offset(env, start):
    """The player's true pose in the start frame."""
    st = env.privileged_state()
    a = np.radians(start["angle"])
    dx, dy = st["x"] - start["x"], st["y"] - start["y"]
    return dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a), (st["angle"] - start["angle"]) % 360


def play(env, tracker, decisions, seed=0):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    observe(obs, tracker, None)
    start = env.privileged_state()
    for _ in range(decisions):
        action = np.zeros(9, np.int8)
        action[0], action[4], action[3] = 1, rng.random() < 0.3, rng.random() < 0.3
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
        observe(obs, tracker, action)
    return start


def test_position_and_heading_are_exact():
    env = ShapedDoomEnv(FREEDOOM2, "MAP05", episode_ticks=4200)
    tracker = LandmarkTracker.from_config({"map": True, "teleport": True, "true_pose": True})
    start = play(env, tracker, 200)
    x, y, heading = true_offset(env, start)
    assert np.hypot(x, y) > 64  # it did go somewhere
    assert np.hypot(tracker.odo.x - x, tracker.odo.y - y) < 1e-6
    assert abs((tracker.odo.heading - heading + 180) % 360 - 180) < 1e-6
    env.close()


def test_a_teleport_keeps_the_memories_and_the_position_right():
    env = ShapedDoomEnv(FREEDOOM2, "MAP05", episode_ticks=4200)
    tracker = LandmarkTracker.from_config({"map": True, "teleport": True, "true_pose": True})
    start = play(env, tracker, 60)
    cells = len(tracker.visits)
    env._game.send_game_command(f"warp {start['x']:.0f} {start['y']:.0f}")
    noop = np.zeros(9, np.int8)
    for _ in range(2):
        obs, *_ = env.step(noop)
        observe(obs, tracker, noop)
    x, y, _ = true_offset(env, start)
    assert np.hypot(x, y) < 64
    assert np.hypot(tracker.odo.x - x, tracker.odo.y - y) < 1e-6
    assert tracker.teleports == 0 and len(tracker.visits) >= cells
    env.close()


@pytest.mark.parametrize("config, shaped", [({}, True), ({"true_pose": True}, False)])
def test_dead_reckoning_without_the_option_or_without_a_pose(config, shaped):
    """Same actions, same game: with the option off, or in a plain environment, the estimate is the old one."""
    ours, plain = LandmarkTracker.from_config(config), LandmarkTracker()
    env = ShapedDoomEnv(FREEDOOM2, "MAP05", episode_ticks=4200) if shaped else make_env(FREEDOOM2, "MAP05", episode_ticks=4200)
    play(env, ours, 60)
    play(env, plain, 60)
    assert ours.odo.origin is None
    assert (ours.odo.x, ours.odo.y, ours.odo.heading) == (plain.odo.x, plain.odo.y, plain.odo.heading)
    env.close()
