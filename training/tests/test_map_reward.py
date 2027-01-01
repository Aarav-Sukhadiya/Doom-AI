"""--map-reward: new floor pays when it is first seen, by its size, in place of each square stepped on (off by default)."""

import argparse

import numpy as np
import pytest

from doomai.dashboard import reward_rules
from doomai.envs.shaped import ShapedDoomEnv, floor_seen
from doomai.maps.grid import write_grid_wad
from doomai.ppo import reward_options

ON = {"new_seen": 0.01, "new_cell": 0.0}
NOOP = np.zeros(9, np.int8)
FORWARD, BACK, LEFT = (np.eye(9, dtype=np.int8)[k] for k in (0, 1, 4))


def rooms(size):
    """A start room, a door and behind it a room `size` squares wide and high."""
    rows = [list("#" * (size + 7)) for _ in range(size + 2)]
    mid = (size + 2) // 2
    for r in range(mid - 1, mid + 2):
        rows[r][1:4] = "..."
    for r in range(1, size + 1):
        rows[r][5 : 5 + size] = "." * size
    rows[mid][1], rows[mid][4] = "P", "D"
    return "\n".join("".join(r) for r in rows)


def play(tmp_path, grid, plan, reward=ON):
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), episode_ticks=4000, reward=reward)
    env.reset(seed=0)
    start, paid, info = len(env._floor_seen), [], None
    for action in plan:
        *_, info = env.step(action)
        paid.append(info["reward_terms"].get("new_seen", 0.0))
    seen, walked, stall = len(env._floor_seen), len(env._cells_seen), env._stall
    env.close()
    return np.array(paid), start, seen, walked, stall, info


def through_the_door():
    use = np.zeros(9, np.int8)
    use[[0, 7]] = 1
    return [FORWARD] * 8 + [use] + [NOOP] * 15 + [FORWARD] * 25  # one press: another would turn the moving door round


def test_a_bigger_room_pays_more(tmp_path):
    small, large = (play(tmp_path, rooms(n), through_the_door()) for n in (3, 11))
    assert small[0].sum() > 0.05 and large[0].sum() > 4 * small[0].sum()


def test_a_known_room_pays_nothing(tmp_path):
    """Walking and turning in a room seen from the start: the squares stepped on are new, the floor is not."""
    paid, start, seen, walked, stall, info = play(tmp_path, "#######\n#.....#\n#P....#\n#.....#\n#######", [FORWARD] * 12 + [LEFT] * 10 + [BACK] * 12)
    assert walked > 3 and paid.sum() <= 0.01 * (seen - start) + 1e-9 and seen - start <= 2
    assert info["reward_terms"]["new_cell"] == 0.0


def test_the_sum_follows_the_count_and_stays_under_the_exit(tmp_path):
    paid, start, seen, *_ = play(tmp_path, rooms(9), through_the_door())
    assert seen > start + 60
    assert paid.sum() == pytest.approx(0.01 * sum(0.999**n for n in range(start, seen)))
    assert 0.02 / (1 - 0.999) < 25  # the amount to try


def test_standing_still_is_a_stall_but_walking_is_not(tmp_path):
    """The stall count follows the squares stepped on, which pay nothing here."""
    grid = "#" * 12 + "\n#P" + "." * 9 + "#\n" + "#" * 12
    assert play(tmp_path, grid, [NOOP] * 10)[4] == 10 and play(tmp_path, grid, [FORWARD] * 14)[4] < 5


def test_walls_hide_floor():
    near = floor_seen((32.0, 32.0, 0.0), np.full(64, 100 / 1024))
    assert (0, 0) in near and max(abs(c) for p in near for c in p) <= 1
    assert len(floor_seen((32.0, 32.0, 0.0), np.ones(64))) > 300


def test_off_by_default_and_the_flag_swaps_the_two(tmp_path):
    grid = "######\n#P...#\n######"
    *_, info = play(tmp_path, grid, [FORWARD] * 3, None)
    assert "new_seen" not in info["reward_terms"]
    off = argparse.Namespace(subgoal=0.05, exit_hint=0.0, shot_hit=0.0, shot_miss=0.0, turn_flip=0.0, switch_reward=0.0, timeout_penalty=0.0, map_reward=0.0, hint_switches=False)
    assert reward_options(off) == {"subgoal": 0.05, "exit_hint": 0.0}
    assert reward_options(argparse.Namespace(**{**vars(off), "map_reward": 0.01})) == {"subgoal": 0.05, "exit_hint": 0.0, **ON}
    shown = reward_rules({"map_reward": 0.01})
    assert (shown["new_seen"], shown["new_cell"]) == (0.01, 0.0) and reward_rules({})["new_cell"] == 0.02
