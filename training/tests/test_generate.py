import hashlib
import re
from collections import deque

import pytest

from doom_env import make_env
from doom_env.mapinfo import load_mapinfo
from doomai.maps.generate import TIERS, seeds_for, solve, solve_path, split_of
from doomai.maps.generate import generate_classic as generate  # the tiers used until 2027-01-01; today's are in test_ladder.py
from doomai.maps.grid import write_grid_wad
from doomai.maps.walker import walk

LOCK = {"R": 129, "B": 130, "Y": 131}


@pytest.mark.parametrize("tier", TIERS)
def test_levels_are_solvable_and_shaped_by_tier(tier):
    for seed in range(60):
        level = generate(tier, seed, difficulty=(seed % 5) / 4)
        lines = level.grid.splitlines()
        assert solve(lines) is not None
        assert sum(ch == "P" for ch in level.grid) == 1
        assert len(level.locks) in {1: (0,), 2: (0,), 3: (1,), 4: (2,), 5: (2,), 6: (2, 3), 7: (2, 3)}[tier]
        assert 2100 <= level.episode_ticks <= 10500


def test_generation_is_deterministic():
    assert generate(3, 42).grid == generate(3, 42).grid
    assert generate(3, 42).grid != generate(3, 43).grid


def test_splits_are_stable_and_disjoint():
    train, val, test = seeds_for("train", 200), seeds_for("val", 30), seeds_for("test", 30)
    assert not set(train) & set(val) and not set(val) & set(test) and not set(train) & set(test)
    assert all(split_of(s) == "val" for s in val)


@pytest.mark.parametrize("tier", TIERS)
def test_level_loads_with_matching_locks(tier, tmp_path):
    level = generate(tier, 5)
    path = write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle)
    info = load_mapinfo(path, "MAP01")
    assert sorted(v for v in info.door_sectors.values() if v) == sorted(LOCK[c] for c in level.locks)
    env = make_env(str(path), "MAP01", episode_ticks=200)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.parametrize("tier", TIERS)
def test_scripted_walker_reaches_exit_in_engine(tier, tmp_path):
    level = generate(tier, 3, difficulty=0.75)
    grid = re.sub("[zscidkl]", ".", level.grid)
    lines = grid.splitlines()
    env = make_env(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=12000)
    env.reset(seed=0)
    result = walk(env, lines, solve_path(lines))
    env.close()
    assert result["exit_reached"]


def test_tier7_is_bigger_and_solvable():
    plain = [generate(5, s, 1.0) for s in range(40)]
    rich = [generate(7, s, 1.0) for s in range(40)]
    for level in rich:
        assert solve(level.grid.splitlines()) is not None
        assert len(level.locks) in (2, 3) and 6300 <= level.episode_ticks <= 10500
    assert any(len(level.locks) == 3 for level in rich)
    assert sum(lv.grid.count("D") for lv in rich) > 2 * sum(lv.grid.count("D") for lv in plain)
    with pytest.raises(ValueError):
        generate(8, 1)


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_tier7_loads_and_walker_reaches_exit(seed, tmp_path):
    level = generate(7, seed, difficulty=1.0)
    path = write_grid_wad(level.grid, tmp_path / "c.wad", player_angle=level.player_angle)
    info = load_mapinfo(path, "MAP01")
    assert sorted(v for v in info.door_sectors.values() if v) == sorted(LOCK[c] for c in level.locks)
    grid = re.sub("[zscidkl]", ".", level.grid)
    lines = grid.splitlines()
    env = make_env(str(write_grid_wad(grid, tmp_path / "w.wad")), "MAP01", episode_ticks=20000)
    env.reset(seed=0)
    result = walk(env, lines, solve_path(lines))
    env.close()
    assert result["exit_reached"]


def test_tiers_5_and_7_build_the_levels_old_tier_4_and_complex_tier_4_built():
    """Results recorded before the 7-tier split stay comparable: same seeds, same levels (hashes from the old code)."""
    def fingerprint(tier):
        h = hashlib.sha1()
        for seed in range(20):
            h.update(generate(tier, seed, 1.0).grid.encode())
        return h.hexdigest()

    assert fingerprint(5) == "9ff9bfc75450308ab6330f8326368250a874e0d5"
    assert fingerprint(7) == "820e540de137f35ad8e90c556687f9d8e671cf0a"


def _keys_reachable_without_locks(grid: str) -> set[str]:
    lines = grid.splitlines()
    start = next((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "P")
    seen, queue = {start}, deque([start])
    while queue:
        r, c = queue.popleft()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if n not in seen and lines[n[0]][n[1]] not in "#XSRBY":
                seen.add(n)
                queue.append(n)
    return {lines[r][c] for r, c in seen if lines[r][c] in "rby"}


def test_tier4_keys_come_in_either_order_and_tier5_keys_are_nested():
    for seed in range(30):
        assert len(_keys_reachable_without_locks(generate(4, seed, 1.0).grid)) == 2  # both keys before any lock
        assert len(_keys_reachable_without_locks(generate(5, seed, 1.0).grid)) == 1  # the second key is behind the first lock


def test_tiers_step_up_from_3_to_7():
    def mean(tier, fn):
        return sum(fn(generate(tier, s, 1.0)) for s in range(60)) / 60

    route = [mean(t, lambda lv: lv.shortest_steps) for t in (3, 4, 5, 6, 7)]
    enemies = [mean(t, lambda lv: sum(lv.grid.count(c) for c in "zsidckl")) for t in (3, 4, 5, 6, 7)]
    ticks = [mean(t, lambda lv: lv.episode_ticks) for t in (3, 4, 5, 6, 7)]
    assert route == sorted(route) and len(set(route)) == 5
    assert enemies == sorted(enemies) and len(set(enemies)) == 5
    assert ticks == sorted(ticks)
    assert all(sum(generate(4, s, 1.0).grid.count(c) for c in "ckl") <= 1 for s in range(60))  # at most one hard enemy
    assert mean(6, lambda lv: len(lv.locks) == 3) < mean(7, lambda lv: len(lv.locks) == 3)


def _with_mechanic(name, tiers=(2, 3, 4)):
    for seed in range(200):
        for tier in tiers:
            level = generate(tier, seed, 1.0, mechanics=True)
            if name in level.mechanics.split(","):
                return level
    raise AssertionError(f"no level with {name}")


def test_mechanics_levels_are_solvable_and_practice_only():
    seen = set()
    for tier in (2, 3, 4):
        for seed in range(40):
            level = generate(tier, seed, 1.0, mechanics=True)
            assert solve(level.grid.splitlines()) is not None
            assert len(level.locks) == {2: 0, 3: 1, 4: 2}[tier]
            seen |= set(filter(None, level.mechanics.split(",")))
    assert seen == {"lift", "gate", "tele"}
    assert generate(3, 5).mechanics == "" and generate(3, 5).grid != generate(3, 5, mechanics=True).grid
    with pytest.raises(ValueError):
        generate(1, 1, mechanics=True)


def test_extra_ammo_keeps_the_layout():
    plain, more = generate(4, 12), generate(4, 12, extra_ammo=3)
    a, b = plain.grid.splitlines(), more.grid.splitlines()
    changed = [(x, y) for r in range(len(a)) for x, y in zip(a[r], b[r]) if x != y]
    assert len(changed) == 3 and all(x in ".=" and y in "ae" for x, y in changed)


@pytest.mark.parametrize("name", ["lift", "gate", "tele"])
def test_mechanics_walker_reaches_exit_in_engine(name, tmp_path):
    level = _with_mechanic(name)
    grid = re.sub("[zscidkl]", "v", level.grid)  # monsters out; an item keeps the cell's floor height
    lines = grid.splitlines()
    path = write_grid_wad(grid, tmp_path / "m.wad", player_angle=level.player_angle)
    if "gate" in level.mechanics:
        assert 0 in load_mapinfo(path, "MAP01").door_sectors.values()
    env = make_env(str(path), "MAP01", episode_ticks=20000)
    env.reset(seed=0)
    result = walk(env, lines, solve_path(lines), max_steps=4000)
    env.close()
    assert result["exit_reached"], (level.tier, level.seed, level.mechanics)


def test_bug_hunt_regressions():
    generate(3, 1661, 0.75)
    assert len(generate(4, 255, 0.0).locks) == 2
    for seed in range(300):
        assert len(generate(4, seed, 0.0).locks) == 2


def test_unknown_grid_characters_are_rejected():
    from doomai.maps.grid import compile_grid

    with pytest.raises(ValueError):
        compile_grid("#####\n#P Q#\n#####")


def test_adjacent_doors_close_their_sectors():
    from doomai.maps.grid import compile_grid

    text = compile_grid("########\n#P.RB.E#\n########")
    lines = [l for l in text.splitlines() if "twosided" in l]
    assert len(lines) == 4 and sum("special" not in l for l in lines) == 1
