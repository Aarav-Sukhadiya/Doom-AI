"""The seven tiers (doomai.maps.ladder): from plain rooms to levels like real maps, and finishable in the engine."""

import re

import numpy as np
import pytest

from doom_env.mapinfo import load_mapinfo
from doomai.envs.shaped import ShapedDoomEnv
from doomai.maps.generate import TIERS, WEAK, generate, solve, solve_path
from doomai.maps.grid import DAMAGE_FLOOR, THINGS, compile_grid, write_grid_wad
from doomai.maps.ladder import HARD_KINDS, clear_lines
from doomai.maps.walker import walk
from doomai.pool.measure import MONSTERS

KINDS = "".join(ch for ch, thing in THINGS.items() if thing in MONSTERS)
WEAPONS = "gnwj"
LOCK = {"R": 129, "B": 130, "Y": 131}


def count(level, chars) -> int:
    return sum(level.grid.count(c) for c in chars)


def floor(level) -> int:
    return sum(ch not in "#XS\n" for ch in level.grid)


@pytest.mark.parametrize("tier", TIERS)
def test_every_level_can_be_finished_and_no_lock_walked_round(tier):
    for seed in range(60 if tier < 6 else 20):
        level = generate(tier, seed, (seed % 5) / 4)
        lines, high = clear_lines(level), level.looks["heights"]
        assert level.grid.count("P") == 1 and 2100 <= level.episode_ticks <= 10500
        assert solve(lines, high) is not None
        for colour in level.locks:  # every key is needed
            assert solve([line.replace(colour.lower(), ".") for line in lines], high) is None
        if "gate" in level.mechanics:
            assert solve([line.replace("S", "#") for line in lines], high) is None


def test_levels_repeat_and_bad_tiers_are_refused():
    assert generate(5, 42) == generate(5, 42) and generate(5, 42).grid != generate(5, 43).grid
    with pytest.raises(ValueError):
        generate(8, 1)


def test_small_levels_with_many_locks_still_build():
    assert generate(4, 1023, 0.0).grid  # no room for its two keys and gate: it gets fewer


def test_tiers_climb_from_plain_rooms_to_real_maps():
    levels = {t: [generate(t, s) for s in range(24)] for t in TIERS}
    for measure in (floor, lambda lv: lv.shortest_steps, lambda lv: count(lv, KINDS), lambda lv: lv.episode_ticks):
        means = [np.mean([measure(lv) for lv in levels[t]]) for t in TIERS]
        assert means == sorted(means) and len(set(means)) == 7
    for lv in levels[1]:  # plain: flat, no doors, no cut corners, nothing in the way
        assert not lv.locks and not lv.mechanics and not set(lv.grid) & set("DGLRBY") and not lv.looks.get("decor") and not lv.looks.get("wedges")
        assert set(sum(lv.looks["heights"], [])) == {0}
    # Tier 7 against the medians of 58 Freedoom and 189 community maps: 2450 cells of floor, 105 to 120 monsters, 35 decorations.
    top = levels[7]
    assert 2000 < np.median([floor(lv) for lv in top]) < 2900
    assert 85 < np.median([count(lv, KINDS) for lv in top]) < 130
    assert 25 < np.median([len(lv.looks["decor"]) for lv in top]) < 50
    assert 0.2 < np.mean([bool(lv.locks) for lv in top]) < 0.7
    assert set().union(*(lv.mechanics.split(",") for lv in top)) >= {"stairs", "lift", "gate", "ledge", "platform", "pool"}
    assert any(f"special = {DAMAGE_FLOOR};" in compile_grid(lv.grid, looks=lv.looks) for lv in top)


@pytest.mark.parametrize("tier", TIERS)
def test_combat_level_changes_only_the_monsters(tier):
    for seed in range(6):
        full, none, few, mid = (generate(tier, seed, combat=c) for c in (None, 0.0, 0.1, 0.6))
        assert generate(tier, seed, combat=1.0).grid == full.grid
        assert count(none, KINDS + WEAPONS) == 0 and 1 <= count(few, KINDS) <= count(mid, KINDS) <= count(full, KINDS)
        assert {c for c in few.grid if c in KINDS} <= set(WEAK) and count(mid, HARD_KINDS) == 0
        assert re.sub(f"[{KINDS}{WEAPONS}]", ".", full.grid) == re.sub(f"[{KINDS}{WEAPONS}]", ".", none.grid)
        assert none.looks == full.looks


def test_hard_monsters_come_in_gradually():
    share = lambda c: np.mean([count(generate(6, s, combat=c), HARD_KINDS) for s in range(12)])  # noqa: E731
    assert share(0.6) == 0 < share(0.7) < share(0.9) < share(1.0)


def test_nothing_stands_in_a_wall_and_big_monsters_have_room():
    for seed in range(8):
        level = generate(7, seed)
        rows, high = level.grid.splitlines(), level.looks["heights"]
        for r, c, _ in [*level.looks["wedges"], *level.looks["decor"]]:
            assert rows[r][c] == "."
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch in "HVMAO":
                    assert all(rows[r + a][c + b] not in "#XS" and high[r + a][c + b] == high[r][c] for a in (-1, 0, 1) for b in (-1, 0, 1))


def test_doors_and_passages_leave_room_for_the_player():
    blocks = lambda text, kind: [dict(re.findall(r'(\w+) = "?([^;"]+)', line)) for line in text.splitlines() if line.startswith(kind + " ")]  # noqa: E731
    for tier in TIERS:
        for seed in range(6):
            level = generate(tier, seed)
            text = compile_grid(level.grid, looks=level.looks)
            sectors, sides = blocks(text, "sector"), blocks(text, "sidedef")
            for line in blocks(text, "linedef"):
                if "sideback" not in line:
                    continue
                a, b = (sectors[int(sides[int(line[k])]["sector"])] for k in ("sidefront", "sideback"))
                floors, ceilings = [int(s["heightfloor"]) for s in (a, b)], [int(s["heightceiling"]) for s in (a, b)]
                shut = any(f == c for f, c in zip(floors, ceilings))
                assert (max(ceilings) - 4 if shut else min(ceilings)) - max(floors) >= 56


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("tier", TIERS)
def test_a_scripted_walker_finishes_in_the_engine(tier, seed, tmp_path):
    level = generate(tier, seed, combat=0.0)
    path = write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle, looks=level.looks)
    info = load_mapinfo(path, "MAP01")
    assert sorted(v for v in info.door_sectors.values() if v) == sorted(LOCK[c] for c in level.locks)
    env = ShapedDoomEnv(str(path), "MAP01", episode_ticks=level.episode_ticks, reward={"subgoal": 0.05}, subgoal_grid=level.grid, subgoal_heights=level.looks["heights"])
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains({k: v for k, v in obs.items() if k in env.observation_space.spaces})
    lines = clear_lines(level)
    result = walk(env, lines, solve_path(lines, level.looks["heights"]))
    env.close()
    assert result["exit_reached"], (tier, seed, level.mechanics, result)
    assert tier == 1 or env.episode_terms["subgoal"] > 0


KIND = {"lift", "ledge", "gate", "pool"}


@pytest.mark.parametrize("size, known", [(0.0, ["lift"]), (0.3, ["lift", "ledge"]), (0.6, ["lift", "ledge", "gate"]), (0.9, ["lift", "ledge", "gate", "pool"])])
def test_tier_4_brings_its_features_in_one_at_a_time(size, known):
    levels = [generate(4, s, size) for s in range(40)]
    found = [KIND & set(lv.mechanics.split(",")) for lv in levels]
    assert set().union(*found) == set(known)
    assert np.mean([known[-1] in f for f in found]) >= 0.5  # the newest one is there to be practised
    if "pool" not in known:
        assert not any(f"special = {DAMAGE_FLOOR};" in compile_grid(lv.grid, looks=lv.looks) for lv in levels)


def test_tier_5_mixes_few_features_while_it_is_small():
    most = [max(len(KIND & set(generate(5, s, size).mechanics.split(","))) for s in range(30)) for size in (0.0, 0.3, 0.6, 1.0)]
    assert most[0] == 1 and most[1] == 2 and most[2] == 3 and most[3] == 4
