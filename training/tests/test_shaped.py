import numpy as np
import pytest

from doom_env import make_env
from doomai.envs.shaped import REWARD, ShapedDoomEnv
from doomai.maps.generate import solve_path
from doomai.maps.grid import write_grid_wad
from doomai.maps.walker import walk

NOOP = np.zeros(9, np.int8)
ATTACK = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0], np.int8)


def run_walker(tmp_path, grid, ticks=2000):
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=ticks)
    env.reset(seed=0)
    events = []
    step = env.step

    def logged(action):
        out = step(action)
        events.append(out[4])
        return out

    env.step = logged
    result = walk(env, grid.splitlines(), solve_path(grid.splitlines()))
    env.close()
    return result, events


def fired(events, term):
    return [e["reward_terms"][term] for e in events if abs(e["reward_terms"].get(term, 0.0)) > 1e-9]


def test_key_locked_door_exit_fire_once(tmp_path):
    result, events = run_walker(tmp_path, "############\n#P.r..R...E#\n############")
    assert result["exit_reached"]
    assert fired(events, "key") == [3.0]
    assert fired(events, "locked_door") == [3.0]
    assert fired(events, "door") == []
    assert fired(events, "futile_use") == []
    assert len(fired(events, "exit")) == 1 and fired(events, "exit")[0] > 10.0
    assert events[-1]["episode_stats"]["steps"] == len(events)


def test_plain_door_and_sectors(tmp_path):
    result, events = run_walker(tmp_path, "##########\n#P..D...E#\n##########")
    assert result["exit_reached"]
    assert fired(events, "door") == [1.0]
    assert sum(fired(events, "new_sector")) == 0.4


def test_kill_and_damage_dealt(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P.....z#\n#########", tmp_path / "m.wad")), "MAP01", episode_ticks=2000)
    env.reset(seed=0)
    kills = dealt = 0.0
    for i in range(150):
        _, _, term, trunc, info = env.step(ATTACK if i % 2 == 0 else NOOP)
        kills += info["reward_terms"]["kill"]
        dealt += info["reward_terms"]["damage_dealt"]
        if term or trunc or kills:
            break
    env.close()
    assert kills == 1.0
    assert dealt > 0.0


def test_death_penalty_does_not_depend_on_time(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("###########\n#P.......c#\n#ccc......#\n###########", tmp_path / "m.wad")), "MAP01", episode_ticks=8000)
    env.reset(seed=0)
    for _ in range(2000):
        _, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            break
    env.close()
    assert term and info["episode_stats"]["dead"] == 1.0
    assert info["reward_terms"]["death"] == REWARD["death"] + REWARD["death_early"]
    assert REWARD["death_early"] == 0.0  # a time-scaled death penalty pays the agent to stall


def test_observations_match_official_env(tmp_path):
    path = str(write_grid_wad("##########\n#P..D..z.E#\n##########", tmp_path / "m.wad"))
    a = make_env(path, "MAP01", episode_ticks=400)
    b = ShapedDoomEnv(path, "MAP01", episode_ticks=400)
    oa, _ = a.reset(seed=1)
    ob, _ = b.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(60):
        for key in ("vitals", "depth", "rgb"):
            np.testing.assert_array_equal(oa[key], ob[key])
        np.testing.assert_array_equal(oa["rays"]["distance"], ob["rays"]["distance"])
        action = (rng.random(9) < 0.3).astype(np.int8)
        oa, _, ta, tra, _ = a.step(action)
        ob, _, tb, trb, _ = b.step(action)
        if ta or tra:
            break
    a.close()
    b.close()


def _walk_with_subgoal(tmp_path, grid, scale=0.05):
    import re

    from doomai.envs.subgoals import Subgoals

    clean = re.sub("[zscidkl]", ".", grid)
    env = ShapedDoomEnv(str(write_grid_wad(clean, tmp_path / "m.wad")), "MAP01", episode_ticks=8000,
                        reward={"subgoal": scale}, subgoal_grid=clean)
    env.reset(seed=0)
    events = []
    step = env.step

    def logged(action):
        out = step(action)
        events.append(out[4])
        return out

    env.step = logged
    result = walk(env, clean.splitlines(), solve_path(clean.splitlines()))
    env.close()
    return result, events, Subgoals(clean)


def test_subgoal_shaping_rewards_progress_through_key_lock_exit(tmp_path):
    from doomai.maps.generate import generate_classic as generate

    for tier in (3, 4):
        level = generate(tier, 9, difficulty=0.5)
        result, events, sub = _walk_with_subgoal(tmp_path, level.grid)
        assert result["exit_reached"]
        shaping = [e["reward_terms"].get("subgoal", 0.0) for e in events]
        assert sum(shaping) > 0.05 * (len(sub.stages) - 1) * sub.d_max * 0.5
        assert sub.stages[-1][0] == "exit" and len(sub.stages) == 1 + 2 * (tier - 2)


def test_subgoal_shaping_penalises_walking_away(tmp_path):
    grid = "############\n#.....P..r.R...E#\n############"
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=400,
                        reward={"subgoal": 0.05}, subgoal_grid=grid)
    env.reset(seed=0)
    back = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], np.int8)
    total = sum(env.step(back)[4]["reward_terms"]["subgoal"] for _ in range(20))
    env.close()
    assert total < 0


def test_subgoal_shaping_off_by_default(tmp_path):
    result, events = run_walker(tmp_path, "##########\n#P..D...E#\n##########")
    assert all("subgoal" not in e["reward_terms"] for e in events)


def test_firing_with_no_enemy_in_view_is_penalised(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P......#\n#########", tmp_path / "m.wad")), "MAP01", episode_ticks=400)
    env.reset(seed=0)
    idle = ammo = 0.0
    for _ in range(10):
        terms = env.step(ATTACK)[4]["reward_terms"]
        idle += terms["idle_fire"]
        ammo += terms["ammo_used"]
    env.close()
    assert idle < 0 and ammo < 0


def test_firing_at_a_visible_enemy_is_not_idle(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P.....z#\n#########", tmp_path / "m.wad")), "MAP01", episode_ticks=400)
    env.reset(seed=0)
    terms = env.step(ATTACK)[4]["reward_terms"]
    env.close()
    assert terms["idle_fire"] == 0.0


def test_pickups_paid_once_and_weapon_detected(tmp_path):
    result, events = run_walker(tmp_path, "#############\n#P.g.a.o...E#\n#############")
    assert result["exit_reached"]
    assert fired(events, "pickup_weapon") == [1.5]
    assert len(fired(events, "pickup_ammo")) >= 2
    assert fired(events, "pickup_armor") == [0.5]
    assert fired(events, "pickup_health") == []
    assert events[-1]["episode_stats"]["pickups"] >= 4


def test_weapon_pickups_counted_and_upgrades_judged_against_the_gun_in_hand(tmp_path):
    # Shotgun then chaingun: each beats the gun in hand when picked up (pistol, then shotgun).
    stats = run_walker(tmp_path, "###################\n#P...g.......n...E#\n###################")[1][-1]["episode_stats"]
    assert (stats["weapon_pickups"], stats["better_pickups"]) == (2.0, 2.0)
    # Chaingun then shotgun: the shotgun is a pickup but not an upgrade over the chaingun in hand.
    stats = run_walker(tmp_path, "###################\n#P...n.......g...E#\n###################")[1][-1]["episode_stats"]
    assert (stats["weapon_pickups"], stats["better_pickups"]) == (2.0, 1.0)


def test_weapons_added_without_changing_layout():
    from doomai.maps.generate import generate_classic as generate

    with_weapon = 0
    for seed in range(40):
        level = generate(4, seed)
        stripped = level.grid.replace("g", ".").replace("n", ".")
        assert "g" not in stripped and "n" not in stripped
        with_weapon += level.grid != stripped
    assert 10 <= with_weapon <= 35


def test_use_on_locked_door_without_key_is_penalised(tmp_path):
    use = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0], np.int8)
    for grid, expect in (("#######\n#PY..E#\n#######", True), ("#######\n#PD..E#\n#######", False)):
        env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=400)
        env.reset(seed=0)
        hits = 0
        for i in range(10):
            _, _, term, trunc, info = env.step(use if i % 2 == 0 else NOOP)
            hits += info["reward_terms"]["futile_use"] < 0
            if term or trunc:
                break
        env.close()
        assert (hits > 0) == expect


def test_exit_stretch_pull_is_boosted(tmp_path):
    grid = "#############\n#P..........E#\n#############".replace("..........E#", ".........E#")
    totals = {}
    for boost in (1.0, 2.0):
        env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=600,
                            reward={"subgoal": 0.05, "subgoal_exit_boost": boost}, subgoal_grid=grid)
        env.reset(seed=0)
        total = 0.0
        for _ in range(12):
            _, _, term, trunc, info = env.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8))
            total += info["reward_terms"].get("subgoal", 0.0)
            if term or trunc:
                break
        env.close()
        totals[boost] = total
    assert totals[1.0] > 0 and abs(totals[2.0] - 2 * totals[1.0]) < 1e-6


def test_boxed_in_with_enemy_is_flagged_but_open_room_is_not(tmp_path):
    results = {}
    for name, grid in (("corridor", "##############\n#P..........z#\n##############"),
                       ("room", "##############\n#............#\n#............#\n#.....P.....z#\n#............#\n#............#\n##############")):
        env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / f"{name}.wad")), "MAP01", episode_ticks=400)
        env.reset(seed=0)
        boxed = 0
        for _ in range(6):
            _, _, term, trunc, info = env.step(NOOP)
            boxed += info["reward_terms"]["cornered"] < 0
            if term or trunc:
                break
        env.close()
        results[name] = boxed
    assert results["corridor"] > 0 and results["room"] == 0


def test_strafing_away_from_a_fireball_is_rewarded(tmp_path):
    grid = "#################\n#...............#\n#...............#\n#.......P......i#\n#...............#\n#...............#\n#################"
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "imp.wad")), "MAP01", episode_ticks=1400)
    env.reset(seed=0)
    left, right = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], np.int8), np.array([0, 0, 0, 1, 0, 0, 0, 0, 0], np.int8)
    dodged = 0.0
    for i in range(300):
        _, _, term, trunc, info = env.step(left if (i // 6) % 2 == 0 else right)
        dodged += info["reward_terms"]["dodge"]
        if term or trunc or dodged > 0:
            break
    env.close()
    assert dodged > 0


def test_pickups_pay_more_when_running_low():
    from doomai.envs.shaped import AMMO_LOW, HEALTH_LOW, need

    assert need(0.0, HEALTH_LOW) == 1.0 and need(100.0, HEALTH_LOW) == 0.0
    assert need(30.0, HEALTH_LOW) == 0.5
    got = need([0.0, 8.0, 2.0, 100.0], AMMO_LOW)
    assert list(got) == [1.0, 0.0, 0.5, 0.0]


def test_exit_hint_points_to_the_exit_on_a_real_map():
    import vizdoom
    from pathlib import Path

    from doomai.envs.exithint import ExitHint

    wad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
    hint = ExitHint(wad, "MAP02")
    assert hint.reachable > 0.9
    exit_sector = int(np.argmin(hint.dist))
    x, y = hint.ways[exit_sector][np.argmin(hint.ways[exit_sector][:, 2]), :2]
    assert hint.potential(exit_sector, x, y) == pytest.approx(0.0, abs=1.0)
    far = int(np.nanargmax(np.where(np.isfinite(hint.dist), hint.dist, np.nan)))
    assert hint.potential(far, *hint.centre[far]) < -1000


def test_exit_hint_reward_only_when_asked(tmp_path):
    import vizdoom
    from pathlib import Path

    wad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
    off = ShapedDoomEnv(wad, "MAP02", episode_ticks=200)
    on = ShapedDoomEnv(wad, "MAP02", episode_ticks=200, reward={"exit_hint": 0.05})
    seen = {}
    for name, env in (("off", off), ("on", on)):
        env.reset(seed=0)
        total = 0.0
        for _ in range(40):
            _, _, term, trunc, info = env.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8))
            total += abs(info["reward_terms"].get("exit_hint", 0.0))
            if term or trunc:
                break
        seen[name] = total
        env.close()
    assert seen["off"] == 0.0 and seen["on"] > 0.0
