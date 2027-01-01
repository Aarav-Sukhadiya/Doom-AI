"""The real maps of background validation: never practised on, and playable."""

import numpy as np
import pytest

from doomai import evaluate, realmaps
from doomai.envs.shaped import ShapedDoomEnv
from doomai.pool.manifest import load_manifest

FORWARD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)


def test_validation_maps_are_in_no_other_set():
    assert len(set(realmaps.VALIDATION_MAPS)) == 28 and {p for p, _ in realmaps.VALIDATION_MAPS[:7]} == set(realmaps.VALIDATION_PACKS)
    assert not set(realmaps.VALIDATION_PACKS) & set(realmaps.PACKS)
    assert not {e["source"] for e in load_manifest()} & set(realmaps.VALIDATION_PACKS)
    practised = {m for _, m in realmaps.freedoom_maps()}
    assert "E1M1" in practised and not practised & set(realmaps.FREEDOOM_HELD_OUT)


def test_validation_asks_for_the_real_maps(monkeypatch):
    asked = []

    class Pool:
        def __init__(self, procs): pass
        def __enter__(self): return self
        def __exit__(self, *e): return False
        def map(self, f, jobs, chunksize=1):
            asked.extend(jobs)
            base = dict(exit=0.0, dead=1.0, kills=0.0, sectors=1.0, keys=0.0, doors_opened=0.0, steps=5.0)
            return [dict(base, tier=j[0], **({"route": 0.5} if j[0] in (evaluate.FREEDOOM, evaluate.PACKS) else {})) for j in jobs]

    monkeypatch.setattr(evaluate.mp, "get_context", lambda kind: type("C", (), {"Pool": Pool}))
    summary, _ = evaluate.evaluate("", per_tier=1, freedoom_held_out=True, packs=28)
    assert [j[5] for j in asked if j[0] == evaluate.FREEDOOM] == list(realmaps.FREEDOOM_HELD_OUT)
    assert sum(j[0] == evaluate.PACKS for j in asked) == len(realmaps.validation_maps())
    assert summary["freedoom2"]["route"] == 0.5 and "route" not in summary["tier7"]


@pytest.mark.parametrize("pack", sorted(realmaps.VALIDATION_PACKS))
def test_validation_maps_load_with_a_way_out(pack):
    maps = [(w, m) for (w, m), (p, _) in zip(realmaps.validation_maps(), realmaps.VALIDATION_MAPS) if p == pack]
    if len(realmaps.validation_maps()) < 28:
        pytest.skip("validation packs not on disk (python -m doomai.fetch_wads)")
    for wad, name in maps:
        env = ShapedDoomEnv(wad, name, auto_ticks=True, reward={"exit_hint": 0.25}, engine_args="-nomonsters")
        env.reset(seed=0)
        assert env.auto_ticks and env._hint.route(*env._hint.start) and 1000 < env.exit_distance() < 6500, name
        a, moved = env.privileged_state(), 0.0
        for k in range(24):
            act = FORWARD.copy()
            act[4] = k % 8 == 7  # turn a little: some starts face a wall
            if env.step(act)[2]:
                break
            b = env.privileged_state()
            moved = max(moved, float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])))
        env.close()
        assert moved > 8, name


def test_score_is_exits_then_the_way_covered_by_weight_not_by_count():
    game = lambda tier, exit=0.0, **k: dict(tier=tier, exit=exit, **k)  # noqa: E731
    assert evaluate.level_points(game(7, kills=100.0, sectors=300.0, keys=3.0)) == 0
    assert evaluate.level_points(game(7, route=0.4)) == 2 and evaluate.level_points(game(7, 1.0, route=1.0)) == 10
    everything = [game(t, 1.0) for t in range(1, 8)]
    assert evaluate.score(everything)[0] == 10
    # 28 community and 7 Freedoom maps are one group of weight 6 out of 19; a kind with more games weighs no more.
    real = [game(evaluate.PACKS)] * 28 + [game(evaluate.FREEDOOM)] * 7
    assert evaluate.score(everything * 5 + real)[0] == pytest.approx(10 * 13 / 19)
    assert evaluate.score([*everything, *real, game(0), game(evaluate.SCATTER)])[0] == pytest.approx(10 * 13 / 19)


def test_way_left_falls_to_nothing_on_a_generated_level(tmp_path):
    from doomai.maps.generate import generate, solve_path
    from doomai.maps.grid import write_grid_wad
    from doomai.maps.ladder import clear_lines
    from doomai.maps.walker import walk

    level = next(lv for lv in (generate(3, s, combat=0.0) for s in range(20)) if lv.locks)
    high = level.looks["heights"]
    env = ShapedDoomEnv(str(write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle, looks=level.looks)), "MAP01",
                        episode_ticks=level.episode_ticks, reward={"subgoal": 0.05}, subgoal_grid=level.grid, subgoal_heights=high)
    env.reset(seed=0)
    first, left, step = env.way_left(), [], env.step

    def watched(action):
        out = step(action)
        if not out[2]:
            left.append(env.way_left())
        return out

    env.step = watched
    assert walk(env, clear_lines(level), solve_path(clear_lines(level), high))["exit_reached"]
    env.close()
    assert first > 0 and min(left) >= 0 and min(left) < 0.1 * first
