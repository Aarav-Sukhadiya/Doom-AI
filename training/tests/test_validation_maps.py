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
