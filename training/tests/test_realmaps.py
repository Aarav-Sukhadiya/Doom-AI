"""Real maps: the tests and tools size their tick caps to the map, the exit hint behaves like a distance, and the
practice and held-out map lists never overlap."""

from pathlib import Path

import pytest
import vizdoom

import doomai.envs.shaped as shaped
from doomai.envs.exithint import BLUE, RED, TICKS_MAX, TICKS_MIN, YELLOW, ExitHint
from doomai.ppo import REPO

FREEDOOM2 = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
ALL_KEYS = RED | BLUE | YELLOW
WEIGHTS = str(REPO / "submission" / "weights" / "model.pt")


class Built(Exception):
    """Raised by the recording env so a test sees how a game was set up without playing it."""


@pytest.fixture
def setups(monkeypatch):
    seen = []

    class Recorder(shaped.ShapedDoomEnv):
        def __init__(self, wad, map_name="MAP01", episode_ticks=2100, **kwargs):
            seen.append({"wad": Path(wad).name, "map": map_name, "ticks": episode_ticks, "auto": kwargs.get("auto_ticks", False)})
            raise Built

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Recorder)
    return seen


def test_spec_test_sizes_real_map_caps_to_the_map(setups):
    from doomai import spec_test
    from doomai.realmaps import test_maps

    jobs = [(spec_test.FREEDOOM, 0, WEIGHTS, "MAP29"), (1, 10_005, WEIGHTS, None), (7, 40_001, WEIGHTS, None)]
    packs = test_maps(1)
    if packs:
        jobs.append((spec_test.PACKS, 0, WEIGHTS, f"{packs[0]['wad']}|{packs[0]['map']}"))
    for job in jobs:
        with pytest.raises(Built):
            spec_test.play(job)
    from doomai.maps.generate import generate

    real = [s for s in setups if s["wad"] != "m.wad"]
    generated = [s for s in setups if s["wad"] == "m.wad"]
    assert len(real) == len(jobs) - 2 and all(s["auto"] for s in real)
    # Generated levels keep the cap their generator gives them (tier 7, the complex gauntlet, gets a longer one).
    expected = [generate(1, 10_005, difficulty=1.0).episode_ticks, generate(7, 40_001, difficulty=1.0).episode_ticks]
    assert [s["ticks"] for s in generated] == expected and not any(s["auto"] for s in generated)


def test_validation_sizes_real_map_caps_to_the_map(setups):
    from doomai import evaluate

    for job in [(evaluate.FREEDOOM, 29, WEIGHTS, False, FREEDOOM2, "MAP29"), (0, 0, WEIGHTS, False, str(REPO / "maps" / "two_rooms.wad"))]:
        with pytest.raises(Built):
            evaluate._run(job)
    freedoom, two_rooms = setups
    assert freedoom["auto"] and freedoom["map"] == "MAP29"
    assert not two_rooms["auto"] and two_rooms["ticks"] == 2100  # the organisers' map keeps its official cap


@pytest.mark.parametrize("map_name", ["MAP01", "MAP05", "MAP12", "MAP20"])
def test_exit_hint_route_only_gets_closer(map_name):
    hint = ExitHint(FREEDOOM2, map_name)
    route = hint.route(*hint.start)
    assert route
    remaining = [r for _x, _y, _s, r in route]
    assert all(b <= a + 1e-6 for a, b in zip(remaining, remaining[1:]))
    start_dist = hint.start_distance()
    assert start_dist is not None and start_dist >= remaining[0] - 1e-6
    assert TICKS_MIN <= hint.ticks() <= TICKS_MAX


@pytest.mark.parametrize("map_name", ["MAP05", "MAP12", "MAP20"])
def test_missing_keys_never_make_the_way_out_shorter(map_name):
    hint = ExitHint(FREEDOOM2, map_name)
    checked = 0
    for x, y in hint.things:
        s = hint.locate(x, y)
        with_keys, without = hint.potential(s, x, y, ALL_KEYS), hint.potential(s, x, y, 0)
        if with_keys is None or without is None:
            continue
        checked += 1
        assert -without >= -with_keys - 1e-6, (x, y)
        for colour in (RED, BLUE, YELLOW):  # one key more never makes it longer either
            one = hint.potential(s, x, y, colour)
            if one is not None:
                assert -without >= -one - 1e-6 >= -with_keys - 2e-6
    assert checked


def test_practice_and_held_out_maps_never_overlap():
    from doomai.realmaps import BROKEN, catalog, practice_maps, test_maps
    from doomai.worker import FREEDOOM_TRAIN_MAPS

    assert FREEDOOM_TRAIN_MAPS < 29  # Freedoom 2 MAP29, 30 and 32 are held out for testing
    practice = set(practice_maps())
    held = {(r["wad"], r["map"]) for r in test_maps()}
    assert not practice & held
    for r in catalog():
        number = int(r["map"][3:]) if r["map"].startswith("MAP") else int(r["map"][1]) * 10 + int(r["map"][3])
        assert (r["split"] == "test") == (number % 5 == 0), r
        assert (r["pack"], r["map"]) not in BROKEN
    quick = test_maps(1)
    assert len(quick) == len({r["pack"] for r in quick})


def test_every_community_map_has_a_way_out_and_a_sane_cap():
    """Every pack map we practise or test on: the hint builds, finds an exit from the real start, and sizes a cap
    inside the bounds. (Takes about a minute: the largest maps need a few seconds each.)"""
    from doomai.realmaps import catalog

    rows = catalog()
    if not rows:
        pytest.skip("community map packs not on disk")
    bad = []
    for r in rows:
        hint = ExitHint(r["wad"], r["map"])
        if not hint.route(*hint.start) or not TICKS_MIN <= hint.ticks() <= TICKS_MAX:
            bad.append(f"{r['pack']}/{r['map']}")
    assert not bad, bad
