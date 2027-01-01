"""--ramp: practice moves from easy tiers to hard ones, and real maps join easiest first; no real map needs a kill to open its way out."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

import doomai.envs.shaped as shaped
from doomai.ppo import RAMP_FIRST, RAMP_LAST, main, ramp_mix, ramp_progress, ramp_real
from doomai.real_order import FILE, by_hardness, key, opened, ordered
from doomai.realmaps import KILL_GATED, _lumps, freedoom_maps, kill_gated, practice_maps
from doomai.worker import FREEDOOM_TIER, PACK_TIER, worker_main

ALL = [1, 2, 3, 4, 5, 6, 7]


def test_practice_moves_from_the_easy_tiers_to_the_hard_ones():
    assert sum(RAMP_FIRST) == pytest.approx(1) and sum(RAMP_LAST) == pytest.approx(1)
    easy = [sum(ramp_mix(ALL, p)[:3]) for p in np.linspace(0, 1, 11)]
    hard = [sum(ramp_mix(ALL, p)[4:]) for p in np.linspace(0, 1, 11)]
    assert easy == sorted(easy, reverse=True) and easy[0] > 0.7 and easy[-1] < 0.25
    assert hard == sorted(hard) and hard[0] < 0.2 and hard[-1] > 0.6
    assert all(w > 0 for p in (0, 0.5, 1) for w in ramp_mix(ALL, p))  # no tier is ever dropped
    assert ramp_mix([1, 5], 0.0) == [RAMP_FIRST[0], 0, 0, 0, RAMP_FIRST[4], 0, 0]


def test_progress_is_the_mean_level_of_the_practised_tiers():
    assert ramp_progress(ALL, [0.0] * 7, [0.0] * 7) == 0.0
    assert ramp_progress([1, 2], [1.0, 1.0, 0, 0, 0, 0, 0], [1.0, 0.0, 0, 0, 0, 0, 0]) == 0.75  # full size without enemies is not there yet
    assert [ramp_real(p) for p in (0.0, 0.2, 0.5, 0.8, 1.0)] == pytest.approx([0, 0, 0.5, 1, 1])
    assert ramp_real(0.5, [1, 2, 3, 4], 5) == 0.0 and ramp_real(0.5, [1, 2, 3, 4, 5], 5) == pytest.approx(0.5)  # --real-after-tier 5


def test_maps_open_from_easy_to_hard():
    maps = ["far, many", "near, few", "unmeasured", "near, many"]
    assert by_hardness(maps, [(9.0, 90.0), (1.0, 5.0), None, (1.5, 80.0)]) == ["near, few", "near, many", "far, many", "unmeasured"]
    ten = list(range(10))
    assert opened(ten, 0.0) == [0] and opened(ten, 1.0) == ten and len(opened(ten, 0.5)) in (5, 6) and opened([7], 0.0) == [7]


def test_every_practice_map_is_measured():
    table = json.loads(FILE.read_text())
    maps = freedoom_maps() + practice_maps()
    assert not [m for m in maps if key(*m) not in table]
    assert sorted(ordered(maps)) == sorted(maps)


def test_no_practised_real_map_has_doors_that_open_when_monsters_die():
    from doomai.pool.manifest import pool_maps

    maps = set(freedoom_maps() + practice_maps() + [(e["wad"], e["map"]) for e in pool_maps("train") if not kill_gated(e["wad"], e["map"])])
    assert not {key(*m) for m in maps} & KILL_GATED
    for wad in {w for w, _ in maps}:
        current = None
        for name, data in _lumps(Path(wad)):
            if (name.startswith("MAP") and name[3:].isdigit()) or (len(name) == 4 and name[0] == "E" and name[2] == "M"):
                current = name
            elif name == "SECTORS" and (wad, current) in maps:
                tags = {struct.unpack_from("<H", data, 26 * i + 24)[0] for i in range(len(data) // 26)}
                assert not tags & {666, 667}, (wad, current)


class Pipe:
    def __init__(self, commands):
        self.commands, self.sent = list(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.pop(0)

    def send(self, msg):
        self.sent.append(msg)


@pytest.mark.parametrize("scale", [0.0, 0.05])
def test_worker_plays_real_maps_only_as_far_as_the_ramp_is(tmp_path, monkeypatch, scale):
    played = []

    class Short(shaped.ShapedDoomEnv):
        def __init__(self, wad, map_name="MAP01", **kwargs):
            played.append((wad, map_name))
            super().__init__(wad, map_name, **{**kwargs, "auto_ticks": False, "episode_ticks": 40})

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 45 + [("close", None)])
    worker_main(pipe, 0, 1, [0.5] * 7, [1.0] + [0.0] * 6, 7, str(tmp_path), {"subgoal": 0.05}, 1.0 / max(scale, 0.05), {}, {"ramp": [scale], "packs": True})
    ends = [s for reply in pipe.sent[1:] for _o, _r, done, s, _f in reply if done]
    assert ends
    if scale == 0.0:
        assert all(s["tier"] == 1 for s in ends)
    else:
        assert all(s["tier"] in (FREEDOOM_TIER, PACK_TIER) for s in ends)
        maps = ordered(freedoom_maps() + practice_maps())
        assert set(played) <= set(opened(maps, scale))


def test_the_trainer_runs_with_every_kind_of_practice_and_keeps_its_place_on_resume(tmp_path, capsys):
    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "2", "--rollout", "32", "--tiers", *map(str, ALL),
             "--subgoal", "0.05", "--ramp", "--auto-mix", "--scatter-share", "0.4", 
             "--freedoom-share", "0.5", "--packs", "--pool-share", "0.3", "--exit-hint", "0.25", "--near-exit", "0.4", "--true-pose", "--enemy-kind",
             "--eval-every", "0", "--save-every", "1", "--epochs", "1"]
    main([*flags, "--max-updates", "1"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    ck["difficulty"] = ck["combat"] = [1.0] * 7
    torch.save(ck, run / "latest.pt")
    main([*flags, "--max-updates", "6", "--resume", str(run / "latest.pt")])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["update"] == 6 and ck["combat"] == [1.0] * 7
    assert "non-finite" not in capsys.readouterr().out
