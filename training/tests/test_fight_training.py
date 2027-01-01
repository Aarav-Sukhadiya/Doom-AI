"""Enemies in training: a gradual ramp of hard enemies, levels that never ask for kills, a practice mix that moves off
mastered tiers, and validation that says how noisy it is."""

import hashlib
import json

import numpy as np
import pytest
import torch

from doomai.envs.shaped import REWARD, ShapedDoomEnv
from doomai.maps.generate import EVAL_SEED_START, HARD
from doomai.maps.generate import generate_classic as generate
from doomai.maps.grid import write_grid_wad

NOOP = np.zeros(9, np.int8)
FORWARD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
ATTACK = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0], np.int8)


def count(grid: str, chars) -> int:
    return sum(grid.count(c) for c in chars)


# ---- test levels stay as they were ----

# The first 25 validation levels of every tier, taken before the hard-enemy ramp was added.
LEVEL_DIGESTS = {1: "1ba0f9c097e3", 2: "6511dd6d27ff", 3: "5bb7121974ed", 4: "d2dda43db489", 5: "b1f78f49ed45", 6: "5c8ce7298d6f", 7: "8509e0576af1"}


@pytest.mark.parametrize("tier", range(1, 8))
def test_validation_levels_are_unchanged(tier):
    grids = "".join(generate(tier, EVAL_SEED_START[tier] + k, 1.0).grid for k in range(25))
    assert hashlib.sha1(grids.encode()).hexdigest()[:12] == LEVEL_DIGESTS[tier]


# ---- hard enemies arrive gradually ----

@pytest.mark.parametrize("tier", [1, 4, 5, 6, 7])
def test_hard_enemies_ramp_up_between_combat_070_and_1(tier):
    mean = lambda c: np.mean([count(generate(tier, s, 1.0, combat=c).grid, HARD) for s in range(150)])
    none, start, late, full = mean(0.6), mean(0.7), mean(0.9), mean(1.0)
    assert none == 0
    assert 0 < start < 0.4 * full  # it used to jump straight to about two thirds of the full number
    assert start < late < full


# ---- killing is never needed to finish a level, and never finishes one ----

def shoot(env, limit=400):
    env.reset(seed=0)
    for i in range(limit):
        _, _, term, trunc, info = env.step(ATTACK if i % 2 == 0 else NOOP)
        if term or trunc:
            return term, trunc, info
    return False, False, info


def test_killing_everything_does_not_end_a_normal_level(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P.....z#\n#########", tmp_path / "m.wad")), episode_ticks=1200)
    term, trunc, info = shoot(env)
    env.close()
    assert trunc and not term and info["episode_stats"]["exit"] == 0.0 and info["episode_stats"]["kills"] == 1.0


def test_the_exit_pays_in_full_without_a_kill(tmp_path):
    grid = "##########\n#P......E#\n##########\n#z..z..z.#\n##########"  # the enemies are sealed in the lower room
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), episode_ticks=3000)
    env.reset(seed=0)
    for _ in range(300):
        _, _, term, trunc, info = env.step(FORWARD)
        if term or trunc:
            break
    env.close()
    assert term and info["exit_reached"] and info["episode_stats"]["kills"] == 0.0
    assert info["episode_stats"]["exit"] == 1.0 and info["reward_terms"]["exit"] > REWARD["exit"]


# ---- practice moves off mastered tiers ----

def test_auto_mix_cuts_mastered_tiers_and_brings_them_back():
    from doomai.ppo import auto_mix

    base, mastered = [1.25, 1.0, 1.0, 0.0, 1.25, 0.0, 0.0], set()
    assert auto_mix(base, {1: 0.89, 5: 0.5}, mastered) == base
    assert auto_mix(base, {1: 0.91, 2: 0.95, 5: 0.5}, mastered) == [0.3125, 0.25, 1.0, 0.0, 1.25, 0.0, 0.0]
    assert mastered == {1, 2}
    assert auto_mix(base, {1: 0.87, 2: 0.84}, mastered) == [0.3125, 1.0, 1.0, 0.0, 1.25, 0.0, 0.0]  # 87% keeps it, 84% does not
    assert auto_mix(base, {}, mastered)[0] == 0.3125  # no fresh games: no change


# ---- validation noise ----

def test_validation_reports_its_own_noise():
    from doomai.evaluate import score_noise

    def results(n):
        return [{"tier": 5, "exit": float(i % 2), "keys": 0, "doors_opened": 0, "sectors": 0, "kills": 0, "dead": 0.0} for i in range(n)]

    assert score_noise(results(400)) == pytest.approx(1.96 * 5.0 / 20, rel=0.01)  # scores 0 or 10: sd 5
    assert score_noise(results(100)) == pytest.approx(2 * score_noise(results(400)), rel=0.02)


def test_trainer_validates_on_forty_levels_a_tier_by_default(capsys):
    from doomai.ppo import main

    with pytest.raises(SystemExit):
        main(["--help"])
    assert "levels per tier in background validation (default 40)" in " ".join(capsys.readouterr().out.split())


# ---- the whole trainer with every new option ----

def test_trainer_runs_saves_and_resumes_with_auto_mix(tmp_path, capsys):
    from doomai.ppo import main

    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "2", "--rollout", "32", "--tiers", "1", "5",
             "--ramp", "--auto-mix", "--eval-every", "0", "--save-every", "1", "--epochs", "1"]
    main([*flags, "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["update"] == 2
    ck["arena"] = 0.6  # as in a 2026-12-22-gru-arenas checkpoint, from when practice had arenas: ignored
    torch.save(ck, run / "latest.pt")
    main([*flags, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    assert torch.load(run / "latest.pt", weights_only=False)["update"] == 3
    assert "non-finite" not in capsys.readouterr().out
    assert json.loads((run / "args.json").read_text())["auto_mix"] is True
