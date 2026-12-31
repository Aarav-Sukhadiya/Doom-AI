"""Teaching the agent to fight: arenas won by clearing them, a gradual ramp of hard enemies, a practice mix that
moves off mastered tiers, and validation that says how noisy it is."""

import hashlib
import json

import numpy as np
import pytest
import torch

import doomai.envs.shaped as shaped
from doomai.envs.shaped import REWARD, ShapedDoomEnv
from doomai.maps.generate import EVAL_SEED_START, HARD, WEAK, generate
from doomai.maps.grid import write_grid_wad
from doomai.worker import worker_main

ENEMIES = "zsidckl"
HP = {"z": 20, "s": 30, "i": 60, "d": 150, "c": 70, "k": 400, "l": 100}
NOOP = np.zeros(9, np.int8)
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


# ---- arenas ----

def generate_arena(seed, level):
    from doomai.maps.generate import generate_arena as make

    return make(seed, level)


def test_an_arena_has_no_exit_and_starts_with_one_weak_enemy():
    from doomai.tiers import ARENA

    for seed in range(20):
        level = generate_arena(seed, 0.0)
        assert level.tier == ARENA and count(level.grid, "P") == 1
        assert count(level.grid, "EXDRBY") == 0
        assert count(level.grid, ENEMIES) == 1 and count(level.grid, WEAK) == 1


def test_arena_enemies_get_more_and_harder_step_by_step():
    levels = [k / 10 for k in range(11)]
    grids = [[generate_arena(s, v).grid for s in range(60)] for v in levels]
    enemies = [np.mean([count(g, ENEMIES) for g in gs]) for gs in grids]
    hard = [np.mean([count(g, HARD) for g in gs]) for gs in grids]
    assert enemies == sorted(enemies) and enemies[-1] >= 5
    assert hard[0] == 0 and hard == sorted(hard) and hard[-1] >= 2
    assert max(np.diff(hard)) <= 1.0  # never more than one extra hard enemy a step


def test_an_arena_holds_enough_ammo_to_kill_everything_with_half_the_shots_missing():
    for seed in range(60):
        grid = generate_arena(seed, 1.0).grid
        assert (50 + 10 * grid.count("a")) * 10 >= 2 * sum(grid.count(c) * hp for c, hp in HP.items())


def test_arena_levels_are_repeatable():
    assert generate_arena(7, 0.5).grid == generate_arena(7, 0.5).grid != generate_arena(8, 0.5).grid


def shoot(env, limit=400):
    env.reset(seed=0)
    for i in range(limit):
        _, _, term, trunc, info = env.step(ATTACK if i % 2 == 0 else NOOP)
        if term or trunc:
            return term, trunc, info
    return False, False, info


def test_clearing_an_arena_is_a_win(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P.....z#\n#########", tmp_path / "m.wad")), episode_ticks=2000, clear_to_win=True)
    term, trunc, info = shoot(env)
    assert term and not trunc and info["exit_reached"]
    assert info["episode_stats"]["exit"] == 1.0 and info["episode_stats"]["dead"] == 0.0 and info["episode_stats"]["kills"] == 1.0
    assert info["reward_terms"]["exit"] > REWARD["exit"]
    obs, _ = env.reset(seed=1)  # the engine's game was still running: the next one must start clean
    _, _, term, _, info = env.step(NOOP)
    env.close()
    assert not term and not info["exit_reached"]


def test_killing_everything_does_not_end_a_normal_level(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#########\n#P.....z#\n#########", tmp_path / "m.wad")), episode_ticks=1200)
    term, trunc, info = shoot(env)
    env.close()
    assert trunc and not term and info["episode_stats"]["exit"] == 0.0 and info["episode_stats"]["kills"] == 1.0


def test_dying_in_an_arena_is_not_a_win(tmp_path):
    grid = "###########\n#P.......c#\n#ccc......#\n###########"
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), episode_ticks=8000, clear_to_win=True)
    env.reset(seed=0)
    for _ in range(2000):
        _, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            break
    env.close()
    assert term and info["episode_stats"]["dead"] == 1.0 and info["episode_stats"]["exit"] == 0.0
    assert "exit" not in info["reward_terms"]


class Pipe:
    def __init__(self, commands):
        self.commands, self.sent = list(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.pop(0)

    def send(self, msg):
        self.sent.append(msg)


def test_worker_builds_arenas_at_the_shared_level(tmp_path, monkeypatch):
    from doomai.tiers import ARENA

    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            assert kwargs["clear_to_win"]
            super().__init__(*args, **dict(kwargs, episode_ticks=40))

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 12 + [("close", None)])
    worker_main(pipe, 0, 1, [0.0] * 7, [1.0] + [0.0] * 6, 7, str(tmp_path), {"subgoal": 0.05}, 0.0, 0.0, {},
                {"arena_share": 1.0, "arena_level": [0.5]})
    ends = [s for reply in pipe.sent[1:] for _o, _r, done, s, _f in reply if done]
    assert ends and all(s["tier"] == ARENA and s["combat"] == 0.5 and s["level_enemies"] >= 2 for s in ends)


def test_arena_level_rises_when_cleared_and_falls_when_lost():
    from doomai.ppo import arena_step

    games = lambda wins, level, n=100: [{"exit": float(i < wins), "combat": level} for i in range(n)]
    assert arena_step(games(80, 0.3), 0.3) == 0.4
    assert arena_step(games(80, 0.3, 90), 0.3) == 0.3  # too few games
    assert arena_step(games(60, 0.3), 0.3) == 0.3
    assert arena_step(games(30, 0.3), 0.3) == 0.25
    assert arena_step(games(100, 1.0), 1.0) == 1.0 and arena_step(games(0, 0.0), 0.0) == 0.0
    assert arena_step(games(100, 0.2), 0.3) == 0.3  # games from the easier level do not count


# ---- fight-to-exit gauntlets: leaving pays by the share of enemies killed ----

FORWARD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
CORRIDOR = "##########\n#P..{}...E#\n##########\n#{}#\n##########"  # the lower room is sealed: enemies there cannot be reached


def shoot_then_leave(tmp_path, grid, shots=0, **kwargs):
    """Fire `shots` times or until a kill, then walk east onto the exit pad; the last step's info."""
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad")), episode_ticks=3000, **kwargs)
    env.reset(seed=0)
    for i in range(2 * shots):
        env.step(ATTACK if i % 2 == 0 else NOOP)
        if env.privileged_state()["kills"]:
            break
    for _ in range(300):
        _, _, term, trunc, info = env.step(FORWARD)
        if term or trunc:
            break
    env.close()
    assert term and not trunc and info["exit_reached"]
    return info


def test_leaving_without_a_kill_pays_nothing_and_is_not_a_win(tmp_path):
    info = shoot_then_leave(tmp_path, CORRIDOR.format(".", "z..z..z."), exit_kill_share=0.75)
    assert info["reward_terms"]["exit"] == 0.0
    assert info["episode_stats"]["exit"] == 0.0 and info["episode_stats"]["left_early"] == 1.0 and info["episode_stats"]["dead"] == 0.0


def test_leaving_pays_in_proportion_up_to_the_share_asked_for(tmp_path):
    grid = CORRIDOR.format("z", "z.......")  # one of the two enemies can be killed
    full = shoot_then_leave(tmp_path, grid, shots=60)
    half = shoot_then_leave(tmp_path, grid, shots=60, exit_kill_share=0.75)
    enough = shoot_then_leave(tmp_path, grid, shots=60, exit_kill_share=0.5)
    assert full["episode_stats"]["kills"] == half["episode_stats"]["kills"] == 1.0
    assert half["reward_terms"]["exit"] == pytest.approx(full["reward_terms"]["exit"] * 0.5 / 0.75)
    assert half["episode_stats"]["exit"] == 0.0 and half["episode_stats"]["left_early"] == 1.0
    assert enough["reward_terms"]["exit"] == pytest.approx(full["reward_terms"]["exit"])
    assert enough["episode_stats"]["exit"] == 1.0 and enough["episode_stats"]["left_early"] == 0.0


def test_a_normal_level_pays_the_exit_whatever_was_killed(tmp_path):
    info = shoot_then_leave(tmp_path, CORRIDOR.format(".", "z..z..z."))
    assert info["reward_terms"]["exit"] > REWARD["exit"]
    assert info["episode_stats"]["exit"] == 1.0 and info["episode_stats"]["left_early"] == 0.0


@pytest.mark.parametrize("tier", [5, 6, 7])
def test_fight_levels_hold_the_bullets_their_kills_need(tier):
    from doomai.maps.generate import FIGHT_SHARE, with_fight_ammo

    for seed in range(40):
        level = generate(tier, seed, 1.0)
        more = with_fight_ammo(level)
        hp = sum(level.grid.count(c) * v for c, v in HP.items())
        assert (50 + 10 * more.grid.count("a")) * 10 >= 1.25 * FIGHT_SHARE * hp
        changed = [(a, b) for a, b in zip(level.grid, more.grid) if a != b]
        assert all(a in ".=" and b == "a" for a, b in changed)
        assert more.grid == with_fight_ammo(level).grid and more.episode_ticks == level.episode_ticks


@pytest.mark.parametrize("tier, ruled", [(5, True), (1, False)])
def test_worker_uses_the_rule_on_gauntlets_only(tmp_path, monkeypatch, tier, ruled):
    from doomai.maps.generate import FIGHT_SHARE
    from doomai.tiers import FIGHT_EXIT

    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            assert kwargs.get("exit_kill_share", 0.0) == (FIGHT_SHARE if ruled else 0.0)
            super().__init__(*args, **dict(kwargs, episode_ticks=40))

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 12 + [("close", None)])
    worker_main(pipe, 0, 1, [1.0] * 7, [float(t == tier) for t in range(1, 8)], 7, str(tmp_path), {"subgoal": 0.05}, 0.0, 0.0, {},
                {"fight_exit_share": 1.0})
    ends = [s for reply in pipe.sent[1:] for _o, _r, done, s, _f in reply if done]
    assert ends and all(s["tier"] == (FIGHT_EXIT if ruled else tier) and s["level_enemies"] > 0 for s in ends)


def test_leaving_early_is_not_counted_as_running_out_of_time():
    from doomai.ppo import tier_summary

    game = {"exit": 0.0, "dead": 0.0, "steps": 100.0, "cap": 1000.0, "keys": 1.0, "terms": {}}
    out = tier_summary([dict(game, left_early=1.0), dict(game, left_early=0.0), dict(game, left_early=0.0, exit=1.0), dict(game, left_early=0.0, dead=1.0)])
    assert out["left_early"] == 0.25 and out["timeout"] == 0.25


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

def test_trainer_runs_saves_and_resumes_with_arenas_and_auto_mix(tmp_path, capsys):
    from doomai.ppo import main

    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "2", "--rollout", "32", "--tiers", "1", "5",
             "--explore-first", "--arena-share", "0.5", "--auto-mix", "--fight-exit-share", "1.0", "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1"]
    main([*flags, "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["update"] == 2 and ck["arena"] == 0.0
    ck["arena"] = 0.6
    torch.save(ck, run / "latest.pt")
    main([*flags, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    assert torch.load(run / "latest.pt", weights_only=False)["arena"] == 0.6
    assert "non-finite" not in capsys.readouterr().out
    assert json.loads((run / "args.json").read_text())["arena_share"] == 0.5
