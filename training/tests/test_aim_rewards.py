"""Optional rewards for shots that hit, shots that miss and turning back and forth (all 0 unless asked for)."""

import argparse

import numpy as np
import pytest

from doom_env import spaces as S
from doomai.envs.shaped import ShapedDoomEnv
from doomai.maps.grid import write_grid_wad

NOOP = np.zeros(9, np.int8)
BULLETS = S.VITALS_INDEX["ammo_bullets"]
ON = {"shot_hit": 0.05, "shot_miss": -0.02, "turn_flip": -0.02}


def press(*buttons):
    a = NOOP.copy()
    a[list(buttons)] = 1
    return a


LEFT, RIGHT, FIRE = press(4), press(5), press(6)


def shoot(tmp_path, grid, reward, angle=0, steps=80):
    """Tap fire; one row (shots fired, damage dealt, hit term, miss term) per decision, and the end-of-game stats."""
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad", player_angle=angle)), episode_ticks=4 * steps, reward=reward)
    obs, _ = env.reset(seed=0)
    rows, ammo = [], obs["vitals"][BULLETS]
    for i in range(steps):
        obs, _, term, trunc, info = env.step(FIRE if i % 2 == 0 else NOOP)
        t = info["reward_terms"]
        rows.append((ammo - obs["vitals"][BULLETS], t["damage_dealt"] / 0.005, t["shot_hit"], t["shot_miss"]))
        ammo = obs["vitals"][BULLETS]
        if term or trunc:
            break
    env.close()
    return np.array(rows), info["episode_stats"]


def test_a_shot_that_hits_pays_and_one_that_misses_costs(tmp_path):
    rows, stats = shoot(tmp_path, "###########\n#P.......d#\n###########", ON)
    fired, hurt = rows[:, 0] > 0, rows[:, 1] > 0
    assert (fired & hurt).any() and (rows[fired & hurt, 2] == 0.05).all() and (rows[fired & hurt, 3] == 0).all()
    assert (rows[fired & ~hurt, 3] == -0.02).all() and (rows[fired & ~hurt, 2] == 0).all()
    assert (rows[~fired, 2:] == 0).all()
    assert stats["shots"] == fired.sum() and stats["shots_hit"] == (fired & hurt).sum()


def test_shooting_at_a_wall_is_all_misses(tmp_path):
    rows, stats = shoot(tmp_path, "######\n#P...#\n######", ON, steps=40)
    fired = rows[:, 0] > 0
    assert fired.sum() >= 3 and rows[:, 3].sum() == pytest.approx(-0.02 * fired.sum()) and stats["shots_hit"] == 0


def test_a_rocket_still_in_the_air_is_not_a_miss(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#" * 24 + "\n#P" + "." * 21 + "#\n" + "#" * 24, tmp_path / "m.wad")), episode_ticks=2000, reward=ON)
    env.reset(seed=0)
    for command in ("give RocketLauncher", "give RocketAmmo 20", "use RocketLauncher"):
        env._game.send_game_command(command)
    rockets, first, missed = S.VITALS_INDEX["ammo_rockets"], None, 0.0
    for i in range(60):
        obs, _, _, _, info = env.step(FIRE if i > 12 else NOOP)
        if i == 12:
            first = obs["vitals"][rockets]
            assert obs["vitals"][S.VITALS_INDEX["selected_weapon"]] == 5
        missed += info["reward_terms"]["shot_miss"]
    env.close()
    assert obs["vitals"][rockets] < first and missed == 0.0


def test_only_turning_straight_back_costs(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad("#####\n#P..#\n#####", tmp_path / "m.wad")), episode_ticks=400, reward=ON)
    env.reset(seed=0)
    costs = [env.step(a)[4]["reward_terms"]["turn_flip"] for a in (LEFT, RIGHT, RIGHT, NOOP, LEFT, LEFT, RIGHT)]
    assert costs == [0, -0.02, 0, 0, 0, 0, -0.02]
    env.reset(seed=1)
    assert env.step(LEFT)[4]["reward_terms"]["turn_flip"] == 0  # the last game's turn does not count
    env.close()


def test_everything_is_free_unless_asked_for(tmp_path):
    rows, stats = shoot(tmp_path, "######\n#P...#\n######", None, steps=30)
    assert (rows[:, 2:] == 0).all() and stats["shots"] > 0


def test_trainer_flags_become_rewards_and_penalties():
    from doomai.ppo import reward_options

    off = argparse.Namespace(subgoal=0.05, exit_hint=0.0, shot_hit=0.0, shot_miss=0.0, turn_flip=0.0, switch_reward=0.0, timeout_penalty=0.0, map_reward=0.0, hint_switches=False)
    assert reward_options(off) == {"subgoal": 0.05, "exit_hint": 0.0}
    on = argparse.Namespace(**{**vars(off), "shot_hit": 0.05, "shot_miss": 0.02, "turn_flip": 0.02})
    assert reward_options(on) == {"subgoal": 0.05, "exit_hint": 0.0, "shot_hit": 0.05, "shot_miss": -0.02, "turn_flip": -0.02}
    assert reward_options(argparse.Namespace(**{**vars(off), "hint_switches": True}))["hint_switches"] == 1.0


def refused(monkeypatch, capsys, tmp_path, *flags):
    """What the trainer says when it turns these flags down. Its game workers are replaced by an error, so if the check is ever
    missing the test fails at once instead of starting a real run."""
    import doomai.ppo as ppo

    def start(*args, **kwargs):
        raise AssertionError("the trainer went ahead and started")

    monkeypatch.setattr(ppo, "Workers", start)
    with pytest.raises(SystemExit):
        ppo.main(["--run", str(tmp_path / "run"), "--device", "cpu", "--max-updates", "1", *flags])
    return capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--shot-hit", "--shot-miss", "--turn-flip", "--timeout-penalty", "--map-reward"])
def test_the_trainer_refuses_a_negative_amount(monkeypatch, capsys, tmp_path, flag):
    """Penalties are given as positive numbers: a minus sign would quietly pay for missing."""
    assert "take positive numbers" in refused(monkeypatch, capsys, tmp_path, flag, "-0.02")


def test_the_learner_gets_them_in_the_reward_itself(tmp_path):
    """The same buttons with and without the options: the difference is three reversals and every wasted shot."""
    path = str(write_grid_wad("######\n#P...#\n######", tmp_path / "m.wad"))
    plan = [LEFT, RIGHT, LEFT, RIGHT] + [FIRE, NOOP] * 15
    totals = []
    for reward in (None, ON):
        env = ShapedDoomEnv(path, episode_ticks=400, reward=reward)
        obs, _ = env.reset(seed=0)
        start, total = obs["vitals"][BULLETS], 0.0
        for action in plan:
            obs, r, _, _, _ = env.step(action)
            total += r
        env.close()
        totals.append(total)
    shots = start - obs["vitals"][BULLETS]
    assert shots >= 3 and totals[1] - totals[0] == pytest.approx(-0.02 * 3 - 0.02 * shots)
