"""Switches in line of sight as an input (config switches) and the reward for facing and pressing the exit switch."""

import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import vizdoom

from doomai.envs.shaped import ShapedDoomEnv
from doomai.envs import switches
from doomai.envs.exithint import ExitHint
from doomai.envs.switches import DOOM_EXITS, DOOM_SWITCHES, facing, switch_lines
from doomai.maps.generate import generate
from doomai.maps.grid import write_grid_wad
from doomai.ppo import reward_options
from doomnet import DoomNet, observe, stack, to_tensors
from doomobs import NUM_SWITCHES, SWITCH_FEATURES
from landmarks import LandmarkTracker

NOOP = np.zeros(9, np.int8)
ROOM = "#######\n#.....#\n#.....X\n#.P...#\n#.....#\n#######"
REWARD = {"switch_face": 1.0, "switch_press": 1.0}


def act(**on):
    a = NOOP.copy()
    for k, v in on.items():
        a[{"fwd": 0, "back": 1, "left": 4, "right": 5, "use": 7}[k]] = v
    return a


def game(tmp_path, grid, angle=0, reward=REWARD, **kwargs):
    return ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad", player_angle=angle)), "MAP01", episode_ticks=2100, reward=reward, **kwargs)


def follow(obs, held):
    """Turn to the first switch and walk up to it; press when the input says USE works."""
    _, _, sin, cos, ready, _, _ = obs["switches"][0]
    if ready:
        return act(use=int(not held))
    turn = {} if cos > 0.98 else {"left": 1} if sin > 0 else {"right": 1}
    return act(fwd=int(cos > 0.9), **turn)


def test_line_types_match_the_engines_own_table():
    text = zipfile.ZipFile(Path(vizdoom.__file__).parent / "vizdoom.pk3").read("xlat/base.txt").decode("latin1")
    rows = re.findall(r"^\s*(\d+)\s*=\s*([A-Z|]+),\s*(\w+)\s*\(\s*(\w*)", text, re.M)
    use = {int(n): (name, arg) for n, trigger, name, arg in rows if "USE" in trigger.split("|") and int(n) < 272}
    switches = {n for n, (name, arg) in use.items() if not name.startswith("Light_") and not (name.startswith("Door_") and arg == "0")}
    assert DOOM_SWITCHES == switches
    assert DOOM_EXITS == {n for n, (name, _) in use.items() if name.startswith("Exit_")}


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_following_the_input_leaves_the_level_and_pays_once(tmp_path, angle):
    env = game(tmp_path, ROOM, angle)
    obs, _ = env.reset(seed=0)
    assert obs["switches"].shape == (NUM_SWITCHES, SWITCH_FEATURES) and obs["switches"][0, 0] == 1 and not obs["switches"][1:].any()
    held, face, start = False, 0.0, facing(obs["switches"])
    for _ in range(150):
        a = follow(obs, held)
        held = bool(a[7])
        before = facing(obs["switches"])
        obs, _, term, trunc, info = env.step(a)
        face += info["reward_terms"].get("switch_face", 0.0)
        if term or trunc:
            break
    env.close()
    assert info["exit_reached"] and info["reward_terms"]["switch_press"] == 1.0
    assert before > 0.8 and face == pytest.approx(before - start, abs=1e-6)


def test_generated_switch_levels_end_by_the_input(tmp_path):
    """Tier 1 levels whose switch is in sight from the start: real switch faces, whatever wall they are on."""
    done = seen = 0
    for seed in range(900000, 900060):
        level = generate(1, seed, difficulty=0.0, combat=0.0)
        if level.exit_kind != "switch":
            continue
        env = ShapedDoomEnv(str(write_grid_wad(level.grid, tmp_path / f"{seed}.wad", player_angle=level.player_angle, looks=level.looks)), "MAP01", episode_ticks=level.episode_ticks)
        obs, _ = env.reset(seed=0)
        if obs["switches"][0, 5]:
            seen += 1
            held = False
            for _ in range(200):
                a = follow(obs, held) if obs["switches"][0, 0] else act(fwd=1)
                held = bool(a[7])
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            done += info["exit_reached"]
        env.close()
    assert seen >= 5 and done == seen


def test_walls_hide_a_switch(tmp_path):
    env = game(tmp_path, "#########\n#P..#...X\n#...#...#\n#...#...#\n#.......#\n#########")
    obs, _ = env.reset(seed=0)
    env.close()
    assert not obs["switches"].any() and facing(obs["switches"]) == 0


def test_turning_to_and_fro_earns_nothing(tmp_path):
    env = game(tmp_path, ROOM)
    obs, _ = env.reset(seed=0)
    first, total = facing(obs["switches"]), 0.0
    for k in range(60):
        obs, _, _, _, info = env.step(act(left=1) if k // 15 % 2 == 0 else act(right=1))
        total += info["reward_terms"]["switch_face"]
    env.close()
    assert total == pytest.approx(facing(obs["switches"]) - first, abs=1e-6) and abs(total) <= 1


def test_a_gate_switch_is_marked_once_pressed_and_pays_no_exit_reward(tmp_path):
    env = game(tmp_path, "########\n#P.....#\n#......S\n#......#\n####G###\n#......#\n#.....E#\n########")
    obs, _ = env.reset(seed=0)
    assert obs["switches"][0, 0] == 1 and obs["switches"][0, 5] == 0
    held = False
    for _ in range(150):
        a = follow(obs, held)
        held = bool(a[7])
        obs, _, term, trunc, info = env.step(a)
        assert info["reward_terms"]["switch_face"] == 0 and not (term or trunc)
        if held:
            break
    assert obs["switches"][0, 6] == 1
    heights = env.privileged_state()["sector_ceiling"].sum()
    for _ in range(10):
        env.step(NOOP)
    assert env.privileged_state()["sector_ceiling"].sum() > heights  # the gate really opens
    obs, _ = env.reset(seed=0)
    env.close()
    assert obs["switches"][0, 6] == 0


def test_freedoom_maps_have_their_exit_switches():
    wad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
    found = {m for m in range(1, 29) if any(r[4] for r in switch_lines(wad, f"MAP{m:02d}"))}
    assert found == {m for m in range(1, 29) if any(line[3] in (11, 51) for line in ExitHint(wad, f"MAP{m:02d}").lines)}
    assert len(found) == 10  # the others end at a line to walk over


def test_the_game_wrapper_loads_without_the_submission_folder():
    """As the dashboard does."""
    assert (switches.NUM_SWITCHES, switches.SWITCH_FEATURES) == (NUM_SWITCHES, SWITCH_FEATURES)
    repo = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", "import doomai.envs.shaped"], check=True, env={"PYTHONPATH": str(repo / "training")})


def test_reward_flag_and_default():
    off = argparse.Namespace(subgoal=0.05, exit_hint=0.0, shot_hit=0.0, shot_miss=0.0, turn_flip=0.0, switch_reward=0.0, timeout_penalty=0.0, map_reward=0.0, hint_switches=False)
    assert reward_options(off) == {"subgoal": 0.05, "exit_hint": 0.0}
    assert reward_options(argparse.Namespace(**{**vars(off), "switch_reward": 1.0})) == {"subgoal": 0.05, "exit_hint": 0.0, "switch_face": 1.0, "switch_press": 1.0}


def test_new_branch_changes_nothing_until_trained(tmp_path):
    env = game(tmp_path, ROOM)
    obs, _ = env.reset(seed=0)
    env.close()
    assert "switches" not in observe(obs, LandmarkTracker(), None)
    plain = {k: v for k, v in obs.items() if k != "switches"}
    assert not observe(plain, LandmarkTracker(switches=True), None)["switches"].any()
    torch.manual_seed(0)
    old, new = DoomNet().eval(), DoomNet.from_config({"switches": True}).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("switch_") for k in missing)
    x = to_tensors(stack([observe(obs, LandmarkTracker.from_config({"switches": True}), None)]), "cpu")
    run = lambda net, x: net(x, torch.zeros(1, 9), net.initial_state(1), torch.ones(1))[0]
    with torch.no_grad():
        assert torch.equal(run(old, x), run(new, x))
        torch.nn.init.normal_(new.switch_out.weight, std=0.5)
        torch.nn.init.normal_(new.switch_out.bias)
        assert not torch.allclose(run(old, x), run(new, x))
        assert torch.equal(run(old, x), run(new, dict(x, switches=torch.zeros_like(x["switches"]))))


def test_trainer_adds_the_input_to_an_old_run_and_the_agent_gets_it_too(tmp_path):
    from doomai.evaluate import _load_agent
    from doomai.ppo import main

    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "--eval-every", "0",
             "--save-every", "1", "--epochs", "1", "--max-updates", "1"]
    main(["--run", str(tmp_path / "old"), *flags])
    main(["--run", str(tmp_path / "new"), *flags, "--switches", "--switch-reward", "1", "--init", str(tmp_path / "old" / "latest.pt")])
    assert json.loads((tmp_path / "new" / "config.json").read_text())["switches"] is True
    agent = _load_agent(str(tmp_path / "new" / "model.pt"), greedy=True)
    seen = {}
    encode = agent.net.encode
    agent.net.encode = lambda x, prev: seen.update(x) or encode(x, prev)
    env = game(tmp_path, ROOM)
    obs, _ = env.reset(seed=0)
    env.close()
    agent.act(obs)
    assert np.array_equal(seen["switches"][0].numpy(), obs["switches"]) and seen["switches"].any()
