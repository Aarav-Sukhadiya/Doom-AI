"""The exact kind of each visible enemy as an input (config enemy_kind): the coarse types cannot tell a chaingunner
from a zombieman, a cacodemon from an imp or a lost soul from a demon."""

import json

import numpy as np
import pytest
import torch

import doomobs
from doom_env import spaces as S
from doom_env.sensors import classify
from doomai.envs.shaped import ShapedDoomEnv
from doomai.maps.grid import write_grid_wad
from doomnet import DoomNet, observe, stack, to_tensors
from landmarks import LandmarkTracker

NOOP = np.zeros(9, np.int8)
MIXED = "##############\n#P...z...k...#\n#......l.....#\n#...c.....i..#\n#....a.......#\n##############"


@pytest.fixture
def env(tmp_path):
    env = ShapedDoomEnv(str(write_grid_wad(MIXED, tmp_path / "m.wad")), "MAP01", episode_ticks=2000)
    yield env
    env.close()


def visible(obs):
    e = obs["visible_entities"]
    return [(int(t), name) for t, m, name in zip(e["entity_type"], e["mask"], obs["enemy_name"]) if m]


def test_every_visible_enemy_gets_its_own_name(env):
    obs, _ = env.reset(seed=0)
    seen = set()
    for _ in range(12):
        assert len(obs["enemy_name"]) == S.MAX_ENTITIES
        st = env.privileged_state()
        heading = np.radians(st["angle"])
        monsters = [o for o in env._game.get_state().objects if o.category == "Monster"]
        for row, (kind, name) in enumerate(visible(obs)):
            if kind not in (1, 2, 3):
                assert name == ""
                continue
            assert S.ENTITY_TYPES[kind] == classify(name, "Monster")
            dist, sin, cos = obs["visible_entities"]["features"][row][:3]
            at = st["x"] + 1024 * dist * np.cos(heading + np.arctan2(sin, cos)), st["y"] + 1024 * dist * np.sin(heading + np.arctan2(sin, cos))
            assert min(monsters, key=lambda o: np.hypot(o.position_x - at[0], o.position_y - at[1])).name == name
            seen.add(name)
        obs, _, term, trunc, _ = env.step(NOOP)
        if term or trunc:
            break
    assert seen >= {"Zombieman", "Cacodemon", "LostSoul", "ChaingunGuy"}


def test_observe_adds_kinds_only_when_asked(env):
    obs, _ = env.reset(seed=0)
    assert "enemy_kind" not in observe(obs, LandmarkTracker(), None)
    tracker = LandmarkTracker.from_config({"enemy_kind": True})
    kinds = observe(obs, tracker, None)["enemy_kind"]
    assert kinds.shape == (S.MAX_ENTITIES,) and kinds.dtype == np.int64
    names = [doomobs.ENEMY_KINDS[k - 1] if k else "" for k in kinds]
    assert names == list(obs["enemy_name"]) and any(names)
    plain = {k: v for k, v in obs.items() if k != "enemy_name"}  # the plain game wrapper does not know the names
    assert not observe(plain, LandmarkTracker.from_config({"enemy_kind": True}), None)["enemy_kind"].any()


def test_new_branch_changes_nothing_until_trained_and_then_tells_kinds_apart(env):
    obs, _ = env.reset(seed=0)
    torch.manual_seed(0)
    old, new = DoomNet().eval(), DoomNet.from_config({"enemy_kind": True}).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("kind_") for k in missing)
    tracker = LandmarkTracker.from_config({"enemy_kind": True})
    x = to_tensors(stack([observe(obs, tracker, None)]), "cpu")
    other = dict(x, enemy_kind=torch.where(x["enemy_kind"] > 0, x["enemy_kind"] % len(doomobs.ENEMY_KINDS) + 1, 0))
    nobody = dict(x, enemy_kind=torch.zeros_like(x["enemy_kind"]))
    run = lambda net, x: net(x, torch.zeros(1, 9), net.initial_state(1), torch.ones(1))[0]
    with torch.no_grad():
        assert torch.equal(run(old, x), run(new, x))
        torch.nn.init.normal_(new.kind_out.weight, std=0.5)
        assert not torch.allclose(run(new, x), run(new, other))
        assert torch.equal(run(old, x), run(new, nobody))


def test_trainer_adds_the_input_to_an_old_run_and_the_agent_gets_it_too(tmp_path, env):
    from doomai.evaluate import _load_agent
    from doomai.ppo import main

    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "--eval-every", "0",
             "--save-every", "1", "--no-tensorboard", "--epochs", "1", "--max-updates", "1"]
    main(["--run", str(tmp_path / "old"), *flags])
    main(["--run", str(tmp_path / "new"), *flags, "--enemy-kind", "--init", str(tmp_path / "old" / "latest.pt")])
    assert json.loads((tmp_path / "new" / "config.json").read_text())["enemy_kind"] is True
    agent = _load_agent(str(tmp_path / "new" / "model.pt"), greedy=True)
    seen = {}
    encode = agent.net.encode
    agent.net.encode = lambda x, prev: seen.update(x) or encode(x, prev)
    obs, _ = env.reset(seed=0)
    agent.act(obs)
    assert np.array_equal(seen["enemy_kind"][0].numpy(), observe(obs, LandmarkTracker(enemy_kind=True), None)["enemy_kind"])
    assert seen["enemy_kind"].any()
