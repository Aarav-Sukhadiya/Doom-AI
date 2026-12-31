"""--priv-critic: during training the value estimate also sees the true state of the game (the way to the next goal,
enemies left, time used). The policy never does, and none of it is saved with the weights that play."""

import json
from collections import deque

import numpy as np
import pytest
import torch

import doomai.envs.shaped as shaped
from doomai.envs.shaped import ShapedDoomEnv
from doomai.evaluate import _load_agent
from doomai.maps.grid import write_grid_wad
from doomai.worker import worker_main

from doomnet import DoomNet

NOOP = np.zeros(9, np.int8)
FORWARD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
ATTACK = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0], np.int8)


def game(tmp_path, grid, angle=0, **kwargs):
    env = ShapedDoomEnv(str(write_grid_wad(grid, tmp_path / "m.wad", player_angle=angle)), episode_ticks=2000, **{"reward": {"subgoal": 0.05}, "subgoal_grid": grid, **kwargs})
    env.reset(seed=0)
    return env


def truth(env):
    out = env.true_state()
    assert out.shape == (len(shaped.TRUTH),) and out.dtype == np.float32 and np.isfinite(out).all()
    return dict(zip(shaped.TRUTH, out.tolist()))


# ---- what it sees ----

def test_it_sees_the_next_goal_and_the_walk_to_it(tmp_path):
    env = game(tmp_path, "############\n#P.r..R...E#\n############")
    first = truth(env)
    assert (first["route"], first["want_key"], first["want_lock"], first["want_exit"]) == (1, 1, 0, 0)
    assert first["distance"] == pytest.approx(2 / 50) and first["stages_left"] == pytest.approx(2 / 6)
    assert first["ahead_forward"] == pytest.approx(1, abs=0.01) and first["ahead_right"] == pytest.approx(0, abs=0.01)
    assert first["health"] == 1 and first["time_used"] < 0.01 and first["enemies_left"] == 0
    for _ in range(40):
        env.step(FORWARD)
    then = truth(env)
    env.close()
    assert (then["want_key"], then["want_lock"], then["stages_left"]) == (0, 1, pytest.approx(1 / 6))
    assert then["time_used"] == pytest.approx(160 / 2000, abs=0.005) and then["explored"] > first["explored"]


def test_directions_are_the_players_own_and_follow_the_way_round_a_wall(tmp_path):
    grid = "#######\n#P#..E#\n#.#.###\n#...###\n#######"
    env = game(tmp_path, grid, angle=0)  # facing east; the way starts south, the exit lies straight ahead
    t = truth(env)
    env.close()
    assert t["want_exit"] == 1 and t["distance"] == pytest.approx(8 / 50)
    assert t["goal_forward"] == pytest.approx(1, abs=0.01) and abs(t["goal_right"]) < 0.01
    assert t["ahead_right"] > 0.8 and 0 < t["ahead_forward"] < 0.6


def test_it_counts_the_enemies_left(tmp_path):
    env = game(tmp_path, "#########\n#P.....z#\n####.####\n####.####\n####z####\n#########")
    before = truth(env)["enemies_left"]
    for i in range(200):
        env.step(ATTACK if i % 2 == 0 else NOOP)
        if env.privileged_state()["kills"]:
            break
    after = truth(env)["enemies_left"]
    env.close()
    assert before == pytest.approx(0.2) and after == pytest.approx(0.1)


def test_without_a_known_route_the_route_part_is_zero(tmp_path):
    env = game(tmp_path, "######\n#P..z#\n######", subgoal_grid=None, clear_to_win=True)
    t = truth(env)
    env.close()
    assert all(t[k] == 0 for k in shaped.TRUTH if k not in ("explored", "time_used", "health", "enemies_left"))
    assert t["enemies_left"] == pytest.approx(0.1)


def test_the_way_leads_through_teleporters(tmp_path):
    env = game(tmp_path, "#########\n#P.T##tE#\n#########")
    t = truth(env)
    env.close()
    # Two cells to the pad, one jump, one cell to the exit; three cells ahead is where the teleporter lets out.
    assert t["want_exit"] == 1 and t["distance"] == pytest.approx(4 / 50) and t["ahead_forward"] == pytest.approx(1, abs=0.01)


def test_a_gates_remote_switch_is_the_first_goal(tmp_path):
    env = game(tmp_path, "##########\n#P...G..E#\n##S#######\n##########")
    t = truth(env)
    env.close()
    assert (t["want_lock"], t["want_key"], t["want_exit"]) == (1, 0, 0) and t["distance"] == pytest.approx(2 / 50)
    assert t["goal_right"] == pytest.approx(2**-0.5, abs=0.01)  # one cell ahead and one to the right


def test_on_a_real_map_it_knows_the_distance_to_the_exit_but_no_route():
    import vizdoom
    from pathlib import Path

    env = ShapedDoomEnv(str(Path(vizdoom.__file__).parent / "freedoom2.wad"), "MAP01", auto_ticks=True, reward={"subgoal": 0.05, "exit_hint": 0.25})
    env.reset(seed=0)
    t, monsters = truth(env), sum(o.category == "Monster" for o in env._game.get_state().objects)
    env.close()
    assert t["want_exit"] == 1 and 0.2 < t["distance"] < 4 and t["route"] == 0 and t["ahead_forward"] == t["goal_right"] == 0
    assert monsters > 0 and t["enemies_left"] == pytest.approx(min(3, monsters / 10))


# ---- the network ----

def inputs(L=5, N=3):
    from doomobs import IMG_SHAPE, MAX_ENTITIES, NUM_ENTITY_FEATURES, NUM_HIT_TYPES, NUM_RAYS, NUM_VITALS

    x = {"image": torch.randint(0, 255, (L, N, *IMG_SHAPE), dtype=torch.uint8), "rays": torch.rand(L, N, 1 + NUM_HIT_TYPES, NUM_RAYS),
         "ent_feat": torch.rand(L, N, MAX_ENTITIES, NUM_ENTITY_FEATURES), "ent_type": torch.zeros(L, N, MAX_ENTITIES, dtype=torch.long),
         "ent_mask": torch.zeros(L, N, MAX_ENTITIES), "vitals": torch.rand(L, N, NUM_VITALS), "truth": torch.rand(L, N, len(shaped.TRUTH))}
    return x, torch.zeros(L, N, 9), torch.ones(L, N), torch.zeros(L, N)


def pair(rnn="gru"):
    from doomai.critic import TruthCriticNet

    torch.manual_seed(1)
    plain = DoomNet(rnn=rnn)
    net = TruthCriticNet.from_config({"rnn": rnn})
    missing, unexpected = net.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("critic_") for k in missing)
    return plain, net


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_switching_it_on_changes_nothing_at_first(rnn):
    plain, net = pair(rnn)
    x, prev, allowed, dones = inputs()
    want, got = plain.forward_sequence(x, prev, plain.initial_state(3), allowed, dones), net.forward_sequence(x, prev, net.initial_state(3), allowed, dones)
    assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])


def test_its_error_trains_the_critic_and_leaves_the_policy_alone():
    _, net = pair()
    x, prev, allowed, dones = inputs()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    target = 5 * x["truth"][..., 0].reshape(-1)
    errors = []
    for _ in range(60):
        _, value = net.forward_sequence(x, prev, net.initial_state(3), allowed, dones)
        errors.append((value - target).pow(2).mean())
        opt.zero_grad(set_to_none=True)
        errors[-1].backward()
        opt.step()
    assert errors[-1] < 0.2 * errors[0]
    changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("critic_") for k in changed)


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_only_the_value_sees_the_truth_and_steps_match_sequences(rnn):
    _, net = pair(rnn)
    torch.nn.init.normal_(net.critic_out.weight)
    x, prev, allowed, dones = inputs()
    logits, value = net.forward_sequence(x, prev, net.initial_state(3), allowed, dones)
    other = net.forward_sequence({**x, "truth": x["truth"] + 1}, prev, net.initial_state(3), allowed, dones)
    assert torch.equal(logits, other[0]) and not torch.allclose(value, other[1])
    h, steps = net.initial_state(3), []
    for t in range(5):
        _, v, h = net({k: a[t] for k, a in x.items()}, prev[t], h, allowed[t])
        steps.append(v)
    assert torch.allclose(torch.cat(steps), value, atol=1e-4)


def test_a_wild_critic_error_does_not_shrink_the_policys_step():
    from doomai.ppo import clip_gradients

    steps = []
    for critic_grad in (0.0, 1e6):
        _, net = pair()
        for name, p in net.named_parameters():
            p.grad = torch.full_like(p, critic_grad if name.startswith("critic_") else 1.0)
        clip_gradients(net, 0.5)
        steps.append(net.policy.weight.grad.clone())
        critic = torch.cat([p.grad.flatten() for n, p in net.named_parameters() if n.startswith("critic_")]).norm()
        assert critic <= 0.5 * 1.001  # the critic's own step is limited too
    assert torch.equal(*steps) and steps[0].abs().max() > 0


@pytest.mark.parametrize("broken", ["critic_out.weight", "policy.weight"])
def test_a_broken_gradient_anywhere_is_noticed(broken):
    from doomai.ppo import clip_gradients

    _, net = pair()
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    dict(net.named_parameters())[broken].grad.view(-1)[0] = float("inf")
    assert not torch.isfinite(clip_gradients(net, 0.5))


def test_without_the_critic_gradients_are_clipped_as_before():
    from doomai.ppo import clip_gradients

    nets = [DoomNet(), DoomNet()]
    for net in nets:
        torch.manual_seed(2)
        for p in net.parameters():
            p.grad = torch.randn_like(p)
    want, got = torch.nn.utils.clip_grad_norm_(nets[0].parameters(), 0.5), clip_gradients(nets[1], 0.5)
    assert torch.equal(want, got) and all(torch.equal(a.grad, b.grad) for a, b in zip(nets[0].parameters(), nets[1].parameters()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_the_fast_gpu_path_gives_the_critics_values():
    """The rollout replays a recorded graph; the critic's inputs and later weight updates must reach it."""
    from doomai.ppo import Decide

    _, net = pair()
    net = net.cuda().eval()
    decide = Decide(net, graphs=True)
    with torch.no_grad():
        for k in range(3):
            x, prev, allowed, _ = inputs(1, 4)
            x, prev, allowed = {n: v[0].cuda() for n, v in x.items()}, prev[0].cuda(), allowed[0].cuda()
            net.critic_out.weight.normal_()  # in place, as the optimizer updates it
            h = net.initial_state(4, "cuda")
            _, _, value, _ = decide(x, prev, h, allowed)
            assert decide.graphs, "graph capture failed"
            assert torch.allclose(value, net(x, prev, h, allowed)[1], atol=1e-4)


# ---- the workers ----

class Pipe:
    def __init__(self, commands):
        self.commands, self.sent = deque(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.popleft()

    def send(self, msg):
        self.sent.append(msg)


@pytest.mark.parametrize("on", [True, False])
def test_workers_send_it_with_every_observation_only_when_asked(tmp_path, monkeypatch, on):
    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **dict(kwargs, episode_ticks=40))

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 12 + [("close", None)])
    worker_main(pipe, 0, 1, [0.0] * 7, [0, 0, 1.0, 0, 0, 0, 0], 7, str(tmp_path), {"subgoal": 0.05}, 0.0, 0.0, {}, {"truth": True} if on else {})
    rows = [row for reply in pipe.sent[1:] for row in reply]
    seen = pipe.sent[0] + [r[0] for r in rows] + [r[4] for r in rows if r[4] is not None]
    assert any(r[4] is not None for r in rows) and all(("truth" in o) == on for o in seen)
    if on:
        clock = shaped.TRUTH.index("time_used")
        assert all(r[4]["truth"][clock] == 1 for r in rows if r[4] is not None)  # the observation the tick cap cut off
        assert all(r[0]["truth"][clock] < 0.2 for r in rows if r[2])  # the first one of the next game


# ---- the whole trainer with every option from this change ----

def test_trainer_runs_saves_playable_weights_and_resumes(tmp_path, capsys):
    from doomai.ppo import main

    run = tmp_path / "run"
    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "2", "--rollout", "32", "--tiers", "2", "5", "--subgoal", "0.05",
             "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1"]
    new = ["--priv-critic", "--scatter-share", "0.5", "--shot-hit", "0.05", "--shot-miss", "0.02", "--turn-flip", "0.02"]
    main(["--run", str(run), *flags, *new, "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["critic"] and all(k.startswith("critic_") for k in ck["critic"]) and not any(k.startswith("critic_") for k in ck["model"])
    for name in ("model.pt", "latest.pt"):  # the agent loads weights with strict=True
        assert np.asarray(_load_agent(str(run / name), False).prev_action).shape == (9,)
    main(["--run", str(run), *flags, *new, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    assert torch.load(run / "latest.pt", weights_only=False)["update"] == 3
    assert ck["critic"]["critic_out.weight"].abs().max() > 0  # it learned something
    assert "non-finite" not in capsys.readouterr().out
    assert json.loads((run / "args.json").read_text())["priv_critic"] is True


def test_an_older_run_can_switch_it_on_and_keep_its_adam_state(tmp_path, capsys):
    from doomai.ppo import main

    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--subgoal", "0.05",
             "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1", "--max-updates", "1"]
    main(["--run", str(tmp_path / "old"), *flags])
    assert not torch.load(tmp_path / "old" / "latest.pt", weights_only=False).get("critic")
    capsys.readouterr()
    main(["--run", str(tmp_path / "new"), *flags, "--priv-critic", "--init", str(tmp_path / "old" / "latest.pt")])
    out = capsys.readouterr().out
    assert "kept the checkpoint's Adam moments" in out and "starting Adam fresh" not in out


def refused(monkeypatch, capsys, tmp_path, *flags):
    """What the trainer says when it turns these flags down. Its game workers are replaced by an error, so if the check is ever
    missing the test fails at once instead of starting a real run."""
    import doomai.ppo as ppo

    def start(*args, **kwargs):
        raise AssertionError("the trainer went ahead and started")

    monkeypatch.setattr(ppo, "Workers", start)
    with pytest.raises(SystemExit):
        ppo.main(["--run", str(tmp_path / "run"), "--device", "cpu", "--no-tensorboard", "--max-updates", "1", *flags])
    return capsys.readouterr().err


def test_it_needs_the_route_that_subgoals_compute(monkeypatch, capsys, tmp_path):
    assert "--priv-critic needs --subgoal above 0" in refused(monkeypatch, capsys, tmp_path, "--priv-critic")


def test_switching_it_off_again_keeps_adam_too(tmp_path, capsys):
    from doomai.ppo import main

    # One game, one 32-decision chunk, one epoch: exactly one Adam step per run.
    flags = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--subgoal", "0.05",
             "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1", "--max-updates", "1"]
    main(["--run", str(tmp_path / "on"), *flags, "--priv-critic"])
    capsys.readouterr()
    main(["--run", str(tmp_path / "off"), *flags, "--init", str(tmp_path / "on" / "latest.pt")])
    out = capsys.readouterr().out
    assert "starting Adam fresh" not in out and "kept the checkpoint's Adam moments" in out
    off = torch.load(tmp_path / "off" / "latest.pt", weights_only=False)
    assert not off["critic"] and {int(v["step"]) for v in off["optimizer"]["state"].values()} == {2}


@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
def test_a_resumed_run_can_switch_it_on_or_off_and_loses_nothing(tmp_path, capsys, before, after):
    """--init would restart the enemy and arena levels at 0; --resume keeps the whole curriculum."""
    from doomai.ppo import main

    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--subgoal", "0.05",
             "--explore-first", "--arena-share", "0.5", "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1"]
    main([*flags, *(["--priv-critic"] if before else []), "--max-updates", "1"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    ck.update(combat=[0.7] * 7, arena=0.6, difficulty=[1.0] * 7)
    torch.save(ck, run / "latest.pt")
    capsys.readouterr()
    main([*flags, *(["--priv-critic"] if after else []), "--max-updates", "2", "--resume", str(run / "latest.pt")])
    now = torch.load(run / "latest.pt", weights_only=False)
    assert bool(now["critic"]) == after and now["update"] == 2 and now["steps"] == 64
    assert now["combat"] == [0.7] * 7 and now["arena"] == 0.6 and now["difficulty"] == [1.0] * 7
    playing = len(list(DoomNet().parameters()))
    steps = {k: int(v["step"]) for k, v in now["optimizer"]["state"].items()}
    assert {v for k, v in steps.items() if k < playing} == {2} and {v for k, v in steps.items() if k >= playing} == ({1} if after else set())
    assert "starting Adam fresh" not in capsys.readouterr().out


def test_a_checkpoint_from_another_network_is_still_refused(tmp_path):
    from doomai.ppo import main

    flags = ["--run", str(tmp_path / "run"), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--subgoal", "0.05",
             "--eval-every", "0", "--save-every", "1", "--no-tensorboard", "--epochs", "1"]
    main([*flags, "--max-updates", "1"])
    with pytest.raises(RuntimeError, match="crumb_"):  # --crumbs was not on: its branch would start untrained without a word
        main([*flags, "--priv-critic", "--crumbs", "--max-updates", "2", "--resume", str(tmp_path / "run" / "latest.pt")])


def test_trainer_runs_with_the_critic_on_an_lstm_and_through_pipes(tmp_path, capsys):
    from doomai.ppo import main

    main(["--run", str(tmp_path / "run"), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--subgoal", "0.05",
          "--eval-every", "0", "--no-tensorboard", "--epochs", "1", "--max-updates", "2", "--priv-critic", "--lstm", "--pipe-obs"])
    out = capsys.readouterr().out
    assert "done: 2 updates" in out and "non-finite" not in out and "died" not in out
