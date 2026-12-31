"""Sampling temperature: the agent can pick its likelier actions more often when it plays; training is not affected."""

import json
import sys

import numpy as np
import pytest
import torch

from doom_env import make_env
from doomai.evaluate import _load_agent
from doomai.maps.grid import write_grid_wad

from doomnet import HEAD_SIZES, DoomNet, sample, split_logits

LOGITS = torch.tensor([[0.0, 1.0, 2.0, 0.5, 0.0, -0.5, 1.0, 0.0, 0.3, 0.0, 1.0, 0.4, 0.0, 0.0, -1e9]])
assert LOGITS.shape[1] == sum(HEAD_SIZES)


def weights_file(tmp_path, **config):
    torch.manual_seed(3)
    net = DoomNet()
    torch.nn.init.orthogonal_(net.policy.weight, 1.0)  # a fresh policy is flat: give it clear preferences
    torch.save(net.state_dict(), tmp_path / "model.pt")
    (tmp_path / "config.json").write_text(json.dumps({"hidden": 256, **config}))
    return str(tmp_path / "model.pt")


def actions(agent, wad, steps=40):
    env = make_env(wad, "MAP01", episode_ticks=2000)
    obs, _ = env.reset(seed=0)
    agent.reset()
    torch.manual_seed(5)
    out = []
    for _ in range(steps):
        out.append(agent.act(obs))
        obs, _, term, trunc, _ = env.step(out[-1])
        if term or trunc:
            break
    env.close()
    return np.array(out)


def test_temperature_one_draws_exactly_the_same_actions_as_before():
    torch.manual_seed(1)
    plain = sample(LOGITS.expand(500, -1))
    torch.manual_seed(1)
    assert torch.equal(plain, sample(LOGITS.expand(500, -1), temperature=1.0))


@pytest.mark.parametrize("temperature", [0.35, 2.0])
def test_actions_are_drawn_from_the_sharpened_or_flattened_policy(temperature):
    n = 40_000
    torch.manual_seed(0)
    drawn = sample(LOGITS.expand(n, -1), temperature=temperature)
    for head, part in enumerate(split_logits(LOGITS)):
        want = torch.softmax(part[0] / temperature, -1)
        got = torch.bincount(drawn[:, head], minlength=part.shape[1]) / n
        assert torch.allclose(got, want, atol=0.012)
    assert (drawn[:, -1] == 0).all()  # a blocked action stays blocked


def test_the_agent_plays_at_the_temperature_in_its_config(tmp_path):
    wad = str(write_grid_wad("#########\n#P......#\n#.......#\n#.......#\n#########", tmp_path / "m.wad"))
    cold = weights_file(tmp_path, temperature=1e-6)
    greedy = actions(_load_agent(cold, greedy=True), wad)
    assert np.array_equal(actions(_load_agent(cold, greedy=False), wad), greedy)
    normal = weights_file(tmp_path)
    assert not np.array_equal(actions(_load_agent(normal, greedy=False), wad), greedy)


def test_the_test_scripts_can_override_the_temperature_of_a_run(tmp_path):
    path = weights_file(tmp_path)
    assert _load_agent(path, False).temperature == 1.0
    assert _load_agent(path, False, temperature=0.35).temperature == 0.35
    path = weights_file(tmp_path, temperature=0.5)
    assert _load_agent(path, False).temperature == 0.5


def test_packaging_writes_the_temperature_into_the_shipped_config(tmp_path, monkeypatch):
    import doomai.package as package

    (tmp_path / "runs" / "r").mkdir(parents=True)
    weights_file(tmp_path / "runs" / "r")
    monkeypatch.setattr(package, "REPO", tmp_path)
    shipped = lambda: json.loads((tmp_path / "submission" / "weights" / "config.json").read_text())  # noqa: E731
    monkeypatch.setattr(sys, "argv", ["package", "--run", "r", "--temperature", "0.35"])
    package.main()
    assert shipped()["temperature"] == 0.35
    monkeypatch.setattr(sys, "argv", ["package", "--run", "r"])
    package.main()
    assert "temperature" not in shipped()  # as before: the agent then uses 1.0


@pytest.mark.parametrize("bad", [0, -0.5])
def test_a_config_without_a_usable_temperature_is_refused(tmp_path, bad):
    """Dividing by it would pick action 0 for ever (0) or the blocked actions (below 0), without any error."""
    with pytest.raises(ValueError, match="temperature"):
        _load_agent(weights_file(tmp_path, temperature=bad), False)


@pytest.mark.parametrize("script", ["evaluate", "package", "spec_test"])
def test_the_scripts_refuse_a_temperature_of_zero(script, tmp_path, monkeypatch, capsys):
    import importlib

    module = importlib.import_module(f"doomai.{script}")
    need = {"evaluate": [], "package": ["--run", "r"], "spec_test": ["--weights", "x.pt", "--out-dir", str(tmp_path)]}[script]
    monkeypatch.setattr(sys, "argv", [script, *need, "--temperature", "0"])
    with pytest.raises(SystemExit):
        module.main()
    assert "--temperature must be above 0" in capsys.readouterr().err


def test_a_spec_test_at_another_temperature_cannot_replace_the_normal_result(monkeypatch, capsys):
    from doomai import spec_test

    ran = []
    monkeypatch.setattr(spec_test, "run_one", lambda *args, **kwargs: ran.append(args))
    monkeypatch.setattr(sys, "argv", ["spec_test", "--weights", "runs/x/model_u1.pt", "--temperature", "0.35"])
    with pytest.raises(SystemExit):
        spec_test.main()
    assert not ran and "its own --out-dir" in capsys.readouterr().err


def test_the_final_pick_never_takes_another_temperatures_result_for_the_normal_one(tmp_path, monkeypatch):
    """final_pick reuses a result file it finds under the snapshot's name."""
    from pathlib import Path

    from doomai import spec_test

    pool = type("Pool", (), {"__init__": lambda s, n: None, "__enter__": lambda s: s, "__exit__": lambda s, *e: False, "map": lambda s, f, jobs, chunksize=1: []})
    monkeypatch.setattr(spec_test.mp, "get_context", lambda kind: type("Context", (), {"Pool": pool}))
    monkeypatch.setattr(spec_test, "summarise", lambda results: {"total": 0})
    snapshot = Path("runs/r/model_u5.pt")
    normal = spec_test.run_one(snapshot, 1, 1, tmp_path, quick=True)
    before = normal.read_text()
    other = spec_test.run_one(snapshot, 1, 1, tmp_path, quick=True, temperature=0.35)
    assert normal.name == "r_u5.json" and other != normal and normal.read_text() == before
