"""--ramp: one level per tier raises its layout size and its enemies together."""

import pytest
import torch

from doomai.ppo import main, sync_step


def games(wins, level, n=100):
    return [{"exit": float(i < wins), "combat": level} for i in range(n)]


def step(hist, level):
    difficulty, combat = [0.0, level], [0.0, level]
    change = sync_step(hist, 1, difficulty, combat, 0.75, 0.1, 100)
    assert difficulty == combat and combat[0] == 0.0  # always together, and other tiers stay
    assert (change is None) == (combat[1] == level)
    return combat[1]


def test_size_and_enemies_move_together():
    assert step(games(76, 0.0), 0.0) == 0.1
    assert step(games(76, 0.6), 0.6) == 0.7
    assert step(games(75, 0.3), 0.3) == 0.3  # has to be above 75%
    assert step(games(15, 0.3), 0.3) == 0.3
    assert step(games(14, 0.3), 0.3) == 0.25
    assert step(games(100, 1.0), 1.0) == 1.0 and step(games(0, 0.0), 0.0) == 0.0


def test_only_enough_games_at_the_current_level_count():
    assert step(games(99, 0.3, 99), 0.3) == 0.3
    assert step(games(100, 0.2), 0.3) == 0.3


def test_ten_raises_take_a_tier_from_empty_and_small_to_full():
    level = 0.0
    for k in range(1, 11):
        level = step(games(80, level), level)
        assert level == round(k / 10, 2)


REMOVED = ["--explore-first", "--sync-levels", "--teleport", "--no-tensorboard", "--pipe-obs", "--no-cuda-graphs", "--raise-at=0.6",
           "--explore-raise-at=0.8", "--tier-weights=1", "--hard-share=0", "--shipped-score=1"]


@pytest.mark.parametrize("flag", REMOVED)
def test_removed_flags_are_refused_not_ignored(flag, capsys):
    """An old run's flags must stop the trainer, not quietly train something else."""
    with pytest.raises(SystemExit):
        main([flag])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_without_ramp_levels_stay_where_they_start(tmp_path, monkeypatch, capsys):
    import doomai.ppo as ppo

    monkeypatch.setattr(ppo, "settled_games", lambda *a, **k: games(100, 0.0))
    run = tmp_path / "run"
    main(["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "5",
          "--start-difficulty", "0.4", "--eval-every", "0", "--epochs", "1", "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == [0.4] * 7 and ck["combat"] is None
    assert "no --ramp" in capsys.readouterr().out


def test_the_trainer_raises_both_and_resumes_in_sync(tmp_path, monkeypatch, capsys):
    import doomai.ppo as ppo

    monkeypatch.setattr(ppo, "settled_games", lambda *a, **k: games(100, 0.0))  # every tier looks won at level 0
    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "5",
             "--ramp", "--eval-every", "0", "--save-every", "1", "--epochs", "1"]
    main([*flags, "--max-updates", "2"])
    want = [0.1, 0, 0, 0, 0.1, 0, 0]
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == ck["combat"] == want
    ck["difficulty"] = [1.0] * 7  # as in a checkpoint trained size first
    torch.save(ck, run / "latest.pt")
    main([*flags, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == ck["combat"] == want
    assert "both set to the lower of the two" in capsys.readouterr().out
