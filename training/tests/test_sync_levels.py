"""--ramp: a tier grows to full size with few enemies, then gets the rest, and opens once the one before it is at full size."""

import pytest
import torch

from doomai.ppo import main, on_ramp, open_tiers, ramp_step


def games(wins, size, enemies, n=100):
    return [{"exit": float(i < wins), "size": size, "combat": enemies} for i in range(n)]


def step(hist, size, enemies):
    difficulty, combat = [0.0, size], [0.0, enemies]
    change = ramp_step(hist, 1, difficulty, combat, 0.75, 0.1, 100)
    assert difficulty[0] == combat[0] == 0.0  # other tiers stay
    assert (change is None) == ((difficulty[1], combat[1]) == (size, enemies))
    return difficulty[1], combat[1]


def test_a_tier_grows_first_and_then_gets_its_enemies():
    at, seen = (0.0, 0.0), []
    for _ in range(18):
        at = step(games(80, *at), *at)
        seen.append(at)
    assert seen[:3] == [(0.1, 0.1), (0.2, 0.2), (0.3, 0.2)] and seen[9] == (1.0, 0.2) and seen[10] == (1.0, 0.3) and seen[17] == (1.0, 1.0)
    assert step(games(100, 1.0, 1.0), 1.0, 1.0) == (1.0, 1.0)


def test_a_losing_tier_goes_back_the_way_it_came():
    at, seen = (1.0, 0.3), []
    for _ in range(30):
        at = step(games(0, *at), *at)
        seen.append(at)
    assert seen[:4] == [(1.0, 0.25), (1.0, 0.2), (0.95, 0.2), (0.9, 0.2)] and seen[-1] == (0.0, 0.0)
    assert all(on_ramp(*s) == s for s in seen)
    for wins in (15, 75):  # between the two limits nothing moves
        assert step(games(wins, 0.5, 0.2), 0.5, 0.2) == (0.5, 0.2)


def test_only_enough_games_at_the_current_size_and_enemies_count():
    assert step(games(99, 0.3, 0.2, 99), 0.3, 0.2) == (0.3, 0.2)
    assert step(games(100, 0.2, 0.2), 0.3, 0.2) == (0.3, 0.2)  # built before the last raise
    assert step(games(100, 1.0, 0.2), 1.0, 0.3) == (1.0, 0.3)



def test_a_losing_tier_is_never_given_enemies_and_odd_sizes_can_rise():
    assert step(games(0, 1.0, 0.0), 1.0, 0.0) == (0.95, 0.0)  # full size from --init, still without enemies
    assert step(games(100, 0.33, 0.2), 0.333, 0.2) == (0.43, 0.2)  # --start-difficulty 0.333: workers report 0.33

def test_tiers_open_in_order_and_stay_open():
    every = [1, 2, 3, 4, 5, 6, 7]
    assert open_tiers(every, [0.0] * 7, 1.0) == [1] and open_tiers(every, [0.9] + [0.0] * 6, 1.0) == [1]
    assert open_tiers(every, [1.0, 1.0, 0.4, 0, 0, 0, 0], 1.0) == [1, 2, 3]
    assert open_tiers(every, [1.0, 1.0, 0.95, 0.3, 0, 0, 0], 1.0) == [1, 2, 3, 4]  # tier 3 slipped back
    assert open_tiers([5, 1], [1.0, 0, 0, 0, 0, 0, 0], 1.0) == [1, 5]  # the one before it among those practised
    assert open_tiers(every, [0.0] * 7, 0.0) == every


def test_the_first_tiers_start_together_and_the_next_waits_for_all_of_them():
    every = [1, 2, 3, 4, 5, 6, 7]
    assert open_tiers(every, [0.0] * 7, 1.0, 3) == [1, 2, 3]
    assert open_tiers(every, [0.9, 1.0, 1.0, 0, 0, 0, 0], 1.0, 3) == [1, 2, 3]  # the last one is full, the first is not
    assert open_tiers(every, [1.0, 1.0, 1.0, 0, 0, 0, 0], 1.0, 3) == [1, 2, 3, 4]
    assert open_tiers(every, [1.0, 1.0, 0.9, 1.0, 0, 0, 0], 1.0, 3) == [1, 2, 3, 4]
    assert open_tiers(every, [0.95, 1.0, 1.0, 1.0, 0, 0, 0], 1.0, 3, [1, 2, 3, 4, 5]) == [1, 2, 3, 4, 5]  # open stays open
    assert open_tiers([2, 4, 6], [0.0] * 7, 1.0, 2) == [2, 4]


@pytest.mark.parametrize("flags", [["--open-first", "3"], ["--real-after-tier", "5"], ["--ramp", "--open-first", "0"],
                                   ["--ramp", "--tiers", "1", "2", "--real-after-tier", "5"]])
def test_opening_flags_that_cannot_work_are_refused(flags, capsys):
    with pytest.raises(SystemExit):
        main(flags)
    assert "error: --" in capsys.readouterr().err


def test_real_maps_wait_for_their_tier_in_the_trainer(tmp_path, monkeypatch, capsys):
    import doomai.ppo as ppo

    shares = []
    real = ppo.ramp_real
    monkeypatch.setattr(ppo, "ramp_real", lambda *a: shares.append(real(*a)) or shares[-1])
    monkeypatch.setattr(ppo, "settled_games", lambda *a, **k: games(100, 0.9, 0.2))  # a tier at 0.9 is won, the others wait
    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--ramp", "--open-first", "3",
             "--tiers", "1", "2", "3", "4", "5", "6", "7", "--real-after-tier", "5", "--eval-every", "0", "--save-every", "1", "--epochs", "1"]
    main([*flags, "--max-updates", "1"])
    assert "tiers open for practice: [1, 2, 3]\n" in capsys.readouterr().out and set(shares) == {0.0}
    ck = torch.load(run / "latest.pt", weights_only=False)
    ck["difficulty"], ck["combat"] = [1.0, 1.0, 1.0, 0.9, 0, 0, 0], [1.0, 1.0, 1.0, 0.2, 0, 0, 0]  # progress is far past 0.2
    torch.save(ck, run / "latest.pt")
    shares.clear()
    main([*flags, "--max-updates", "2", "--resume", str(run / "latest.pt")])
    out = capsys.readouterr().out
    assert "tiers open for practice: [1, 2, 3, 4]\n" in out and "update 2: tiers open for practice: [1, 2, 3, 4, 5]" in out
    assert shares[0] == 0.0 and shares[-1] > 0.3 and "real maps at" in out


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

    monkeypatch.setattr(ppo, "settled_games", lambda *a, **k: games(100, 0.0, 0.0))
    run = tmp_path / "run"
    main(["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "5",
          "--start-difficulty", "0.4", "--eval-every", "0", "--epochs", "1", "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == [0.4] * 7 and ck["combat"] is None
    assert "no --ramp" in capsys.readouterr().out


def test_the_trainer_opens_tiers_grows_them_and_resumes(tmp_path, monkeypatch, capsys):
    import doomai.ppo as ppo

    monkeypatch.setattr(ppo, "settled_games", lambda *a, **k: games(100, 0.0, 0.0))  # every tier looks won at the start
    run = tmp_path / "run"
    flags = ["--run", str(run), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "1", "5",
             "--ramp", "--eval-every", "0", "--save-every", "1", "--epochs", "1"]
    main([*flags, "--max-updates", "2"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == ck["combat"] == [0.1, 0, 0, 0, 0.1, 0, 0]
    assert ck["games_since"] == 0
    ck["games_played"] = {1: 500}
    assert "tiers open for practice: [1]\n" in capsys.readouterr().out
    ck["difficulty"], ck["combat"] = [1.0, 0, 0, 0, 0.6, 0, 0], [0.5, 0, 0, 0, 0.6, 0, 0]  # size and enemies together, as this rule
    torch.save(ck, run / "latest.pt")
    main([*flags, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["difficulty"] == [1.0, 0, 0, 0, 0.6, 0, 0] and ck["combat"] == [0.5, 0, 0, 0, 0.2, 0, 0]
    assert ck["games_played"][1] >= 500 and ck["games_since"] == 0  # a resume counts on
    del ck["games_played"], ck["games_since"]  # a checkpoint from before the count
    torch.save(ck, run / "old.pt")
    main([*flags, "--max-updates", "4", "--resume", str(run / "old.pt")])
    assert torch.load(run / "latest.pt", weights_only=False)["games_since"] == 3
    out = capsys.readouterr().out
    assert "tiers below full size keep few enemies" in out and "tiers open for practice: [1, 5]" in out
