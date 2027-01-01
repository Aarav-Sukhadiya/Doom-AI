"""The dashboard's numbers: resumes, thinning, small samples, and what its server will and will not hand out."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from doomai import dashboard as dd


def _run(root, name, updates, games=100, tiers=7):
    (root / name).mkdir(parents=True, exist_ok=True)
    with open(root / name / "diag.jsonl", "a") as f:
        for u in updates:
            stats = {str(t): {"games": games, "exit": 0.5, "dead": 0.25, "timeout": 0.25} for t in range(1, tiers + 1)}
            f.write(json.dumps({"update": u, "difficulty": [0.3] * tiers, "combat": [0.2] * tiers, "ppo": {"kl": 0.01}, "ev": float("nan"), "tiers": stats}) + "\n")


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "RUNS", tmp_path)
    return tmp_path


def test_a_resume_replaces_the_rows_it_rewound(runs):
    _run(runs, "a", [10, 20, 30, 40])
    _run(runs, "a", [20, 30], games=7)
    d = dd.run_data("a")
    assert d["updates"] == [10, 20, 30] and d["update"] == 30
    assert d["kinds"]["3"]["trend"]["exit"] == [0.5, None, None]  # 7 games are too few for a rate
    assert d["kinds"]["3"]["now"]["games"] == 7 and d["kinds"]["3"]["size"][-1] == 0.3 and d["kinds"]["3"]["enemies"][-1] == 0.2


def test_long_runs_are_thinned_but_keep_the_newest_row(runs):
    _run(runs, "a", range(10, 10 * (2 * dd.MAX_ROWS + 2), 10))
    d = dd.run_data("a")
    assert len(d["updates"]) <= dd.MAX_ROWS and d["updates"][-1] == d["update"] == 10 * (2 * dd.MAX_ROWS + 1)


def test_runs_from_before_the_split_use_todays_tiers(runs):
    _run(runs, "old", [10], tiers=4)
    (runs / "old" / "eval_u500.json").write_text(json.dumps({"summary": {"score": 1.0, "tier4": {"exit": 0.4, "dead": 0.1, "n": 20}}}))
    d = dd.run_data("old")
    assert sorted(d["kinds"]) == ["1", "2", "3", "5"] and list(d["validations"][0]["kinds"]) == ["5"]


def test_validations_carry_the_scale_and_the_way_covered(runs):
    _run(runs, "a", [10])
    (runs / "a" / "eval_u500.json").write_text(json.dumps({"summary": {"score": 2.3, "score_noise": 0.3, "score_max": 10, "packs": {"exit": 0.0, "dead": 0.8, "route": 0.2, "n": 28}}}))
    v = dd.run_data("a")["validations"][0]
    assert v["max"] == 10 and v["kinds"][str(dd.PACKS)] == {"exit": 0.0, "dead": 0.8, "route": 0.2, "n": 28}


def test_games_played_are_counted_or_estimated(runs):
    _run(runs, "a", [10])
    assert dd.run_data("a")["played"] is None  # an old run without its levels
    (runs / "a" / "levels").mkdir()
    for name in ("w0_e0_390.wad", "w0_e1_416.wad", "w1_e0_316.wad", "w1_e0_thin.wad"):
        (runs / "a" / "levels" / name).touch()
    (runs / "a" / "args.json").write_text(json.dumps({"envs_per_worker": 8}))
    assert dd.run_data("a")["played"] == {"total": 1400, "by": None, "since": 0, "about": True}  # 2 x (400 + 300)
    (runs / "a" / "args.json").write_text(json.dumps({"envs_per_worker": 8, "resume": "latest.pt"}))
    assert dd.run_data("a")["played"] is None
    with open(runs / "a" / "diag.jsonl", "a") as f:
        f.write(json.dumps({"update": 20, "ppo": {}, "tiers": {}, "games_played": {"1": 12345, "8": 7}, "games_since": 15}) + "\n")
    assert dd.run_data("a")["played"] == {"total": 12352, "by": {"1": 12345, "8": 7}, "since": 15, "about": False}


def test_practice_mix_covers_only_the_latest_updates():
    def row(update, since=0, **games):
        return {"update": update, "games_since": since, "games_played": {k[1:]: n for k, n in games.items()}}

    rows = [row(10, t1=500), row(100, t1=900), row(110, t1=910), row(200, t1=960, t8=40)]
    assert dd.practice_mix(rows) == {"by": {"1": 0.6, "8": 0.4}, "games": 100, "updates": 100}
    assert dd.practice_mix(rows[:1]) == {"by": {"1": 1.0}, "games": 500, "updates": 10}  # a young run: all of it
    assert dd.practice_mix([*rows, row(310, since=250, t1=30, t8=10)]) == {"by": {"1": 0.75, "8": 0.25}, "games": 40, "updates": 60}
    assert dd.practice_mix([{"update": 10}]) is None


def test_reward_rules_follow_the_runs_flags(runs):
    args = {"subgoal": 0.05, "exit_hint": 0.25, "shot_miss": 0.01, "pool_share": 0.15, "pool_exit_hint": 0.05}
    rules = dd.reward_rules(args)
    assert (rules["subgoal"], rules["exit_hint"], rules["shot_miss"], rules["pool_exit_hint"]) == (0.05, 0.25, -0.01, 0.05)
    assert rules["exit"] == dd.REWARD["exit"] and dd.reward_rules({})["pool_exit_hint"] is None
    page = dd.PAGE.read_text()
    extras = {"exit_health_bonus", "exit_time_bonus", "subgoal_exit_boost", "new_cell_exit_boost", "need_boost"}
    hidden = {"new_cell_decay", "new_seen_decay", "death_early", "hint_switches"}  # described in words, always 0, and not a payment
    for term in set(dd.REWARD) - hidden:  # a new reward term must be explained on the page
        assert (f"r.{term}" if term in extras else f'["{term}", ') in page, term


def test_server_only_serves_known_runs(runs):
    _run(runs, "a", [10])
    server = ThreadingHTTPServer(("127.0.0.1", 0), dd.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert json.load(urllib.request.urlopen(base + "/api/runs")) == ["a"]
        assert json.load(urllib.request.urlopen(base + "/api/run?name=a"))["learner"]["ev"] == [None]  # NaN is not JSON
        assert b"Every kind of level" in urllib.request.urlopen(base + "/").read()
        for bad in ("/api/run?name=..%2F..", "/api/run", "/args.json"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(base + bad)
    finally:
        server.shutdown()
        server.server_close()
