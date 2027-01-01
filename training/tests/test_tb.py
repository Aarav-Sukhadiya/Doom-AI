"""doomai.tb: diagnostics become TensorBoard charts, resumes included, and event files a trainer wrote stay untouched."""

import json

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from doomai import tb


def _row(update, exit_rate):
    return json.dumps({"update": update, "time": 1000.0 + update, "ppo": {"kl": 0.01}, "ev": float("nan"), "difficulty": [0.5] * 7,
                       "tiers": {"9": {"games": 50, "exit": exit_rate, "terms": {"kill": 2.0}, "by_pack": {"av": {"exit": 1.0}}}}}) + "\n"


def _points(run, tag):
    acc = EventAccumulator(str(run / "tb"))
    acc.Reload()
    return [(e.step, round(e.value, 3)) for e in acc.Scalars(tag)]


def test_feed_follows_a_run_through_a_resume(tmp_path):
    diag = tmp_path / "diag.jsonl"
    diag.write_text(_row(10, 0.1) + _row(20, 0.2) + _row(30, 0.3)[:40])
    (tmp_path / "eval_u500.json").write_text(json.dumps({"summary": {"score": 7.0, "tier1": {"exit": 0.7}}}))
    feed = tb.Feed(tmp_path)
    assert feed.update() == 2  # the half-written row waits
    diag.write_text(_row(10, 0.1) + _row(20, 0.2) + _row(30, 0.3) + _row(20, 0.6))
    assert feed.update() == 2 and feed.update() == 0
    assert _points(tmp_path, "tier9/exit") == [(10, 0.1), (20, 0.6)]
    assert _points(tmp_path, "terms_t9/kill")[0] == (10, 2.0) and _points(tmp_path, "eval/tier1_exit") == [(500, 0.7)]
    assert "ppo/explained_variance" not in tb.scalars(json.loads(_row(10, 0.1)))
    counted = tb.scalars({"games_played": {"1": 500, "8": 7}})
    assert counted["games/total"] == 507 and counted["games/tier8"] == 7
    tb.Feed(tmp_path)  # a restart replaces its own file
    assert len(list((tmp_path / "tb").iterdir())) == 1


def test_validation_shows_the_way_covered_and_keeps_the_two_score_scales_apart(tmp_path):
    f = tmp_path / "eval_u500.json"
    f.write_text(json.dumps({"summary": {"score": 2.3, "score_max": 10, "packs": {"exit": 0.0, "route": 0.2}}}))
    assert tb.eval_scalars(f) == {"eval/score_of_10": 2.3, "eval/packs_exit": 0.0, "eval/packs_route": 0.2}
    f.write_text(json.dumps({"summary": {"score": 14.0, "tier1": {"exit": 1.0}}}))
    assert tb.eval_scalars(f) == {"eval/score": 14.0, "eval/tier1_exit": 1.0}


def test_runs_with_their_own_event_files_are_left_alone(tmp_path):
    assert tb.needs_feed(tmp_path)
    tb.Feed(tmp_path)
    assert tb.needs_feed(tmp_path)
    (tmp_path / "tb" / "events.out.tfevents.1.host.2.0").write_bytes(b"")
    assert not tb.needs_feed(tmp_path)
