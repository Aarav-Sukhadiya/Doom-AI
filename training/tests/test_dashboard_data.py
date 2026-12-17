"""The dashboard's Difference tab: the reference run's rows are matched to the current run's updates."""

import json

from doomai import dashboard_data as dd


def _diag(path, updates, exit_rate):
    path.mkdir(parents=True)
    with open(path / "diag.jsonl", "w") as f:
        for u in updates:
            tiers = {str(t): {"games": 100, "exit": exit_rate + u / 1000, "dead": 0.0, "timeout": 1 - exit_rate - u / 1000} for t in range(1, 8)}
            f.write(json.dumps({"update": u, "difficulty": [u / 1000] * 7, "tiers": tiers}) + "\n")


def test_reference_rows_match_by_update(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "RUNS", tmp_path)
    _diag(tmp_path / "ref", [10, 20, 30], 0.5)
    rows = dd.compare_rows("ref", [10, 25, 30, 40])
    assert [r.get("ref_update") for r in rows] == [10, 20, 30, None]  # 25 uses 20 (rows every 10); 40 is past the end
    assert rows[0]["t3_exit"] == 0.51 and rows[2]["t7_level"] == 0.03
    assert "t1_exit" not in rows[3]
    assert [r["update"] for r in dd.compare_rows("missing", [10])] == [10]


def test_current_rows_carry_the_layout_level(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "RUNS", tmp_path)
    _diag(tmp_path / "cur", [10, 20], 0.3)
    rows, _ = dd.diagnostics("cur", [])
    assert rows[-1]["t2_level"] == 0.02 and abs(rows[-1]["t2_timeout"] - 0.68) < 1e-9


def test_levels_carry_layout_and_enemy_level():
    from doomai.dashboard_data import levels

    row = levels({"difficulty": [1.0, 0.3] + [0.0] * 5, "combat": [0.2] + [0.0] * 6})
    assert row["t1_level"] == 1.0 and row["t2_level"] == 0.3 and row["t1_combat"] == 0.2 and row["t7_combat"] == 0.0
    normal = levels({"difficulty": [0.5] * 7, "combat": None})  # no explore-first: normal enemies everywhere
    assert all(normal[f"t{t}_combat"] == 1.0 for t in range(1, 8))
