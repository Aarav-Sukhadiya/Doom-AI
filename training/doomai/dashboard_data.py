"""Collect the current run's results into runs/dashboard/ for the progress dashboard (index.html).

    python -m doomai.dashboard_data --run real2

    python -m doomai.dashboard_data --run 2026-12-17-lstm-lr2.5e-4-no-enemies --compare 2026-12-16-gru-7tiers-no-enemies   # also the Difference tab: 2026-12-17-lstm-lr2.5e-4-no-enemies minus 2026-12-16-gru-7tiers-no-enemies

Writes progress.json (everything the page reads) plus training.csv and spec_scores.csv for a quick look elsewhere.
Every field may be missing early in a run; the page shows a note instead of a chart then.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

from doomai.tiers import FREEDOOM, PACKS, practice_row_now, spec_record_now

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
OUT = RUNS / "dashboard"
LINE = re.compile(r"\[\s*([\d.]+) min\] update (\d+) steps (\d+)\s+(\d+)/s kl ([\d.]+) clip ([\d.]+) ent ([\d.]+) ev ([-\d.]+) \| (.*)")
STALE = ("validation.csv", "shipped.csv", "best_attempts.csv", "spec_latest_maps.csv")  # written by older versions

HEAD_MAX = {"move": math.log(3), "strafe": math.log(3), "turn": math.log(3), "attack": math.log(2), "use": math.log(2), "weapon": math.log(2)}
# Practice tiers in diag.jsonl (doomai.tiers): 1-7 generated, 8 Freedoom, 9 community packs, 10 started near the exit.
# Rows and spec records from before the 7-tier split are read in today's numbers.
TIER_KEYS = ("games", "exit", "dead", "timeout", "dead_at", "cap", "sectors", "kills", "since_progress", "end_stall", "timeout_since_progress",
             "upgrade_rate", "better_pickups", "level_weapons")
REAL_TIERS = ("8", "9", "10")
DIFF_KEYS = ("exit", "dead", "timeout", "games")  # per tier in the Difference tab, plus the layout level  # 10: real maps started near the exit (practice aid, not comparable to 8 and 9)


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def training_lines(run: str) -> list[dict]:
    """One row per progress line of runs/<run>.log, dropping lines that a later resume rewound past."""
    rows = []
    log = RUNS / f"{run}.log"
    if not log.exists():
        return rows
    for line in log.read_text(errors="replace").splitlines():
        resumed = re.match(r"resumed \S+ at update (\d+)", line)
        if resumed:
            rows = [r for r in rows if r["update"] <= int(resumed[1])]
        m = LINE.search(line)
        if m:
            rows.append({"update": int(m[2]), "minutes": float(m[1]), "decisions_per_s": int(m[4]), "kl": float(m[5]), "clip": float(m[6]),
                         "ent": float(m[7]), "ev": float(m[8])})
    return rows


def diag_by_update(run: str) -> dict[int, dict]:
    """Every row of runs/<run>/diag.jsonl (one every 10 updates) by update, in today's tier numbers."""
    path = RUNS / run / "diag.jsonl"
    by_update = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    d = practice_row_now(json.loads(line))
                except json.JSONDecodeError:  # a line being written right now
                    continue
                by_update[d["update"]] = d
    return by_update


def levels(d: dict) -> dict:
    """Layout level (curriculum difficulty, 0-1) and enemy level (0 none, 1 the tier's normal enemies) of each
    generated tier in one diag row. Runs without --ramp (older ones: --explore-first) log no enemy level: they play normal enemies."""
    diff = d.get("difficulty") or []
    combat = d.get("combat")
    out = {f"t{i + 1}_level": v for i, v in enumerate(diff[:7])}
    out.update({f"t{i + 1}_combat": 1.0 if combat is None else v for i, v in enumerate((combat or diff)[:7])})
    return out


def compare_rows(ref: str, updates: list[int]) -> list[dict]:
    """The reference run's per-tier rates at the current run's updates: the row at the same update, or the reference's
    latest row less than 10 updates before it (rows come every 10 updates). None past the reference's last row."""
    by_update = diag_by_update(ref)
    known = sorted(by_update)
    rows = []
    for u in updates:
        before = [k for k in known if k <= u]
        d = by_update[before[-1]] if before and u - before[-1] < 10 else None
        row = {"update": u}
        if d is not None:
            row["ref_update"] = d["update"]
            for t, s in d.get("tiers", {}).items():
                row.update({f"t{t}_{k}": s.get(k) for k in DIFF_KEYS})
            row.update(levels(d))
        rows.append(row)
    return rows


def diagnostics(run: str, train: list[dict], max_rows: int = 400) -> tuple[list[dict], dict]:
    """Rows from runs/<run>/diag.jsonl (one every 10 updates, thinned to max_rows; the newest row is always kept),
    plus the newest row's per-tier detail (reward terms, skill and pack splits)."""
    by_update = diag_by_update(run)
    if not by_update:
        return [], {}
    rows_all = [by_update[u] for u in sorted(by_update)]
    step = max(1, math.ceil(len(rows_all) / max_rows))
    picked = rows_all[::step]
    if rows_all and picked[-1] is not rows_all[-1]:
        picked.append(rows_all[-1])
    speed = sorted((r["update"], r["decisions_per_s"]) for r in train)
    rows = []
    for d in picked:
        ppo = d.get("ppo", {})
        row = {"update": d["update"], "kl": ppo.get("kl"), "clip": ppo.get("clipfrac"), "ev": d.get("ev"), "ent": ppo.get("ent"), "lr": d.get("lr")}
        before = [s for u, s in speed if u <= d["update"]]
        row["decisions_per_s"] = before[-1] if before else None
        row.update({f"rand_{h}": v / HEAD_MAX[h] for h, v in d.get("head_entropy", {}).items() if h in HEAD_MAX})
        move = d.get("action_share", {}).get("move")  # move head: 0 none, 1 MOVE_FORWARD, 2 MOVE_BACKWARD (submission/doomobs.py)
        if move and len(move) == 3:
            row["move_none"], row["move_fwd"], row["move_back"] = move
        row.update(levels(d))
        for t, s in d.get("tiers", {}).items():
            row.update({f"t{t}_{k}": s.get(k) for k in TIER_KEYS})
            for skill, b in (s.get("by_skill") or {}).items():
                k = f"t{t}_s{int(float(skill))}"
                row.update({f"{k}_games": b.get("games"), f"{k}_exit": b.get("exit"), f"{k}_dead": b.get("dead")})
        rows.append(row)
    last = rows_all[-1] if rows_all else {}
    latest = {}
    if last:
        latest = {"update": last["update"], "action_share": last.get("action_share", {}),
                  "tiers": {t: {k: s.get(k) for k in TIER_KEYS + ("terms", "return", "by_skill", "by_pack")} for t, s in last.get("tiers", {}).items()}}
    return rows, latest


def spec_results(run: str) -> tuple[list[dict], list[dict]]:
    """Quick spec test results of every snapshot (all runs, the page filters), and every real map this run played in them."""
    spec, real = [], []
    for f in (RUNS / "spec").glob("*_u*.json"):
        try:
            d = spec_record_now(json.loads(f.read_text()))
        except (json.JSONDecodeError, OSError):
            continue
        s = d.get("summary", {})
        t = s.get("tiers", {})
        maps = d.get("maps", [])
        held = [m for m in maps if m.get("tier") in (FREEDOOM, PACKS)]
        row = {"run": d.get("run"), "update": d.get("update"), "snapshot": d.get("snapshot"), "tested_at": d.get("at", "").replace("T", " ")[:16],
               "quick": d.get("quick"), "total": s.get("total"), "real_exits": sum(bool(m["exit"]) for m in held), "real_maps": len(held)}
        for name, k in [(f"tier{t}", str(t)) for t in range(1, 8)] + [("freedoom", str(FREEDOOM)), ("packs", str(PACKS))]:
            row.update({f"{name}_pts": t.get(k, {}).get("points"), f"{name}_exit": t.get(k, {}).get("exit_rate"),
                        f"{name}_died": t.get(k, {}).get("died"), f"{name}_maps": t.get(k, {}).get("maps")})
        spec.append(row)
        if d.get("run") == run:
            for m in held:
                real.append({"update": d["update"], "map": m["map"], "kind": "Freedoom" if m["tier"] == FREEDOOM else "Community",
                             "result": "Exit" if m["exit"] else "Died" if m["dead"] else "Out of time", "areas": m.get("areas"),
                             "kills": m.get("kills"), "keys": m.get("keys"), "seconds": round(m.get("tics", 0) / 35), "points": round(m["points"]["total"], 1)})
    spec.sort(key=lambda r: (str(r["run"]), r["update"] or 0))
    real.sort(key=lambda r: (r["update"], r["kind"], r["map"]))
    return spec, real


def finite(x):
    """JSON without NaN or Infinity, which the browser's JSON.parse rejects."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="the run now training")
    p.add_argument("--compare", default=None, help="reference run for the Difference tab (this run minus it, at the same update)")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in STALE:
        (OUT / name).unlink(missing_ok=True)
    train = training_lines(args.run)
    write("training.csv", train)
    spec, real = spec_results(args.run)
    write("spec_scores.csv", spec)
    diag_rows, diag_latest = diagnostics(args.run, train)
    try:
        run_args = json.loads((RUNS / args.run / "args.json").read_text())
    except (OSError, json.JSONDecodeError):
        run_args = {}
    progress = {"run": args.run, "training": train, "spec_scores": spec, "real_maps": real, "diag": diag_rows, "diag_latest": diag_latest,
                "snapshot_every": (run_args.get("save_every") or 20) * 10,
                "real_skill_p": run_args.get("real_skill_p"),
                "curriculum": {k: run_args.get(k) for k in ("ramp", "combat_raise_at", "combat_step", "combat_games",
                                                             # runs from before 2027-01-01
                                                             "sync_levels", "explore_first", "explore_raise_at", "raise_at", "hard_share")},
                "compare": {"run": args.compare, "rows": compare_rows(args.compare, [r["update"] for r in diag_rows]),
                            "last_update": max(diag_by_update(args.compare), default=None)} if args.compare else None}
    tmp = OUT / "progress.json.tmp"
    tmp.write_text(json.dumps(finite(progress), allow_nan=False))
    tmp.replace(OUT / "progress.json")
    print(f"training lines {len(train)}, diag rows {len(diag_rows)}, spec tests {len(spec)} ({sum(r['run'] == args.run for r in spec)} this run), real-map games {len(real)}")


if __name__ == "__main__":
    main()
