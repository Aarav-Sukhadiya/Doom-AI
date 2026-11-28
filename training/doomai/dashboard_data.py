"""Collect training results into CSV files for the progress dashboard (runs/dashboard/*.csv).

    python -m doomai.dashboard_data --run main18
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
OUT = RUNS / "dashboard"
LINE = re.compile(r"\[\s*([\d.]+) min\] update (\d+) steps (\d+)\s+(\d+)/s kl ([\d.]+) clip ([\d.]+) ent ([\d.]+) ev ([-\d.]+) \| (.*)")


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        if not rows:
            f.write("")
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def shipped() -> list[dict]:
    log = subprocess.run(["git", "log", "--reverse", "--format=%cI|%s"], cwd=REPO, capture_output=True, text=True).stdout
    rows = []
    for line in log.splitlines():
        at, msg = line.split("|", 1)
        m = re.match(r"Auto-ship (\w+) update (\d+): validation score ([\d.]+)", msg)
        if m:
            rows.append({"shipped_at": at[:16].replace("T", " "), "snapshot": f"{m[1]}/model_u{m[2]}", "validation_score": float(m[3])})
    return rows


HEAD_MAX = {"move": math.log(3), "strafe": math.log(3), "turn": math.log(3), "attack": math.log(2), "use": math.log(2), "weapon": math.log(2)}
TIER_KEYS = ("exit", "dead", "timeout", "dead_at", "steps", "skill", "pad_exit_rate", "switch_exit_rate", "mechanics_exit_rate", "dead_dry", "dead_fist", "dead_no_key",
             "kills", "level_enemies", "min_health", "sectors", "keys")


def diagnostics(run: str, max_rows: int = 400) -> tuple[list[dict], dict]:
    """Rows for the dashboard from runs/<run>/diag.jsonl (one every 10 updates; thinned to max_rows),
    kept only from the last resume onward per update, plus the newest row in full."""
    path = RUNS / run / "diag.jsonl"
    if not path.exists():
        return [], {}
    by_update = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            by_update[d["update"]] = d
    rows_all = [by_update[u] for u in sorted(by_update)]
    step = max(1, len(rows_all) // max_rows)
    rows = []
    for d in rows_all[::step] + ([rows_all[-1]] if rows_all and (len(rows_all) - 1) % step else []):
        trunk = d["branch_scale"].get("trunk") or 1.0
        row = {"update": d["update"], "kl": d["ppo"].get("kl"), "clip": d["ppo"].get("clipfrac"), "ev": d.get("ev"), "lr": d.get("lr"),
               "ent": d["ppo"].get("ent")}
        row.update({f"rand_{h}": d["head_entropy"][h] / m for h, m in HEAD_MAX.items() if h in d["head_entropy"]})
        row.update({f"mem_{k}": v / trunk for k, v in d["branch_scale"].items() if k != "trunk"})
        for t, s in d["tiers"].items():
            row.update({f"t{t}_{k}": s.get(k) for k in TIER_KEYS})
        rows.append(row)
    latest = rows_all[-1] if rows_all else {}
    if latest:
        latest = {"update": latest["update"], "tiers": {t: {k: s.get(k) for k in TIER_KEYS + ("terms", "games", "by_pack", "by_skill")} for t, s in latest["tiers"].items()},
                  "action_share": latest["action_share"], "grad_norm": latest["grad_norm"],
                  "branch_scale": latest["branch_scale"], "head_entropy": latest["head_entropy"]}
    return rows, latest


def real_map_results(run: str) -> list[dict]:
    """Every real map (Freedoom and community packs) in every spec test of this run, oldest first."""
    rows = []
    for f in sorted((RUNS / "spec").glob(f"{run}_u*.json"), key=lambda f: int(f.stem.split("_u")[1])):
        d = json.loads(f.read_text())
        for m in d["maps"]:
            if m["tier"] in (9, 10):
                rows.append({"update": d["update"], "map": m["map"], "kind": "Freedoom" if m["tier"] == 9 else "Community",
                             "result": "Exit" if m["exit"] else "Died" if m["dead"] else "Out of time", "areas": m["areas"],
                             "kills": m["kills"], "keys": m["keys"], "seconds": round(m["tics"] / 35), "points": round(m["points"]["total"], 1)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="the run now training")
    args = p.parse_args()
    ships = shipped()
    write("shipped.csv", ships)
    current = ships[-1]["snapshot"] if ships else ""

    def trained(f):
        d = json.loads(f.read_text())
        model = RUNS / d["run"] / f"model_u{d['update']}.pt"
        return model.stat().st_mtime if model.exists() else 0.0

    spec = []
    for f in sorted((RUNS / "spec").glob("*.json"), key=trained):
        d = json.loads(f.read_text())
        s, t = d["summary"], d["summary"]["tiers"]
        spec.append({
            "snapshot": d["snapshot"], "tested_at": d["at"].replace("T", " ")[:16], "total": s["total"],
            "exit_pts": s["categories"]["exit"], "progression_pts": s["categories"]["progression"],
            "exploration_pts": s["categories"]["exploration"], "combat_pts": s["categories"]["combat"],
            **{f"tier{k}_pts": t[str(k)]["points"] for k in (1, 2, 3, 4)},
            **{f"tier{k}_exit": t[str(k)]["exit_rate"] for k in (1, 2, 3, 4)},
            **{f"tier{k}_died": t[str(k)]["died"] for k in (1, 2, 3, 4)},
            "mech_exit": t.get("7", {}).get("exit_rate"), "mech_died": t.get("7", {}).get("died"),
            "freedoom_exit": t["9"].get("exit_rate"),
            "packs_exit": t.get("10", {}).get("exit_rate"), "packs_areas": t.get("10", {}).get("areas"), "packs_died": t.get("10", {}).get("died"),
            "packs_kills": t.get("10", {}).get("kills"),
            "complex_pts": t.get("8", {}).get("points"), "complex_exit": t.get("8", {}).get("exit_rate"),
            "complex_died": t.get("8", {}).get("died"), "complex_keys": t.get("8", {}).get("keys"),
            "freedoom_areas": t["9"]["areas"], "freedoom_died": t["9"]["died"],
            "agent_stopped": s["agent_stopped"], "worst_act_ms": s["worst_act_ms"], "compute_share": s["compute_share"],
            "is_shipped": d["snapshot"] == current,
        })
    write("spec_scores.csv", spec)

    if spec:
        latest = max((RUNS / "spec").glob("*.json"), key=trained)
        d = json.loads(latest.read_text())
        write("spec_latest_maps.csv", [{
            "snapshot": d["snapshot"], "map": m["map"], "tier": "Freedoom" if m["tier"] == 9 else "Community maps" if m["tier"] == 10 else "Tier 4 complex" if m["tier"] == 8 else "Tier 3 lifts, switches, teleporters" if m["tier"] == 7 else f"Tier {m['tier']}",
            "result": "Exit" if m["exit"] else "Died" if m["dead"] else "Out of time", "points": round(m["points"]["total"], 1),
            "kills": m["kills"], "keys": m["keys"], "doors": m["doors"] + m["locked"], "areas": m["areas"],
            "seconds": round(m["tics"] / 35), "worst_act_ms": m["worst_act_ms"],
        } for m in d["maps"]])

    val = []
    for f in sorted(RUNS.glob("main*/eval_u*.json"), key=lambda f: f.stat().st_mtime):
        if not re.fullmatch(r"eval_u\d+", f.stem):
            continue
        s = json.loads(f.read_text())["summary"]
        run, upd = f.parent.name, int(f.stem.split("_u")[1])
        if not run[4:].isdigit() or int(run[4:]) < 9:
            continue
        val.append({"snapshot": f"{run}/model_u{upd}", "run": run, "update": upd, "validation_score": s["score"],
                    **{f"tier{k}_exit": s[f"tier{k}"]["exit"] for k in (1, 2, 3, 4) if f"tier{k}" in s}})
    write("validation.csv", val)

    train = []
    log = RUNS / f"{args.run}.log"
    if log.exists():
        for line in log.read_text().splitlines():
            resumed = re.match(r"resumed \S+ at update (\d+)", line)
            if resumed:
                train = [r for r in train if r["update"] <= int(resumed[1])]
            m = LINE.search(line)
            if not m:
                continue
            row = {"run": args.run, "update": int(m[2]), "minutes": float(m[1]), "decisions_per_s": int(m[4]), "kl": float(m[5]), "clip": float(m[6]), "randomness": float(m[7])}
            for t, ex in re.findall(r"t(\d):exit=([\d.]+)", m[9]):
                row[f"tier{t}_exit"] = float(ex)
            cx = re.search(r"t4c:exit=([\d.]+)/keys=([\d.]+)/dead=([\d.]+)", m[9])
            row["complex_exit"], row["complex_keys"], row["complex_died"] = (float(cx[1]), float(cx[2]), float(cx[3])) if cx else (None, None, None)
            fd = re.search(r"freedoom:exit=[\d.]+/areas=(\d+)", m[9])
            row["freedoom_areas"] = int(fd[1]) if fd else None
            if all(f"tier{k}_exit" in row for k in (1, 2, 3, 4)):
                train.append(row)
    write("training.csv", train)

    best = []
    for f in sorted((RUNS / "best_attempts").glob("*/best.json")):
        b = json.loads(f.read_text())
        s = b["stats"]
        best.append({"map": b["map"], "best_score": b["score"], "result": "Exit" if s["exit"] else "Died" if s["dead"] else "Out of time",
                     "snapshot": b["snapshot"], "stored_at": b["stored_at"].replace("T", " ")[:16], "kills": s["kills"], "keys": s["keys"]})
    write("best_attempts.csv", best)
    diag_rows, diag_latest = diagnostics(args.run)
    progress = {name: list(csv.DictReader(open(OUT / f"{name}.csv"))) if (OUT / f"{name}.csv").stat().st_size else []
                for name in ("spec_scores", "spec_latest_maps", "validation", "training", "best_attempts", "shipped")}
    for rows in progress.values():
        for row in rows:
            for k, v in row.items():
                if v in ("True", "False"):
                    row[k] = v == "True"
                elif v == "":
                    row[k] = None
                else:
                    try:
                        row[k] = float(v) if any(c in v for c in ".e") else int(v)
                    except ValueError:
                        pass
    progress["diag"] = diag_rows
    progress["diag_latest"] = diag_latest
    progress["run"] = args.run
    progress["real_maps"] = real_map_results(args.run)
    (OUT / "progress.json").write_text(json.dumps(progress))
    print(f"spec {len(spec)}, validation {len(val)}, training {len(train)}, best {len(best)}, shipped {len(ships)}")


if __name__ == "__main__":
    main()
