"""Read a run's diagnostics and say where games are lost and whether the learner is still moving.

    python -m doomai.diagnose --run main21            # report from runs/main21/diag.jsonl and its spec tests
    python -m doomai.diagnose --run main21 --rows 8   # more history

Sources: runs/<run>/diag.jsonl (written by ppo.py every 10 updates: per-tier outcomes and causes over the
last 100 games, reward terms, per-head randomness, gradient and branch sizes) and runs/spec/<run>_u*.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from doomai.tiers import practice_row_now, spec_record_now

REPO = Path(__file__).resolve().parents[2]
TIER = {"1": "t1 combat", "2": "t2 rooms", "3": "t3 keycard", "4": "t4 two keys", "5": "t5 gauntlet", "6": "t6 bigger", "7": "t7 complex",
        "8": "freedoom", "9": "community", "10": "real near exit", "16": "arena", "17": "fight to exit", "18": "scattered rooms"}  # doomai.tiers
MAX_ENT = {"move": np.log(3), "strafe": np.log(3), "turn": np.log(3), "attack": np.log(2), "use": np.log(2), "weapon": np.log(2)}


def pct(v) -> str:
    return "  -" if v is None else f"{100 * v:3.0f}%"


def outcomes(rows: list[dict], keep: int) -> None:
    print("\nHow practice games end (last 100 games per tier, at each logged update)")
    print(f"{'tier':12s} {'update':>6s}  exit  dead  time | pad  switch | died: dry  fist nokey at  | timeout: keys idle | kills/enemies  hp_min  dry_steps")
    for t in TIER:
        for d in rows[-keep:]:
            s = d["tiers"].get(t)
            if not s:
                continue
            print(f"{TIER[t]:12s} {d['update']:6d}  {pct(s['exit'])} {pct(s['dead'])} {pct(s['timeout'])} | {pct(s.get('pad_exit_rate'))} {pct(s.get('switch_exit_rate'))}  |      {pct(s.get('dead_dry'))} {pct(s.get('dead_fist'))} {pct(s.get('dead_no_key'))} {pct(s.get('dead_at'))} |"
                  f"    {s.get('timeout_keys', 0):4.1f} {s.get('timeout_since_progress', 0):4.0f} |   {s['kills']:4.1f}/{s.get('level_enemies', 0):4.1f}     {s.get('min_health', 0):5.0f}  {s.get('dry_steps', 0):6.0f}")


def terms(rows: list[dict]) -> None:
    d = rows[-1]
    print(f"\nReward per game by term (update {d['update']}): where the agent's incentive actually comes from")
    keys = sorted({k for s in d["tiers"].values() for k in s.get("terms", {})})
    tiers = [t for t in TIER if t in d["tiers"]]
    print(f"{'term':16s}" + "".join(f"{TIER[t]:>12s}" for t in tiers))
    for k in keys:
        vals = [d["tiers"][t]["terms"].get(k, 0.0) for t in tiers]
        if max(abs(v) for v in vals) >= 0.05:
            print(f"{k:16s}" + "".join(f"{v:12.2f}" for v in vals))


def learner(rows: list[dict], keep: int) -> None:
    print("\nLearner (KL band 0.005-0.03; randomness as a share of each head's maximum)")
    heads = list(MAX_ENT)
    print(f"{'update':>6s} {'lr':>8s} {'kl':>7s} {'clip':>5s} {'ev':>5s} " + " ".join(f"{h:>7s}" for h in heads))
    for d in rows[-keep:]:
        he = d["head_entropy"]
        print(f"{d['update']:6d} {d['lr']:8.1e} {d['ppo'].get('kl', 0):7.4f} {d['ppo'].get('clipfrac', 0):5.2f} {d['ev'] or 0:5.2f} "
              + " ".join(f"{100 * he[h] / MAX_ENT[h]:6.1f}%" for h in heads))
    d = rows[-1]
    print("\nAction shares now:", {h: d["action_share"][h] for h in heads})
    trunk = d["branch_scale"].get("trunk", 1.0)
    print("Memory branch size next to the trunk (near 0 = memory unused):",
          {k: round(v / trunk, 3) for k, v in d["branch_scale"].items() if k != "trunk"})
    g = d["grad_norm"]
    top = sorted(g.items(), key=lambda kv: -kv[1])
    print("Gradient norm by part (largest first):", {k: round(v, 4) for k, v in top})


def spec(run: str) -> None:
    files = sorted((REPO / "runs" / "spec").glob(f"{run}_u*.json"), key=lambda f: int(f.stem.split("_u")[1]))
    if not files:
        return
    print("\nSpec tests (locked levels)")
    for f in files[-6:]:
        s = spec_record_now(json.loads(f.read_text()))["summary"]
        t = s["tiers"]
        print(f"  u{f.stem.split('_u')[1]:>5s} total {s['total']:5.1f}  " + "  ".join(
            f"{k}:{pct(t[k]['exit_rate'])}/{pct(t[k]['died'])}d" for k in ("1", "2", "3", "4", "5", "6", "7", "15") if k in t))
    d = spec_record_now(json.loads(files[-1].read_text()))
    maps = [m for m in d["maps"] if "diag" in m]
    if not maps:
        return
    print(f"  Causes on {d['snapshot']}:")
    for tier in (1, 2, 3, 4, 5, 6, 7, 15):
        ms = [m for m in maps if m["tier"] == tier]
        dead = [m for m in ms if m["dead"]]
        stuck = [m for m in ms if not m["exit"] and not m["dead"]]
        if not ms:
            continue
        line = f"    tier {({15: '3m'}).get(tier, tier)}: {len(dead)} died"
        if dead:
            line += (f" ({sum(m['diag']['end_ammo'] <= 0 for m in dead)} with no ammo, {sum(m['diag']['end_weapon'] <= 1 for m in dead)} on fist,"
                     f" {sum(m['keys'] == 0 for m in dead)} before any key)")
        line += f", {len(stuck)} out of time"
        if stuck:
            line += f" (mean {np.mean([m['diag'].get('since_progress', 0) for m in stuck]):.0f} decisions since last progress, {np.mean([m['keys'] for m in stuck]):.1f} keys)"
        print(line)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--rows", type=int, default=4)
    args = p.parse_args()
    path = REPO / "runs" / args.run / "diag.jsonl"
    rows = [practice_row_now(json.loads(line)) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if rows:
        outcomes(rows, args.rows)
        terms(rows)
        learner(rows, args.rows)
    else:
        print(f"no diagnostics yet in {path}")
    spec(args.run)


if __name__ == "__main__":
    main()
