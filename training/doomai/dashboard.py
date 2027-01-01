"""The progress dashboard: one page, read live from the run folders.

    PYTHONPATH=training uv run python -m doomai.dashboard          # then open http://127.0.0.1:8770/

Serves dashboard.html (beside this file) and the numbers behind it. Nothing is copied or written: every request reads
runs/NAME/diag.jsonl, eval_uN.json, args.json and runs/NAME.log, so the page follows a run that is training and can
open any older one. It only listens on this machine, and only reads.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from doomai.envs.shaped import REWARD
from doomai.tiers import FREEDOOM, PACKS, POOL_BASE, SCATTER, practice_row_now

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
PAGE = Path(__file__).with_name("dashboard.html")
LINE = re.compile(r"\[\s*([\d.]+) min\] update (\d+) steps (\d+)\s+(\d+)/s")
SCORE = re.compile(r"validation score at update (\d+)")
MAX_ROWS = 300  # points per line; a long run is thinned to this, the newest row always kept
MIX_UPDATES = 100  # the practice mix is measured over this many updates
MIN_GAMES = 10  # a rate over fewer games is left out of the trends: 2 exits in 4 games is not 50%
TRENDS = ("exit", "dead", "timeout", "sectors", "kills", "keys", "doors_opened", "steps", "since_progress", "end_health", "dealt", "taken",
          "better_pickups", "return")
HEAD_MAX = {"move": math.log(3), "strafe": math.log(3), "turn": math.log(3), "attack": math.log(2), "use": math.log(2)}


def run_names() -> list[str]:
    """Runs with diagnostics, the most recently written first."""
    found = [(f.stat().st_mtime, f.parent.name) for f in RUNS.glob("*/diag.jsonl") if f.stat().st_size]
    return [name for _, name in sorted(found, reverse=True)]


def diag_rows(run: str) -> list[dict]:
    """Every row of diag.jsonl (one every 10 updates) in update order and today's tier numbers; a resume that rewound
    the run replaces the rows it played again."""
    by_update: dict[int, dict] = {}
    for line in (RUNS / run / "diag.jsonl").read_text().splitlines():
        try:
            row = practice_row_now(json.loads(line))
        except json.JSONDecodeError:  # blank, or being written right now
            continue
        by_update = {u: r for u, r in by_update.items() if u < row["update"]}
        by_update[row["update"]] = row
    return [by_update[u] for u in sorted(by_update)]


def thin(rows: list[dict]) -> list[dict]:
    step = max(1, math.ceil(len(rows) / MAX_ROWS))
    return rows[::-step][::-1]  # counted from the end, so the newest row stays


def log_info(run: str) -> dict:
    """The newest progress line of runs/NAME.log, the speed at each update, and how many game workers were restarted."""
    log = RUNS / f"{run}.log"
    if not log.exists():
        return {}
    speed: dict[int, int] = {}
    last, restarts = None, 0
    for line in log.read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if m:
            speed[int(m[2])] = int(m[4])
            last = {"minutes": float(m[1]), "update": int(m[2]), "steps": int(m[3]), "speed": int(m[4])}
        elif "); restarting" in line:
            restarts += 1
    return {**(last or {}), "speeds": speed, "restarts": restarts, "age": time.time() - log.stat().st_mtime}


def validations(run: str, old_tiers: bool) -> list[dict]:
    """Each background validation: its score and, per kind of level, the exit and death rate over n levels."""
    out = []
    for f in (RUNS / run).glob("eval_u*.json"):
        try:
            s = json.loads(f.read_text())["summary"]
        except (json.JSONDecodeError, KeyError, OSError):
            continue
        kinds = {}
        for name, r in s.items():
            if not isinstance(r, dict):
                continue
            m = re.fullmatch(r"(tier|pool_t)(\d+)", name)
            t = {"freedoom2": FREEDOOM, "packs": PACKS, "scatter": SCATTER}.get(name)
            if m:
                t = int(m[2]) + (POOL_BASE if m[1] == "pool_t" else 0)
                if old_tiers and m[1] == "tier" and t == 4:  # the gauntlet was tier 4 before the 7-tier split
                    t = 5
            if t is not None:
                kinds[str(t)] = {k: r.get(k) for k in ("exit", "dead", "route", "n")}
        out.append({"update": int(re.search(r"_u(\d+)", f.name)[1]), "score": s.get("score"), "noise": s.get("score_noise"), "max": s.get("score_max"), "kinds": kinds})
    return sorted(out, key=lambda v: v["update"])


def games_played(run: str, last: dict, args: dict, restarts: int) -> dict | None:
    """How many games the run has finished: counted by the trainer, in all and per kind of level. Runs from before the count
    get an estimate while their levels are on disk: every level has a number, per worker, and is played twice."""
    if "games_played" in last:
        by = last["games_played"]
        return {"total": sum(by.values()), "by": by, "since": last.get("games_since", 0), "about": False}
    if args.get("resume") or restarts:  # the numbers started again
        return None
    newest: dict[str, int] = {}
    for f in (RUNS / run / "levels").glob("w*_e*_*.wad"):
        m = re.fullmatch(r"w(\d+)_e\d+_(\d+)\.wad", f.name)
        if m:
            newest[m[1]] = max(newest.get(m[1], 0), int(m[2]))
    unplayed = 2 * (args.get("envs_per_worker") or 0)  # the levels being played and the next ones, built ahead
    total = sum(2 * max(0, n - unplayed) for n in newest.values())
    return {"total": round(total, -2), "by": None, "since": 0, "about": True} if total >= 100 else None


def practice_mix(rows: list[dict]) -> dict | None:
    """Each kind of level's share of the games finished over the last MIX_UPDATES updates; None in runs from before games were counted."""
    last = rows[-1]
    if "games_played" not in last:
        return None
    since = last.get("games_since", 0)
    base = next((r for r in reversed(rows) if r["update"] <= last["update"] - MIX_UPDATES), {})
    if "games_played" not in base or base.get("games_since", 0) != since:  # the count started after that row
        base = {"update": since, "games_played": {}}
    games = {t: n - base["games_played"].get(t, 0) for t, n in last["games_played"].items()}
    total = sum(games.values())
    return {"by": {t: n / total for t, n in games.items()}, "games": total, "updates": last["update"] - base["update"]} if total > 0 else None


def reward_rules(args: dict) -> dict:
    """What each thing pays in this run: the values in doomai.envs.shaped with the run's flags on top (the same ones as
    ppo.reward_options, which cannot be imported here without PyTorch). The values last changed on 2026-12-05."""
    flags = {"subgoal": args.get("subgoal"), "exit_hint": args.get("exit_hint"), "shot_hit": args.get("shot_hit"),
             "shot_miss": -(args.get("shot_miss") or 0.0), "turn_flip": -(args.get("turn_flip") or 0.0),
             "switch_face": args.get("switch_reward") or 0.0, "switch_press": args.get("switch_reward") or 0.0,
             "timeout": -(args.get("timeout_penalty") or 0.0)}
    mapping = {"new_seen": args["map_reward"], "new_cell": 0.0} if args.get("map_reward") else {}
    pool = args.get("pool_exit_hint") if args.get("pool_share") else None
    return {**REWARD, **{k: v for k, v in flags.items() if v}, **mapping, "pool_exit_hint": pool}


def run_data(run: str) -> dict:
    """Everything the page shows of one run. Trends are columns: trends[i] belongs to updates[i]."""
    every = diag_rows(run)
    if not every:
        return {"run": run, "updates": [], "kinds": {}, "learner": {}, "validations": [], "log": log_info(run)}
    rows, last = thin(every), every[-1]
    path = RUNS / run
    try:
        args = json.loads((path / "args.json").read_text())
    except (OSError, json.JSONDecodeError):
        args = {}
    old_tiers = (last.get("difficulty") or [0])[-2:] == [None, None]  # practice_row_now pads rows from before the split

    kinds = {}
    for t in sorted({t for r in rows for t in r.get("tiers", {})}, key=int):
        stats = [r["tiers"].get(t) or {} for r in rows]
        enough = [(s.get("games") or 0) >= MIN_GAMES for s in stats]
        kind = {"trend": {k: [s.get(k) if ok else None for s, ok in zip(stats, enough)] for k in TRENDS}, "games": [s.get("games") for s in stats]}
        if int(t) <= 7:
            i = int(t) - 1
            size = [(r.get("difficulty") or [None] * 7)[i] for r in rows]
            # Without a combat level (no --ramp) a tier always has its normal enemies.
            kind["size"], kind["enemies"] = size, [1.0 if r.get("combat") is None else r["combat"][i] for r in rows]
        now = last["tiers"].get(t)
        if now:
            kind["now"] = {k: now.get(k) for k in (*TRENDS, "games", "cap", "upgrade_rate", "low_hp_steps", "timeout_since_progress", "terms",
                                                    "by_skill", "by_pack")}
        kinds[t] = kind

    log = log_info(run)
    speeds, speed = log.pop("speeds", {}), []
    known = sorted(speeds)
    for r in rows:
        while len(known) > 1 and known[1] <= r["update"]:
            known.pop(0)
        speed.append(speeds[known[0]] if known and known[0] <= r["update"] else None)

    def share(head: str, i: int) -> list:
        return [(r.get("action_share", {}).get(head) or [None] * 9)[i] for r in rows]

    learner = {"kl": [r["ppo"].get("kl") for r in rows], "clip": [r["ppo"].get("clipfrac") for r in rows], "ev": [r.get("ev") for r in rows],
               "speed": speed,
               "random": {h: [r.get("head_entropy", {}).get(h) and r["head_entropy"][h] / top for r in rows] for h, top in HEAD_MAX.items()},
               "move": {"forward": share("move", 1), "still": share("move", 0), "back": share("move", 2)}}
    return {"run": run, "update": last["update"], "updates": [r["update"] for r in rows], "kinds": kinds, "learner": learner,
            "validations": validations(run, old_tiers), "log": log, "min_games": MIN_GAMES, "played": games_played(run, last, args, log.get("restarts", 0)), "mix": practice_mix(every), "reward": reward_rules(args),
            "args": {k: args.get(k) for k in ("hours", "ramp", "combat_raise_at", "combat_step", "combat_games", "unlock_at")}}


def clean(x):
    """Rounded, and without NaN or Infinity, which a browser's JSON.parse rejects."""
    if isinstance(x, float):
        return float(f"{x:.4g}") if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                return self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            if url.path == "/api/runs":
                return self.json(200, run_names())
            if url.path == "/api/run":
                name = parse_qs(url.query).get("name", [""])[0]
                if name not in run_names():  # also keeps paths outside runs/ out
                    return self.json(404, {"error": f"no run called {name}"})
                return self.json(200, run_data(name))
            self.json(404, {"error": "not found"})
        except BrokenPipeError:
            pass
        except Exception as e:  # shown on the page instead of a dead connection
            self.json(500, {"error": f"{type(e).__name__}: {e}"})

    def json(self, code: int, data) -> None:
        self.reply(code, "application/json", json.dumps(clean(data), allow_nan=False).encode())

    def reply(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8770)
    args = p.parse_args()
    print(f"dashboard at http://127.0.0.1:{args.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
