"""TensorBoard for every run, the one training now included.

    PYTHONPATH=training uv run python -m doomai.tb          # then open http://127.0.0.1:6006/#custom_scalars

The trainer writes no TensorBoard files (since 2027-01-01), only diag.jsonl and eval_uN.json. This turns those into event
files in runs/NAME/tb, under the chart names older runs used, keeps them up to date, and runs TensorBoard on top.
Runs that wrote their own event files are left as they are. Needs no PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event, SessionLog
from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
from tensorboard.compat.proto.tensor_pb2 import TensorProto
from tensorboard.compat.proto.types_pb2 import DT_STRING
from tensorboard.plugins.custom_scalar import layout_pb2
from tensorboard.plugins.custom_scalar import metadata as custom_scalar
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from doomai.tiers import practice_row_now

RUNS = Path(__file__).resolve().parents[2] / "runs"
SUFFIX = ".fromdiag"  # marks the event files written here, the only ones this ever replaces
GENERATED, REAL = r"tier([1-7]|18|19)", r"tier([89]|1[0-4])"
LAYOUT = {
    "1 Is it winning?": {
        "Validation score, 0 to 10 (10 = every exit reached)": [r"eval/score_of_10$"],
        "Validation score, old scale (runs before 2027-01-01)": [r"eval/score$"],
        "Validation exit rate per kind of level": [r"eval/.*_exit$"],
        "Validation, share of the way to the exit covered": [r"eval/.*_route$"],
        "Practice exit rate, generated levels (1-7 tiers, 18 scattered)": [GENERATED + r"/exit$"],
        "Practice exit rate, real maps (8 Freedoom, 9 community, 10 near exit, 11-14 pool)": [REAL + r"/exit$"],
        "Level size per tier (1 = full)": [r"curriculum/difficulty_t\d"],
        "Enemy level per tier (1 = all)": [r"curriculum/combat_t\d"],
        "Games played so far, all levels": [r"games/total$"],
        "Games played so far, per kind of level": [r"games/tier\d+$"],
    },
    "2 How it plays": {f"{name}, {where}": [tiers + "/" + key + "$"] for name, key in (("Deaths per game", "dead"), ("Areas visited", "sectors"), ("Kills", "kills"), ("Keys", "keys"))
                       for where, tiers in (("generated levels", GENERATED), ("real maps", REAL))},
    "3 Is learning healthy?": {"Randomness of choices (entropy)": [r"ppo/ent$"], "KL per update (0.005 to 0.03)": [r"ppo/kl$"], "Explained variance (0.5 to 1)": [r"ppo/explained_variance"],
                               "Clip fraction (0.05 to 0.3)": [r"ppo/clipfrac"], "Value loss and gradient size": [r"ppo/vf", r"ppo/grad"], "Randomness per action": [r"heads/.*"]},
    "4 Where reward comes from": {"Total reward per game, generated levels": [GENERATED + "/return$"], "Total reward per game, real maps": [REAL + "/return$"],
                                  "Reward by source, tier 5": [r"terms_t5/.*"], "Reward by source, community maps": [r"terms_t9/.*"]},
}


def scalars(row: dict) -> dict[str, float]:
    """One diag.jsonl row as TensorBoard scalars, named as the trainer used to name them."""
    out = {f"ppo/{k}": v for k, v in row.get("ppo", {}).items()}
    out.update({"ppo/explained_variance": row.get("ev"), "ppo/entropy_coef": row.get("ent_coef"), "ppo/return_std": row.get("ret_std"), "ppo/lr": row.get("lr")})
    out.update({f"heads/entropy_{k}": v for k, v in row.get("head_entropy", {}).items()})
    for name in ("difficulty", "combat"):
        out.update({f"curriculum/{name}_t{i + 1}": v for i, v in enumerate(row.get(name) or [])})
    if "games_played" in row:
        out.update({"games/total": sum(row["games_played"].values()), **{f"games/tier{t}": n for t, n in row["games_played"].items()}})
    for t, s in row.get("tiers", {}).items():
        out.update({f"tier{t}/{k}": v for k, v in s.items()})
        out.update({f"terms_t{t}/{k}": v for k, v in (s.get("terms") or {}).items()})
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def eval_scalars(path: Path) -> dict[str, float]:
    s = json.loads(path.read_text())["summary"]
    rows = {name: r for name, r in s.items() if isinstance(r, dict)}
    # The 0 to 10 score has its own tag: scores from before 2027-01-01 are on another scale.
    return {"eval/score_of_10" if s.get("score_max") else "eval/score": s["score"], **{f"eval/{n}_exit": r["exit"] for n, r in rows.items() if "exit" in r},
            **{f"eval/{n}_route": r["route"] for n, r in rows.items() if "route" in r}}


class Feed:
    """Follows one run's diag.jsonl and validations into an event file."""

    def __init__(self, run: Path) -> None:
        self.run, self.offset, self.last, self.evals = run, 0, -1, {}
        for old in (run / "tb").glob(f"events.out.tfevents.*{SUFFIX}"):
            old.unlink()
        self.writer = EventFileWriter(str(run / "tb"), filename_suffix=SUFFIX)
        chart = lambda title, tags: layout_pb2.Chart(title=title, multiline=layout_pb2.MultilineChartContent(tag=tags))  # noqa: E731
        layout = layout_pb2.Layout(category=[layout_pb2.Category(title=c, chart=[chart(t, tags) for t, tags in charts.items()]) for c, charts in LAYOUT.items()])
        # Built by hand: TensorBoard's own helper for this needs TensorFlow.
        self.writer.add_event(Event(wall_time=time.time(), step=0, summary=Summary(value=[Summary.Value(
            tag=custom_scalar.CONFIG_SUMMARY_TAG, tensor=TensorProto(dtype=DT_STRING, string_val=[layout.SerializeToString()]),
            metadata=SummaryMetadata(plugin_data=SummaryMetadata.PluginData(plugin_name=custom_scalar.PLUGIN_NAME)))])))

    def add(self, values: dict[str, float], step: int, when: float) -> None:
        self.writer.add_event(Event(wall_time=when, step=step, summary=Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in values.items()])))

    def update(self) -> int:
        """Write what is new; returns the number of new diagnostics rows."""
        rows = 0
        with open(self.run / "diag.jsonl", "rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):  # being written right now: read it next time
                    break
                self.offset += len(line)
                try:
                    row = practice_row_now(json.loads(line))
                except json.JSONDecodeError:
                    continue
                when = row.get("time") or (self.run / "diag.jsonl").stat().st_mtime
                if row["update"] <= self.last:  # a resume went back: TensorBoard drops the points from here on
                    self.writer.add_event(Event(wall_time=when, step=row["update"], session_log=SessionLog(status=SessionLog.START)))
                    self.evals = {k: v for k, v in self.evals.items() if int(re.search(r"_u(\d+)", k)[1]) < row["update"]}  # written again below
                self.add(scalars(row), row["update"], when)
                self.last, rows = row["update"], rows + 1
        for path in sorted(self.run.glob("eval_u*.json"), key=lambda p: int(re.search(r"_u(\d+)", p.name)[1])):
            stamp = path.stat().st_mtime
            if self.evals.get(path.name) != stamp:
                try:
                    self.add(eval_scalars(path), int(re.search(r"_u(\d+)", path.name)[1]), stamp)
                except (json.JSONDecodeError, KeyError):  # half written
                    continue
                self.evals[path.name] = stamp
        self.writer.flush()
        return rows


def needs_feed(run: Path) -> bool:
    return not any(not f.name.endswith(SUFFIX) for f in (run / "tb").glob("events.out.tfevents.*"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=6006)
    args = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so that stopping this stops TensorBoard too
    feeds: dict[Path, Feed] = {}
    board = None
    try:
        while board is None or board.poll() is None:
            for diag in RUNS.glob("*/diag.jsonl"):
                if diag.parent not in feeds and needs_feed(diag.parent):
                    feeds[diag.parent] = Feed(diag.parent)
            for run, feed in feeds.items():
                rows = feed.update()
                if board is None:
                    print(f"{run.name}: {rows} rows, {len(feed.evals)} validations", flush=True)
            if board is None:
                board = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(RUNS), "--host", "127.0.0.1", "--port", str(args.port),
                                          "--reload_interval", "30", "--reload_multifile", "true"])
            time.sleep(20)
    finally:
        if board is not None:
            board.terminate()


if __name__ == "__main__":
    main()
