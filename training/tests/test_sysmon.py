"""The resource monitor groups a trainer's process tree correctly and leaves other processes out."""

import os

from doomai import sysmon

PY = "/repo/.venv/bin/python3"
FS = f"{PY} -c from multiprocessing.forkserver import main; main(9, 10, ['doomai.worker'])"


def fake_tree():
    return {
        100: {"ppid": 1, "args": f"{PY} -m doomai.train --run demo --slots"},
        101: {"ppid": 100, "args": FS},
        102: {"ppid": 100, "args": f"{PY} -c from multiprocessing.resource_tracker import main;main(8)"},
        110: {"ppid": 101, "args": FS},  # a game worker, forked from the forkserver
        111: {"ppid": 110, "args": "/repo/.venv/lib/python3.13/site-packages/vizdoom/vizdoom -iwad x.wad"},
        120: {"ppid": 100, "args": f"{PY} -m doomai.evaluate --weights w.pt"},
        121: {"ppid": 120, "args": "/repo/.venv/lib/python3.13/site-packages/vizdoom/vizdoom -iwad y.wad"},
        200: {"ppid": 1, "args": f"{PY} -m doomai.train --run other"},
        201: {"ppid": 200, "args": "/x/vizdoom/vizdoom"},
    }


def test_groups_follow_the_trainer_tree():
    procs = fake_tree()
    root = sysmon.find_trainer(procs, "demo")
    assert root == 100
    groups = {pid: sysmon.classify(pid, procs, root) for pid in procs}
    assert groups == {100: "learner", 101: "helpers", 102: "helpers", 110: "workers", 111: "engines", 120: "evaluators", 121: "evaluators",
                      200: None, 201: None}
    assert sysmon.find_trainer(procs, "dem") is None


def test_reads_this_process():
    p = sysmon.read_proc(os.getpid())
    assert p["threads"] >= 1 and p["rss_kb"] > 0 and p["vcs"] >= 0 and "python" in p["args"]
