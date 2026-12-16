"""Resource monitor for a training run: CPU, threads, context switches, memory and GPU, per process group.

    PYTHONPATH=training uv run python -m doomai.sysmon --run NAME            # a table every 30 s, logged to runs/NAME/sysmon.jsonl
    PYTHONPATH=training uv run python -m doomai.sysmon --run NAME --once     # one 10 s sample

Everything the trainer started is found by walking the process tree down from it (Linux /proc only), then
grouped: the learner, the game workers, the game engines, the evaluators and the multiprocessing helpers.
Reads only; it never signals a process.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HZ = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")
GROUPS = ("learner", "workers", "engines", "evaluators", "helpers")


def read_proc(pid: int) -> dict | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        status = Path(f"/proc/{pid}/status").read_text()
        args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:  # gone between listing and reading
        return None
    rest = stat[stat.rindex(")") + 2 :].split()
    vcs = ncs = 0  # status gives the main thread's switches only: add up every thread's
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            for line in Path(f"/proc/{pid}/task/{tid}/status").read_text().splitlines():
                if line.startswith("voluntary_ctxt_switches"):
                    vcs += int(line.split()[1])
                elif line.startswith("nonvoluntary_ctxt_switches"):
                    ncs += int(line.split()[1])
    except OSError:
        pass
    fields = {}
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key in ("Threads", "VmRSS", "RssShmem"):
            fields[key] = int(value.split()[0])
    return {"ppid": int(rest[1]), "cpu": (int(rest[11]) + int(rest[12])) / HZ, "threads": fields.get("Threads", 0),
            "vcs": vcs, "ncs": ncs,
            "rss_kb": fields.get("VmRSS", 0), "shm_kb": fields.get("RssShmem", 0), "args": args}


def snapshot() -> dict[int, dict]:
    out = {}
    for name in os.listdir("/proc"):
        if name.isdigit() and (p := read_proc(int(name))) is not None:
            out[int(name)] = p
    return out


def find_trainer(procs: dict, run: str) -> int | None:
    for pid, p in procs.items():
        a = p["args"].split()
        if "doomai.train" in a and "--run" in a and a[a.index("--run") + 1 :][:1] == [run] and "python" in a[0]:
            return pid
    return None


def classify(pid: int, procs: dict, root: int) -> str | None:
    """Group of a process under the trainer, or None if it is not the trainer's."""
    chain, p = [], pid
    while p in procs and p != root and p > 1:
        chain.append(p)
        p = procs[p]["ppid"]
    if p != root:
        return None
    if pid == root:
        return "learner"
    a = procs[pid]["args"]
    if any("doomai.evaluate" in procs[c]["args"] or "doomai.spec_test" in procs[c]["args"] for c in chain):
        return "evaluators"  # with their own game engines
    if a and "vizdoom" in a.split()[0]:
        return "engines"
    if "resource_tracker" in a:
        return "helpers"
    if "multiprocessing.forkserver" in a:
        # workers are forked from the forkserver and inherit its command line; the forkserver is the trainer's child
        return "helpers" if procs[pid]["ppid"] == root else "workers"
    return "workers"


def system_counters() -> dict:
    ctxt = next(int(line.split()[1]) for line in open("/proc/stat") if line.startswith("ctxt"))
    mem = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/meminfo")}
    return {"ctxt": ctxt, "mem_total_kb": mem["MemTotal"], "mem_avail_kb": mem["MemAvailable"], "shmem_kb": mem.get("Shmem", 0),
            "load1": os.getloadavg()[0]}


def gpu() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split(",")
        return {"gpu_util": float(out[0]), "gpu_mem_mib": float(out[1]), "gpu_mem_total_mib": float(out[2])}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}


def sample(run: str, seconds: float) -> dict | None:
    """Rates over `seconds`, totals at the end."""
    a, sa, t0 = snapshot(), system_counters(), time.time()
    time.sleep(seconds)
    b, sb, t1 = snapshot(), system_counters(), time.time()
    root = find_trainer(b, run)
    if root is None:
        return None
    dt = t1 - t0
    groups = {g: {"procs": 0, "threads": 0, "cores": 0.0, "vcs_s": 0.0, "ncs_s": 0.0, "rss_gib": 0.0} for g in GROUPS}
    for pid, p in b.items():
        g = classify(pid, b, root)
        if g is None:
            continue
        d = groups[g]
        d["procs"] += 1
        d["threads"] += p["threads"]
        # shared memory (the observation buffers, engine screens) is counted in every process that maps it
        d["rss_gib"] += (p["rss_kb"] - p["shm_kb"]) / 2**20
        if pid in a:
            d["cores"] += (p["cpu"] - a[pid]["cpu"]) / dt
            d["vcs_s"] += (p["vcs"] - a[pid]["vcs"]) / dt
            d["ncs_s"] += (p["ncs"] - a[pid]["ncs"]) / dt
    for d in groups.values():
        for k in ("cores", "vcs_s", "ncs_s", "rss_gib"):
            d[k] = round(d[k], 2)
    return {"time": round(t1), "run": run, "trainer_pid": root, "seconds": round(dt, 1), "system_ctxt_s": round((sb["ctxt"] - sa["ctxt"]) / dt),
            "cpus": os.cpu_count(), "load1": round(sb["load1"], 2), "mem_avail_gib": round(sb["mem_avail_kb"] / 2**20, 2),
            "mem_total_gib": round(sb["mem_total_kb"] / 2**20, 2), "shmem_gib": round(sb["shmem_kb"] / 2**20, 2), **gpu(), "groups": groups}


def table(s: dict) -> str:
    lines = [f"{time.strftime('%H:%M:%S', time.localtime(s['time']))}  trainer {s['trainer_pid']}  context switches {s['system_ctxt_s']:,}/s (whole system)  "
             f"load {s['load1']} on {s['cpus']} CPUs  memory free {s['mem_avail_gib']}/{s['mem_total_gib']} GiB  shared {s['shmem_gib']} GiB"
             + (f"  GPU {s['gpu_util']:.0f}% {s['gpu_mem_mib'] / 1024:.2f}/{s['gpu_mem_total_mib'] / 1024:.2f} GiB" if "gpu_util" in s else ""),
             f"  {'group':11s} {'procs':>5s} {'threads':>7s} {'cores':>6s} {'waits/s':>8s} {'preempt/s':>9s} {'private GiB':>11s}"]
    for g, d in s["groups"].items():
        if d["procs"]:
            lines.append(f"  {g:11s} {d['procs']:5d} {d['threads']:7d} {d['cores']:6.2f} {d['vcs_s']:8,.0f} {d['ncs_s']:9,.0f} {d['rss_gib']:11.2f}")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--every", type=float, default=30.0, help="seconds between samples")
    p.add_argument("--window", type=float, default=10.0, help="seconds each sample measures rates over")
    p.add_argument("--once", action="store_true")
    p.add_argument("--no-log", action="store_true", help="print only; do not append to runs/RUN/sysmon.jsonl")
    args = p.parse_args(argv)
    log = Path("runs") / args.run / "sysmon.jsonl"
    while True:
        s = sample(args.run, args.window)
        if s is None:
            print(f"no trainer running with --run {args.run}", file=sys.stderr, flush=True)
            if args.once:
                sys.exit(1)
        else:
            print(table(s), flush=True)
            if not args.no_log and log.parent.is_dir():
                with log.open("a") as f:
                    f.write(json.dumps(s) + "\n")
        if args.once:
            return
        time.sleep(max(0.0, args.every - args.window))


if __name__ == "__main__":
    main()
