"""Local scorer: runs the real submission DoomAgent on held-out generated levels, per tier.

    python -m doomai.evaluate --weights runs/v1/model.pt --split val --per-tier 20

The agent is the exact class the organisers load (submission/agent.py), pointed at the given weights.
Levels come from the validation or locked test seed split, never from training seeds.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from doomai.tiers import FREEDOOM  # noqa: E402  (Freedoom 2 maps: reported separately, weight 0 in the score)
from doomai.tiers import POOL_BASE as POOL_TIER_BASE  # noqa: E402  (pool maps, tiers 11-14: reported, weight 0)

REPO = Path(__file__).resolve().parents[2]
TIERS = (1, 2, 3, 4, 5, 6, 7)

# The score weighs the official categories 1:2:3:4 (tiers 1, 2, 3 and 5 stand in for them, see
# doomai.tiers.OFFICIAL_TIERS) plus two_rooms (0); the in-between tiers 4 and 6 and tier 7 are reported, weight 0.
TIER_WEIGHT = {0: 1.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 0.0, 5: 4.0, 6: 0.0, 7: 0.0, FREEDOOM: 0.0, 11: 0.0, 12: 0.0, 13: 0.0, 14: 0.0}


def episode_score(r: dict) -> float:
    """Proxy for the official categories: exit largest, then progression, exploration, combat."""
    return (
        10.0 * r["exit"]
        + 2.0 * r["keys"]
        + 1.0 * r["doors_opened"]
        + 0.3 * r["sectors"]
        + 0.5 * r["kills"]
        - 2.0 * r["dead"]
    )


def _load_agent(weights: str, greedy: bool):
    sys.path.insert(0, str(REPO / "submission"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("submission_agent_eval", REPO / "submission" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch

    from doom_env import spaces as S

    config = {"greedy": greedy}
    with tempfile.TemporaryDirectory(prefix="doomai_eval_w_") as tmp_dir:
        tmp = Path(tmp_dir)
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=False)
            state = state["model"] if isinstance(state, dict) and "model" in state else state
            torch.save(state, tmp / "model.pt")
            run_config = Path(weights).resolve().parent / "config.json"
            if run_config.exists():
                config = dict(json.loads(run_config.read_text()), greedy=greedy)
        (tmp / "config.json").write_text(json.dumps(config))
        module.WEIGHTS_DIR = tmp
        return module.DoomAgent(S.observation_space(), S.action_space(), "cpu")


def _run(job):
    tier, seed, weights, greedy, wad = job[:5]
    map_name = job[5] if len(job) > 5 else "MAP01"
    pool_ticks = job[6] if len(job) > 6 else 0  # pool maps carry their own tick cap
    import torch

    torch.set_num_threads(1)
    from doomai.envs.shaped import ShapedDoomEnv
    from doomai.maps.generate import generate
    from doomai.maps.grid import write_grid_wad

    agent = _load_agent(weights, greedy)
    with tempfile.TemporaryDirectory() as tmp:
        if wad:
            path, ticks = wad, (pool_ticks or 2100)  # two_rooms.wad: its official cap; pool maps carry theirs; real maps (Freedoom) get theirs below
        else:
            level = generate(tier, seed, difficulty=1.0)
            path = str(write_grid_wad(level.grid, Path(tmp) / "m.wad", player_angle=level.player_angle))
            ticks = level.episode_ticks
        env = ShapedDoomEnv(path, map_name, episode_ticks=ticks, auto_ticks=tier == FREEDOOM)  # real maps: cap sized to the map
        obs, _ = env.reset(seed=seed)
        agent.reset()
        while True:
            obs, _, term, trunc, info = env.step(agent.act(obs))
            if term or trunc:
                break
        env.close()
    return dict(info["episode_stats"], tier=tier, seed=seed, map=map_name if wad else None, terms=info["episode_terms"])


def pool_jobs(weights: str, greedy: bool, count: int, split: str = "val", manifest=None) -> list[tuple]:
    """Jobs for the first `count` maps of a pool split, spread over its tiers (manifest order is fixed)."""
    from doomai.pool.manifest import pool_maps

    maps = pool_maps(split, manifest)
    by_tier: dict[int, list] = {}
    for e in maps:
        by_tier.setdefault(int(e["tier"]), []).append(e)
    picked, k = [], 0
    while len(picked) < min(count, len(maps)):
        for t in sorted(by_tier):
            if k < len(by_tier[t]) and len(picked) < count:
                picked.append(by_tier[t][k])
        k += 1
    return [(POOL_TIER_BASE + int(e["tier"]), i, weights, greedy, e["wad"], e["map"], int(e["ticks"])) for i, e in enumerate(picked)]


def evaluate(weights: str, split: str = "val", per_tier: int = 20, tiers=TIERS, greedy: bool = False, procs: int = 12, freedoom: int = 0, freedoom_maps=None, pool: int = 0, pool_manifest=None):
    from doomai.maps.generate import EVAL_SEED_START, seeds_for

    jobs = [(t, s, weights, greedy, None) for t in tiers for s in seeds_for(split, per_tier, start=EVAL_SEED_START[t])]
    jobs.append((0, 0, weights, greedy, str(REPO / "maps" / "two_rooms.wad")))
    if freedoom:
        import vizdoom

        iwad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
        jobs += [(FREEDOOM, k, weights, greedy, iwad, f"MAP{k:02d}") for k in range(1, freedoom + 1)]
    if freedoom_maps:
        import vizdoom

        iwad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
        jobs += [(FREEDOOM, k, weights, greedy, iwad, f"MAP{k:02d}") for k in range(freedoom_maps[0], freedoom_maps[1] + 1) if k != 31]
    if pool:
        # The pool's held-out split is kept for a final check; validation plays its "val" split.
        jobs += pool_jobs(weights, greedy, pool, "heldout" if split == "test" else "val", pool_manifest)
    with mp.get_context("forkserver").Pool(procs) as workers:
        results = workers.map(_run, jobs, chunksize=1)
    summary = {}
    weighted = sum(TIER_WEIGHT[r["tier"]] * episode_score(r) for r in results)
    summary["score"] = round(weighted / max(1e-9, sum(TIER_WEIGHT[r["tier"]] for r in results)), 3)
    for t in sorted({r["tier"] for r in results}):
        rs = [r for r in results if r["tier"] == t]
        name = "freedoom2" if t == FREEDOOM else f"pool_t{t - POOL_TIER_BASE}" if t > POOL_TIER_BASE else f"tier{t}" if t else "two_rooms"
        summary[name] = {
            k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("exit", "dead", "kills", "sectors", "keys", "doors_opened", "steps")
        } | {"n": len(rs)}
    return summary, results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--per-tier", type=int, default=20)
    p.add_argument("--tiers", type=int, nargs="+", default=list(TIERS))
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--out", default="")
    p.add_argument("--freedoom", type=int, default=0, help="also play Freedoom 2 MAP01..MAPnn (reported separately, weight 0 in the score)")
    p.add_argument("--freedoom-maps", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="also play Freedoom 2 MAPfirst..MAPlast")
    p.add_argument("--pool", type=int, default=0, help="also play this many curated pool maps (val split; heldout with --split test), reported per pool tier, weight 0 in the score")
    p.add_argument("--pool-manifest", default=None)
    args = p.parse_args()
    summary, results = evaluate(args.weights, args.split, args.per_tier, args.tiers, args.greedy, args.procs, args.freedoom, args.freedoom_maps,
                                args.pool, args.pool_manifest)
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "episodes": results}, indent=2))


if __name__ == "__main__":
    main()
