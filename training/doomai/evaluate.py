"""Local scorer: runs the real submission DoomAgent on held-out generated levels, per tier.

    python -m doomai.evaluate --weights runs/v1/model.pt --split val --per-tier 20

The agent is the exact class the organisers load (submission/agent.py), pointed at the given weights.
Levels come from the validation or locked test seed split, never from training seeds.
"""

from __future__ import annotations

import argparse
import functools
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
from doomai.tiers import PACKS  # noqa: E402  (community maps never practised on: reported, weight 0)
from doomai.tiers import SCATTER  # noqa: E402  (scattered-rooms levels: reported, weight 0)

REPO = Path(__file__).resolve().parents[2]
TIERS = (1, 2, 3, 4, 5, 6, 7)

# The score weighs the official categories 1:2:3:4 (tiers 1, 2, 3 and 5 stand in for them, see
# doomai.tiers.OFFICIAL_TIERS) plus two_rooms (0); the in-between tiers 4 and 6 and tier 7 are reported, weight 0.
TIER_WEIGHT = {0: 1.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 0.0, 5: 4.0, 6: 0.0, 7: 0.0, FREEDOOM: 0.0, 11: 0.0, 12: 0.0, 13: 0.0, 14: 0.0, PACKS: 0.0, SCATTER: 0.0}


def row_name(t: int) -> str:
    """The summary's name for a tier number."""
    named = {0: "two_rooms", FREEDOOM: "freedoom2", PACKS: "packs", SCATTER: "scatter"}
    return named.get(t) or (f"pool_t{t - POOL_TIER_BASE}" if t > POOL_TIER_BASE else f"tier{t}")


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


def score_noise(results: list[dict]) -> float:
    """95% margin of the score from the luck of the levels drawn: two scores closer than about 1.4 times this
    are not told apart by them (less when both played the same levels)."""
    total = sum(TIER_WEIGHT[r["tier"]] for r in results)
    var = 0.0
    for t in {r["tier"] for r in results}:
        scores = [episode_score(r) for r in results if r["tier"] == t]
        if len(scores) > 1:
            var += len(scores) * TIER_WEIGHT[t] ** 2 * float(np.var(scores, ddof=1))
    return 1.96 * var ** 0.5 / max(1e-9, total)


def _load_agent(weights: str, greedy: bool, temperature: float | None = None):
    """The submission's agent with these weights and their run's config; temperature overrides the config's."""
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
        if temperature is not None:
            config["temperature"] = temperature
        (tmp / "config.json").write_text(json.dumps(config))
        module.WEIGHTS_DIR = tmp
        return module.DoomAgent(S.observation_space(), S.action_space(), "cpu")


def _run(job, temperature: float | None = None):
    tier, seed, weights, greedy, wad = job[:5]
    map_name = job[5] if len(job) > 5 else "MAP01"
    pool_ticks = job[6] if len(job) > 6 else 0  # pool maps carry their own tick cap
    import torch

    torch.set_num_threads(1)
    from doomai.envs.shaped import ShapedDoomEnv
    from doomai.maps.generate import generate
    from doomai.maps.grid import write_grid_wad
    from doomai.maps.scatter import TEST_TIER, generate_scatter

    agent = _load_agent(weights, greedy, temperature)
    with tempfile.TemporaryDirectory() as tmp:
        if wad:
            path, ticks = wad, (pool_ticks or 2100)  # two_rooms.wad: its official cap; pool maps carry theirs; real maps (Freedoom) get theirs below
        else:
            level = generate_scatter(TEST_TIER, seed) if tier == SCATTER else generate(tier, seed, difficulty=1.0)
            path = str(write_grid_wad(level.grid, Path(tmp) / "m.wad", player_angle=level.player_angle, looks=level.looks))
            ticks = level.episode_ticks
        real = tier in (FREEDOOM, PACKS)  # cap sized to the map; the exit hint only measures how much of the way was covered
        env = ShapedDoomEnv(path, map_name, episode_ticks=ticks, auto_ticks=real, reward={"exit_hint": 0.25} if real else None)
        obs, _ = env.reset(seed=seed)
        agent.reset()
        first = closest = env.exit_distance()
        while True:
            obs, _, term, trunc, info = env.step(agent.act(obs))
            left = None if term or trunc else env.exit_distance()
            closest = closest if left is None else left if closest is None else min(closest, left)
            if term or trunc:
                break
        env.close()
    stats = dict(info["episode_stats"])
    if first:
        stats["route"] = 1.0 if stats["exit"] else max(0.0, 1.0 - closest / first)
    return dict(stats, tier=tier, seed=seed, map=map_name if wad else None, terms=info["episode_terms"])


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


def evaluate(weights: str, split: str = "val", per_tier: int = 20, tiers=TIERS, greedy: bool = False, procs: int = 12, freedoom: int = 0, freedoom_maps=None, pool: int = 0, pool_manifest=None, temperature: float | None = None, scatter: int = 0, freedoom_held_out: bool = False, packs: int = 0):
    from doomai.maps.generate import EVAL_SEED_START, seeds_for

    jobs = [(t, s, weights, greedy, None) for t in tiers for s in seeds_for(split, per_tier, start=EVAL_SEED_START[t])]
    jobs += [(SCATTER, s, weights, greedy, None) for s in seeds_for(split, scatter, start=EVAL_SEED_START[SCATTER])]
    jobs.append((0, 0, weights, greedy, str(REPO / "maps" / "two_rooms.wad")))
    if freedoom:
        import vizdoom

        iwad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
        jobs += [(FREEDOOM, k, weights, greedy, iwad, f"MAP{k:02d}") for k in range(1, freedoom + 1)]
    if freedoom_maps:
        import vizdoom

        iwad = str(Path(vizdoom.__file__).parent / "freedoom2.wad")
        jobs += [(FREEDOOM, k, weights, greedy, iwad, f"MAP{k:02d}") for k in range(freedoom_maps[0], freedoom_maps[1] + 1) if k != 31]
    if freedoom_held_out or packs:
        from doomai import realmaps

        jobs += [(FREEDOOM, k, weights, greedy, wad, m) for k, (wad, m) in enumerate(realmaps.freedoom_held_out() if freedoom_held_out else [])]
        jobs += [(PACKS, k, weights, greedy, wad, m) for k, (wad, m) in enumerate(realmaps.validation_maps(packs) if packs else [])]
    if pool:
        # The pool's held-out split is kept for a final check; validation plays its "val" split.
        jobs += pool_jobs(weights, greedy, pool, "heldout" if split == "test" else "val", pool_manifest)
    with mp.get_context("forkserver").Pool(procs) as workers:
        results = workers.map(functools.partial(_run, temperature=temperature), jobs, chunksize=1)
    summary = {}
    weighted = sum(TIER_WEIGHT[r["tier"]] * episode_score(r) for r in results)
    summary["score"] = round(weighted / max(1e-9, sum(TIER_WEIGHT[r["tier"]] for r in results)), 3)
    summary["score_noise"] = round(score_noise(results), 3)
    for t in sorted({r["tier"] for r in results}):
        rs = [r for r in results if r["tier"] == t]
        summary[row_name(t)] = {
            k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("exit", "dead", "kills", "sectors", "keys", "doors_opened", "steps")
        } | {"n": len(rs)}
        covered = [r["route"] for r in rs if "route" in r]
        if covered:  # real maps: the share of the way to the exit it got at most
            summary[row_name(t)]["route"] = round(float(np.mean(covered)), 3)
    return summary, results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--per-tier", type=int, default=20)
    p.add_argument("--tiers", type=int, nargs="+", default=list(TIERS))
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--temperature", type=float, default=None, help="play at this sampling temperature instead of the config's (1.0 = as trained; 0.35 = likelier choices more often)")
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--out", default="")
    p.add_argument("--freedoom", type=int, default=0, help="also play Freedoom 2 MAP01..MAPnn (reported separately, weight 0 in the score)")
    p.add_argument("--freedoom-maps", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="also play Freedoom 2 MAPfirst..MAPlast")
    p.add_argument("--pool", type=int, default=0, help="also play this many curated pool maps (val split; heldout with --split test), reported per pool tier, weight 0 in the score")
    p.add_argument("--pool-manifest", default=None)
    p.add_argument("--scatter", type=int, default=0, help="also play this many gauntlets in the scattered-rooms style (doomai.maps.scatter), reported separately, weight 0 in the score")
    p.add_argument("--freedoom-held-out", action="store_true", help="also play the Freedoom maps kept out of practice (realmaps.FREEDOOM_HELD_OUT), weight 0 in the score")
    p.add_argument("--packs", type=int, default=0, help="also play the first this many of the community validation maps (realmaps.VALIDATION_MAPS), weight 0 in the score")
    args = p.parse_args()
    if args.temperature is not None and args.temperature <= 0:
        p.error("--temperature must be above 0 (use --greedy for no randomness)")
    summary, results = evaluate(args.weights, args.split, args.per_tier, args.tiers, args.greedy, args.procs, args.freedoom, args.freedoom_maps,
                                args.pool, args.pool_manifest, args.temperature, args.scatter, args.freedoom_held_out, args.packs)
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "episodes": results}, indent=2))


if __name__ == "__main__":
    main()
