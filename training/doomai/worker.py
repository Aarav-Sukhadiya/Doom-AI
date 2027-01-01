"""Game worker process for the PPO trainer: steps ShapedDoomEnv games on procedural levels.

Kept free of torch so each worker process stays small (it only needs numpy, ViZDoom and the
level generator); the learner in ppo.py does all the network work.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "submission"))

from doomobs import observe  # noqa: E402
from landmarks import LandmarkTracker  # noqa: E402

from doomai.tiers import FREEDOOM as FREEDOOM_TIER  # noqa: E402  (stats tags, see doomai.tiers)
from doomai.tiers import NEAR_EXIT as NEAR_TIER  # noqa: E402  (real-map games started near the exit, practice only)
from doomai.tiers import PACKS as PACK_TIER  # noqa: E402  (community map packs, doomai.realmaps)
from doomai.tiers import POOL_BASE as POOL_TIER_BASE  # noqa: E402  (curated pool maps: 10 + the map's category)
from doomai.tiers import SCATTER as SCATTER_TIER  # noqa: E402  (levels in the scattered-rooms style)
from doomai.tiers import TERRAIN as TERRAIN_TIER  # noqa: E402  (scattered rooms with stairs, ledges, lifts and gates)
from doomai.tiers import TIER_COUNT  # noqa: E402  (generated tiers 1-7)

GAUNTLET_TIERS = (5, 6, 7)  # the gauntlet tiers: --gauntlet-ammo adds ammo to these
TELEPORT_JUMP = 96.0  # map units moved in one decision (walking covers about 30) that only a teleport explains
POOL_EXIT_HINT = 0.05  # default exit-hint shaping on pool maps (reward per 64 units closer to the exit)
FREEDOOM_TRAIN_MAPS = 28  # Freedoom 2 MAP01-28; MAP29, 30 and 32 are held out for testing, MAP31 is a cage
FREEDOOM1_MAPS = [f"E{e}M{m}" for e in range(1, 5) for m in range(1, 10) if f"E{e}M{m}" not in ("E2M8", "E3M8")]  # boss maps: no exit line; realmaps.FREEDOOM_HELD_OUT leaves more out of practice
REAL_MAP_SKILLS = (1, 2, 3)
REAL_MAP_SKILL_P = (0.1, 0.2, 0.7)
REAL_MAP_SKILL_P_FIRST = (0.6, 0.3, 0.1)  # with --ramp, when real maps first appear: mostly few, weak monsters
# --real-ramp: one level from 0 to 1 per kind of real-map game. It is the share of the map's monsters that are there, and for
# starts near the exit also how far away they may be: (100, 800) units at 0, (100, 4000) at 1.
REAL_KINDS = ("maps", "pool", "near")
NEAR_FIRST, NEAR_LAST, NEAR_LOW = 800.0, 4000.0, 100.0


def start_tracker(tracker: LandmarkTracker, env) -> None:
    """Reset the tracker for a new game. A near-exit practice start warps the player before the agent's first
    decision, so the game clock is already past the tics in which Doom ignores turning; the tracker's turn rule
    must count from the game's tic or every near-exit game starts with its heading off. A normal start (tic 1,
    as in evaluation) leaves the tracker exactly as the submitted agent's."""
    tracker.reset()
    tracker.odo.tic = max(0, int(env.privileged_state()["tic"]) - 1)


def worker_main(remote, worker_id: int, envs_per_worker: int, difficulty, weights, seed: int, map_dir: str, reward_cfg: dict | None = None, freedoom_share: float = 0.0, tracker_cfg: dict | None = None, practice: dict | None = None, combat=None):
    from doomai.envs.shaped import ShapedDoomEnv
    from doomai.maps.generate import generate, seeds_for
    from doomai.maps.grid import write_grid_wad
    from doomai.envs.thin import thin_args
    from doomai.maps.scatter import SCATTER_TIERS, generate_scatter
    from doomai.maps.terrain import generate_terrain

    from concurrent.futures import ThreadPoolExecutor

    practice = practice or {}
    rng = np.random.default_rng(seed)
    build_rng = np.random.default_rng(seed + 7919)
    train_seeds = seeds_for("train", 200000)
    envs = [None] * envs_per_worker
    trackers = [LandmarkTracker.from_config(tracker_cfg or {}) for _ in range(envs_per_worker)]
    tiers = [0] * envs_per_worker
    plays = [0] * envs_per_worker
    counter = [0]
    builder = ThreadPoolExecutor(max_workers=1)

    real_maps = []
    if freedoom_share > 0:
        from doomai.realmaps import freedoom_maps, practice_maps

        real_maps = freedoom_maps(practice.get("freedoom_maps"))
        if practice.get("packs"):
            real_maps += practice_maps()
    skill_p = practice.get("real_skill_p") or REAL_MAP_SKILL_P
    vz_dir = str(Path(__import__("vizdoom").__file__).parent) if real_maps else ""

    # Curated pool (practice only, off unless practice["pool_share"] > 0). The random stream is only drawn from
    # when the pool is on, so runs without it build exactly the levels they did before.
    pool_share = float(practice.get("pool_share", 0.0))
    pool = []
    if pool_share > 0:
        from doomai.pool.manifest import pool_maps
        from doomai.realmaps import kill_gated

        pool = pool_maps(practice.get("pool_split", "train"), practice.get("pool_manifest"), tiers=practice.get("pool_tiers"))
        pool = [e for e in pool if not kill_gated(e["wad"], e["map"])]
        if not pool:
            print(f"worker {worker_id}: no pool maps on disk for split {practice.get('pool_split', 'train')}; pool practice off", flush=True)
    # --ramp: a shared number from 0 to 1 that the learner raises as the generated tiers are learned. It scales the share of
    # real maps, opens them from easy to hard, and moves their skill from easy to the official one.
    ramp = practice.get("ramp")
    if ramp is not None:
        from doomai.real_order import by_hardness, opened, ordered

        real_maps = ordered(real_maps)
        pool = by_hardness(pool, [(e["route_length"], e["monster_hp"]) for e in pool])
    pool_reward = dict(reward_cfg or {}, exit_hint=float(practice.get("pool_exit_hint", POOL_EXIT_HINT)))

    # Share of tier 2-7 practice levels built in the scattered-rooms style (no random draw when off). They follow their
    # tier's difficulty and combat level but do not count towards it.
    scatter_share = float(practice.get("scatter_share", 0.0))
    terrain_share = float(practice.get("terrain_share", 0.0))  # the same for doomai.maps.terrain
    real_level = practice.get("real_level")  # --real-ramp: shared levels, one per REAL_KINDS

    # The true state of the game beside every observation, for the learner's critic only (doomai.critic).
    truth = bool(practice.get("truth", False))

    def look(i, obs, action):
        out = observe(obs, trackers[i], action)
        if truth:
            out["truth"] = envs[i].true_state()
        return out

    def write_level(i, level):
        counter[0] += 1
        path = Path(map_dir) / f"w{worker_id}_e{i}_{counter[0]}.wad"
        write_grid_wad(level.grid, path, player_angle=level.player_angle, looks=level.looks)
        return str(path)

    def contents(grid: str) -> dict:
        n = lambda kinds: float(sum(grid.count(c) for c in kinds))  # noqa: E731
        return {"level_enemies": n("zsidcklqHVMAO"), "level_hard": n("cklHVMAO"), "level_health": n("hmW"), "level_ammo": n("aeuUJ"), "level_weapons": n("gnwj")}

    def real_game(i, kind, wad, map_name, **kwargs):
        """A real-map game, with --real-ramp only as many monsters as the level of its kind says."""
        if real_level is None:
            return ShapedDoomEnv(wad, map_name, **kwargs), {}
        level = round(float(real_level[REAL_KINDS.index(kind)]), 2)
        overlay = Path(map_dir) / f"w{worker_id}_e{i}_thin.wad"
        env = ShapedDoomEnv(wad, map_name, engine_args=thin_args(wad, map_name, level, build_rng, str(overlay)), **kwargs)
        overlay.unlink(missing_ok=True)  # the engine keeps it open
        if kind == "near":
            env.near_exit_range = (NEAR_LOW, NEAR_FIRST + level * (NEAR_LAST - NEAR_FIRST))
        return env, {"real_kind": float(REAL_KINDS.index(kind)), "real_level": level}

    def build(i):
        scale = 1.0 if ramp is None else float(ramp[0])
        if pool and build_rng.random() < pool_share * scale:
            choice = pool if ramp is None else opened(pool, scale)
            e = choice[int(build_rng.integers(len(choice)))]
            # Pool maps play at the evaluation's skill with the tick cap sized to their scripted walk.
            env, extra = real_game(i, "pool", e["wad"], e["map"], episode_ticks=int(e["ticks"]), reward=pool_reward)
            env.meta = {**extra, "pool_id": e["id"], "pool_tier": float(e["tier"]), "pool_walk": float(e["walk_ticks"])}
            return env, POOL_TIER_BASE + int(e["tier"])
        if real_maps and build_rng.random() < freedoom_share * scale:
            import doom_env.wrapper as wrapper

            choice = real_maps if ramp is None else opened(real_maps, scale)
            wad, map_name = choice[int(build_rng.integers(len(choice)))]
            # Practice only: real maps sometimes on easier skills (fewer, weaker monsters) so the agent
            # lives long enough to learn their layouts. Evaluation always uses the official skill 3.
            skill = wrapper.SKILL = int(build_rng.choice(REAL_MAP_SKILLS, p=[(1 - scale) * a + scale * b for a, b in zip(REAL_MAP_SKILL_P_FIRST, skill_p)]))
            near = float(practice.get("near_exit", 0.0))
            if real_level is not None:  # decided here, as the level sets this game's monsters too
                near = float(build_rng.random() < near)
            try:
                env, extra = real_game(i, "near" if near == 1.0 else "maps", wad, map_name, reward=reward_cfg, auto_ticks=True)  # cap sized to the map (ExitHint.ticks)
            finally:
                wrapper.SKILL = 3
            env.near_exit_p = near
            env.meta = {**extra, "skill": float(skill), "pack": Path(wad).stem.lower() if wad.startswith(vz_dir) else Path(wad).parent.name}
            return env, FREEDOOM_TIER if wad.startswith(vz_dir) else PACK_TIER
        w = np.array(weights[:], np.float64)
        tier = int(build_rng.choice(TIER_COUNT, p=w / w.sum())) + 1
        size = round(float(difficulty[tier - 1]), 2)  # the tier's level; d varies around it
        d = float(np.clip(size + build_rng.normal(0, 0.1), 0.0, 1.0))
        # --ramp: the tier's combat level sets the enemies. None = normal enemies.
        c = None if combat is None else round(float(combat[tier - 1]), 2)
        ammo = int(practice.get("gauntlet_ammo", 0)) if tier in GAUNTLET_TIERS else 0
        terrain = terrain_share > 0 and tier in SCATTER_TIERS and build_rng.random() < terrain_share
        scatter = not terrain and scatter_share > 0 and tier in SCATTER_TIERS and build_rng.random() < scatter_share
        if terrain:
            level = generate_terrain(tier, int(build_rng.choice(train_seeds)), difficulty=round(d, 2), combat=c, extra_ammo=ammo)
        elif scatter:
            level = generate_scatter(tier, int(build_rng.choice(train_seeds)), difficulty=round(d, 2), combat=c, extra_ammo=ammo)
        else:
            level = generate(tier, int(build_rng.choice(train_seeds)), difficulty=round(d, 2), extra_ammo=ammo, combat=c)
        env = ShapedDoomEnv(write_level(i, level), "MAP01", episode_ticks=level.episode_ticks, reward=reward_cfg, subgoal_grid=level.grid,
                            subgoal_heights=(level.looks or {}).get("heights"))
        env.meta = {"difficulty": round(d, 2), "size": size, "combat": 1.0 if c is None else c, **contents(level.grid), "level_doors": float(level.grid.count("D")),
                    "level_steps": float(level.shortest_steps), "switch_exit": float(level.exit_kind == "switch"), "mechanics": float(bool(level.mechanics))}
        if scatter or terrain:
            env.meta["scatter_tier"] = float(tier)
            return env, TERRAIN_TIER if terrain else SCATTER_TIER
        return env, tier

    pending = [builder.submit(build, i) for i in range(envs_per_worker)]

    def new_level(i):
        env, tier = pending[i].result()
        pending[i] = builder.submit(build, i)
        if envs[i] is not None:
            old = Path(envs[i].wad).resolve()
            envs[i].close()
            if old.parent == Path(map_dir).resolve():
                old.unlink(missing_ok=True)
        envs[i] = env
        tiers[i] = tier
        plays[i] = 0

    pose = [None] * envs_per_worker  # training-only check of the agent's dead reckoning against the true position

    def reset(i):
        if envs[i] is None or plays[i] >= 2:
            new_level(i)
        plays[i] += 1
        obs, _ = envs[i].reset(seed=int(rng.integers(1 << 30)))
        start_tracker(trackers[i], envs[i])
        out = look(i, obs, None)
        st = envs[i].privileged_state()
        a = np.radians(st["angle"])
        pose[i] = {"origin": (st["x"], st["y"], np.cos(a), np.sin(a)), "last": (st["x"], st["y"]), "err": 0.0, "err_steps": 0,
                   "true_tp": 0, "hits": 0, "since_tp": None, "detected": 0, "clean": True}
        return out

    def check_pose(i):
        """Odometry error (until the first real teleport) and teleport detection, from privileged state."""
        p, tr = pose[i], trackers[i]
        st = envs[i].privileged_state()
        x, y = st["x"], st["y"]
        if np.hypot(x - p["last"][0], y - p["last"][1]) > TELEPORT_JUMP:
            p["true_tp"] += 1
            p["clean"] = False
            p["since_tp"] = 0
        elif p["since_tp"] is not None:
            p["since_tp"] += 1
        if tr.teleports > p["detected"]:
            p["detected"] = tr.teleports
            if p["since_tp"] is not None and p["since_tp"] <= 2:
                p["hits"] += 1
                p["since_tp"] = None
        p["last"] = (x, y)
        if p["clean"]:
            ox, oy, c, s_ = p["origin"]
            wx = ox + tr.odo.x * c - tr.odo.y * s_
            wy = oy + tr.odo.x * s_ + tr.odo.y * c
            p["err"] = float(np.hypot(wx - x, wy - y))
            p["err_steps"] = tr.steps

    def pose_stats(i) -> dict:
        p = pose[i]
        return {"odo_err": p["err"], "odo_err_steps": float(p["err_steps"]), "teleports_true": float(p["true_tp"]),
                "teleports_seen": float(p["detected"]), "teleports_caught": float(p["hits"])}

    shm, slot = None, 0  # doomai.shmobs: observations go through shared memory once the learner sends ("shm", ...)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send([reset(i) for i in range(envs_per_worker)])
            elif cmd == "shm":
                from doomai.shmobs import ObsBuffer

                if shm is not None:
                    shm.close()
                name, spec = data
                shm, slot = ObsBuffer(spec, envs_per_worker, name), 0
            elif cmd == "step":
                out = []
                for i, action in enumerate(data):
                    obs, reward, term, trunc, info = envs[i].step(action)
                    done = term or trunc
                    stats = fin = None
                    if done:
                        if trunc and not term:  # tick cap: the learner bootstraps from this last observation
                            fin = look(i, obs, action)
                            check_pose(i)
                        es = info["episode_stats"]
                        tier = NEAR_TIER if es.get("start_dist", -1.0) >= 0 else tiers[i]
                        stats = dict(es, **getattr(envs[i], "meta", {}), **pose_stats(i), tier=tier, terms=info["episode_terms"], cap=envs[i].episode_ticks / 4)
                        pre = reset(i)
                    else:
                        pre = look(i, obs, action)
                        check_pose(i)
                    out.append((pre, reward, done, stats, fin))
                if shm is None:
                    remote.send(out)
                else:
                    slot ^= 1
                    for i, row in enumerate(out):
                        if shm.fits(row[0]):
                            shm.write(slot, i, row[0])
                            out[i] = (None,) + row[1:]  # the learner reads it from slot `slot`, row i
                    remote.send(("shm", slot, out))
            elif cmd == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        traceback.print_exc()
        remote.send(("error", traceback.format_exc()))
    finally:
        if shm is not None:
            shm.close()
        for env in envs:
            if env is not None:
                env.close()
        for f in pending:
            try:
                f.result()[0].close()
            except Exception:
                pass
        builder.shutdown(wait=False)
