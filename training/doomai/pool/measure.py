"""Measure every pool candidate: route, scripted walk, monsters against ammo and health, geometry, textures.

Candidates are the Obsidian maps in POOL_DIR/candidates (doomai.pool.obsidian) and every map of the
community packs under DOOM_WADS. One JSON line per candidate goes to POOL_DIR/measurements.jsonl; a rerun
skips candidates already measured (delete the file, or pass --redo, to start again).

    python -m doomai.pool.measure --procs 3

Measurements (all at skill 3, the evaluation's, counting only things in sectors connected to the start):

- route: Planner.legs() from the start through the keys it needs to a normal exit: length, key order,
  crossings that cost extra (steps or gaps the map seems not to allow), teleports, doors / locked doors /
  lifts / damaging floors on it, total climb; and the direct length with every lock ignored (backtracking);
- walk: the scripted walk (doomai.pool.walk) with the agent's buttons: reached the exit or not, its tics;
- combat: monsters by type, count and total hit points, ammo on the map as damage it can deal, health and
  armour; the same within NEAR units of the route;
- geometry: sectors, floor-height spread, distinct floor heights, step pairs and stair runs, lifts, doors,
  locked doors, teleporters, share of wall length off the 90-degree grid, liquids;
- textures: distinct wall textures and flats, the commonest few; the Obsidian theme where known.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from doomai.pool.manifest import CANDIDATE_DIR, DOOM_WADS, POOL_DIR

MEASUREMENTS = POOL_DIR / "measurements.jsonl"
WALK_TICS = 2800  # the walk gives up here (a third more than the longest walk a kept map may have)
MAX_SECTORS = 2048  # ViZDoom reports at most this many sectors: rays and objects miss the rest
WALK_SPEED = 7.5  # map units per tic walking forward (the agent has no run button)
NEAR = 512.0  # things this close to a route way point count as on the route
PACKS = {"1monster": "1monster.wad", "av": "AV.WAD", "d2reload": "D2RELOAD.WAD", "d2twid": "D2TWID.wad",
         "gd": "gd.wad", "requiem": "REQUIEM.WAD", "scythe": "SCYTHE.WAD", "scythe2": "scythe2.wad"}

# Doom 2 monsters: thing type -> (name, hit points).
MONSTERS = {3004: ("zombieman", 20), 9: ("shotgunguy", 30), 65: ("chaingunner", 70), 3001: ("imp", 60),
            3002: ("demon", 150), 58: ("spectre", 150), 3006: ("lostsoul", 100), 3005: ("cacodemon", 400),
            69: ("hellknight", 500), 3003: ("baron", 1000), 68: ("arachnotron", 500), 71: ("painelemental", 400),
            66: ("revenant", 300), 67: ("mancubus", 600), 64: ("archvile", 700), 16: ("cyberdemon", 4000),
            7: ("spidermastermind", 3000), 84: ("wolfss", 50)}
HITSCAN = {3004, 9, 65, 84, 7}
BOSSES = {16, 7}
# Damage one unit of ammo deals (average hits): bullet 10, shell 7 pellets x 10, rocket ~100 with splash,
# cell 22 (plasma).
DAMAGE_PER = {"bullets": 10.0, "shells": 70.0, "rockets": 100.0, "cells": 22.0}
AMMO = {2007: {"bullets": 10}, 2048: {"bullets": 50}, 2008: {"shells": 4}, 2049: {"shells": 20}, 2010: {"rockets": 1},
        2046: {"rockets": 5}, 2047: {"cells": 20}, 17: {"cells": 100},
        8: {"bullets": 10, "shells": 4, "rockets": 1, "cells": 20},
        2001: {"shells": 8}, 82: {"shells": 8}, 2002: {"bullets": 20}, 2003: {"rockets": 2}, 2004: {"cells": 40},
        2006: {"cells": 40}}
DROPS = {3004: {"bullets": 5}, 9: {"shells": 4}, 65: {"bullets": 10}}  # what a kill drops
WEAPONS = {2001: "shotgun", 82: "supershotgun", 2002: "chaingun", 2003: "rocketlauncher", 2004: "plasma", 2006: "bfg", 2005: "chainsaw"}
HEALTH = {2011: 10, 2012: 25, 2014: 1, 2013: 100, 83: 200, 2023: 100}
ARMOR = {2015: 1, 2018: 100, 2019: 200, 83: 200}
START_AMMO_DAMAGE = 50 * DAMAGE_PER["bullets"]  # pistol start: 50 bullets
LIFTS = {10, 21, 62, 88, 120, 121, 122, 123}
BOOM_LIFTS = (0x3400, 0x3800)
PLAYER_TELEPORTS = {39, 97, 174, 195, 207, 208, 209, 210, 243, 244, 262, 263}
DAMAGE_SECTORS = {4, 5, 7, 11, 16}
SKILL3, MULTI = 2, 16


def candidates() -> list[dict]:
    """Every candidate: the Obsidian maps that were built and every map of the community packs."""
    rows = []
    index = CANDIDATE_DIR / "obsidian_candidates.jsonl"
    if index.exists():
        for line in index.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok") and (CANDIDATE_DIR / r["file"]).exists():
                rows.append({"id": r["id"], "source": "obsidian", "root": "pool", "file": r["file"], "map": "MAP01",
                             "settings": r["settings"]})
    from doom_env.wad import list_maps, read_wad

    for pack, name in PACKS.items():
        path = DOOM_WADS / pack / name
        if not path.exists():
            continue
        for m in list_maps(read_wad(path)):
            rows.append({"id": f"{pack}_{m}", "source": pack, "root": "wads", "file": f"{pack}/{name}", "map": m, "settings": {}})
    return rows


def _lump_arrays(lumps: dict):
    th = lumps.get("THINGS", b"")
    things = [struct.unpack_from("<hhhhh", th, 10 * i) for i in range(len(th) // 10)]
    sec = lumps["SECTORS"]
    n = len(sec) // 26
    sectors = [struct.unpack_from("<hh8s8shhh", sec, 26 * i) for i in range(n)]
    sd = lumps["SIDEDEFS"]
    sides = [struct.unpack_from("<hh8s8s8sH", sd, 30 * i) for i in range(len(sd) // 30)]
    return things, sectors, sides


def _name(b: bytes) -> str:
    return b.split(b"\0")[0].decode("ascii", "ignore").upper()


def measure(cand: dict, walk_tics: int = WALK_TICS, do_walk: bool = True) -> dict:
    from doom_env.mapinfo import load_mapinfo
    from doom_env.wad import map_lumps, read_wad

    from doomai.pool.manifest import ROOTS
    from doomai.pool.route import NORMAL_EXITS, SECRET_EXITS, Planner

    wad = str(ROOTS[cand["root"]] / cand["file"])
    out = dict(cand)
    t0 = time.time()
    lumps = map_lumps(read_wad(wad), cand["map"])
    if "TEXTMAP" in lumps or "BEHAVIOR" in lumps:
        return dict(out, error="not a Doom-format binary map")
    things, sectors, sides = _lump_arrays(lumps)
    planner = Planner(wad, cand["map"])
    info = load_mapinfo(wad, cand["map"])
    n = planner.n
    conn = planner.connected
    floor, ceil = planner.floor, planner.ceil

    # ---- exits, keys and locks
    specials = Counter(int(ln[3]) for ln in planner.lines if ln[3])
    out["exits_normal"] = int(sum(specials[s] for s in NORMAL_EXITS))
    out["exits_secret"] = int(sum(specials[s] for s in SECRET_EXITS))
    out["keys_total"] = len(planner.keys)
    out["key_colours"] = sorted({int(c) for c, _x, _y in planner.keys})
    locked = {s: lock for s, lock in info.door_sectors.items() if lock > 0}
    out["locked_doors"] = len(locked)
    out["doors"] = len(info.door_sectors) - len(locked)

    # ---- route
    legs = planner.legs()
    out["route_found"] = legs is not None
    route_pts = np.zeros((0, 2))
    if legs is not None:
        route_secs = list(dict.fromkeys(legs["sectors"]))
        route_pts = np.array(legs["points"], np.float64)
        lift_secs = set()
        for _a, _b, _fl, sp, tg, front, back in planner.lines:
            if sp in LIFTS or BOOM_LIFTS[0] <= sp < BOOM_LIFTS[1]:
                lift_secs |= set(np.flatnonzero(planner.tag == tg).tolist()) if tg else {back}
        seq = [s for i, s in enumerate(legs["sectors"]) if i == 0 or s != legs["sectors"][i - 1]]
        direct = planner.direct_length()
        out.update({
            "route_length": legs["length"], "route_extra": legs["extra"], "route_legs": legs["legs"], "keys_needed": legs["keys"],
            "route_teleports": legs["teleports"], "exit_special": legs["exit_special"],
            "direct_length": round(direct, 1) if direct is not None else None,
            "backtrack": round(legs["length"] - direct, 1) if direct is not None else None,
            "route_doors": int(sum(1 for s in route_secs if s in info.door_sectors and info.door_sectors[s] == 0)),
            "route_locks": int(sum(1 for s in route_secs if s in locked)),
            "route_lifts": int(sum(1 for s in route_secs if s in lift_secs)),
            "route_hazard": int(sum(1 for s in route_secs if (sectors[s][5] & 0x1F) in DAMAGE_SECTORS or sectors[s][5] & 0x60)),
            "route_climb": round(float(sum(abs(floor[b] - floor[a]) for a, b in zip(seq, seq[1:]))), 1),
            "route_sectors": len(route_secs),
        })

    # ---- monsters, ammo, health (skill 3, connected sectors)
    mons, mon_hp, near_hp, near_mons = Counter(), 0.0, 0.0, 0
    ammo, near_ammo = Counter(), Counter()
    health = near_health = armor = 0.0
    weapons = set()
    for x, y, _ang, ttype, flags in things:
        if flags & MULTI or not flags & SKILL3:
            continue
        s = planner.locate(x, y)
        if s < 0 or not conn[s]:
            continue
        near = len(route_pts) > 0 and float(np.min(np.hypot(route_pts[:, 0] - x, route_pts[:, 1] - y))) <= NEAR
        if ttype in MONSTERS:
            name, hp = MONSTERS[ttype]
            mons[name] += 1
            mon_hp += hp
            if near:
                near_hp += hp
                near_mons += 1
            for k, v in DROPS.get(ttype, {}).items():
                ammo[k] += v
                if near:
                    near_ammo[k] += v
        for k, v in AMMO.get(ttype, {}).items():
            ammo[k] += v
            if near:
                near_ammo[k] += v
        if ttype in HEALTH:
            health += HEALTH[ttype]
            near_health += HEALTH[ttype] if near else 0.0
        armor += ARMOR.get(ttype, 0)
        if ttype in WEAPONS:
            weapons.add(WEAPONS[ttype])
    dmg = lambda c: float(sum(DAMAGE_PER[k] * v for k, v in c.items())) + START_AMMO_DAMAGE  # noqa: E731
    out.update({
        "monsters": int(sum(mons.values())), "monster_types": dict(mons), "monster_hp": mon_hp,
        "hitscanners": int(sum(v for k, v in mons.items() if k in {MONSTERS[t][0] for t in HITSCAN})),
        "bosses": int(sum(v for k, v in mons.items() if k in {MONSTERS[t][0] for t in BOSSES})),
        "route_monsters": near_mons, "route_monster_hp": near_hp,
        "ammo_damage": round(dmg(ammo), 1), "route_ammo_damage": round(dmg(near_ammo), 1),
        "health": health, "route_health": near_health, "armor": armor, "weapons": sorted(weapons),
        "ammo_ratio": round(dmg(ammo) / max(mon_hp, 1.0), 2), "route_ammo_ratio": round(dmg(near_ammo) / max(near_hp, 1.0), 2),
    })

    # ---- geometry
    cs = np.flatnonzero(conn)
    rs = np.array(sorted(set(legs["sectors"])) if legs is not None else [], np.int64)
    pairs = set()
    for _a, _b, _fl, _sp, _tg, front, back in planner.lines:
        if front >= 0 and back >= 0 and front != back and conn[front] and conn[back]:
            dz = abs(floor[front] - floor[back])
            if 1 <= dz <= 24:
                pairs.add((min(front, back), max(front, back)))
    # Stair runs: groups of at least three sectors joined by steps, with at least three floor heights.
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[int, set] = {}
    for s in {s for p in pairs for s in p}:
        groups.setdefault(find(s), set()).add(s)
    stairs = sum(1 for g in groups.values() if len(g) >= 3 and len({floor[s] for s in g}) >= 3)
    wall_len = off_grid = 0.0
    for a, b, _fl, _sp, _tg, front, back in planner.lines:
        if back < 0 and front >= 0 and conn[front]:
            d = b - a
            length = float(np.hypot(*d))
            wall_len += length
            ang = np.degrees(np.arctan2(d[1], d[0])) % 90.0
            if 1.0 < ang < 89.0:
                off_grid += length
    lifts = sum(1 for ln in planner.lines if ln[3] in LIFTS or BOOM_LIFTS[0] <= ln[3] < BOOM_LIFTS[1])
    liquids = sum(1 for s in cs if any(k in _name(sectors[s][2]) for k in ("NUKAGE", "FWATER", "LAVA", "BLOOD", "SLIME")))
    out.update({
        "sectors": int(n), "sectors_connected": int(len(cs)), "lines": len(planner.lines), "things": len(things),
        # Floor spread along the route (what the player walks; Obsidian parks closets at far-off heights).
        "floor_std": round(float(np.std(floor[rs])), 1) if len(rs) else 0.0,
        "height_range": float(np.ptp(floor[rs])) if len(rs) else 0.0,
        "floor_levels": int(len(set(floor[rs].tolist()))),
        "step_pairs": len(pairs), "stairs": int(stairs), "lifts": int(lifts),
        "teleporters": int(sum(1 for ln in planner.lines if ln[3] in PLAYER_TELEPORTS)),
        "off_grid": round(off_grid / max(wall_len, 1.0), 3), "liquids": int(liquids),
        "nonconvex_sectors": len(planner._vis),
    })

    # ---- textures
    walls = Counter()
    for _xo, _yo, upper, lower, middle, _sec in sides:
        for t in (upper, lower, middle):
            name = _name(t)
            if name and name != "-":
                walls[name] += 1
    flats = Counter(_name(sectors[s][2]) for s in cs)
    out.update({"wall_textures": len(walls), "flats": len(flats), "top_walls": [k for k, _v in walls.most_common(4)],
                "top_flats": [k for k, _v in flats.most_common(3)], "theme": cand["settings"].get("theme", "community")})
    sig = (len(planner.lines), int(n), len(things), round(float(np.sum([ln[0][0] + ln[1][1] for ln in planner.lines])), 1))
    out["fingerprint"] = "-".join(map(str, sig))
    out["static_seconds"] = round(time.time() - t0, 1)

    # ---- walk (only where it can change the decision: a route exists, short enough, sensors cover the map)
    from doomai.pool.manifest import MAX_WALK

    out["route_walk_estimate"] = round(legs["length"] / WALK_SPEED, 1) if legs is not None else None
    if do_walk and legs is not None and n <= MAX_SECTORS and out["route_walk_estimate"] <= MAX_WALK:
        from doomai.pool.walk import walk

        t1 = time.time()
        try:
            w = walk(wad, cand["map"], planner=planner, max_tics=walk_tics)
        except Exception as e:  # a map the engine cannot run counts as not walked
            w = {"exit": False, "error": f"{type(e).__name__}: {e}"}
        out["walk"] = w
        out["walk_seconds"] = round(time.time() - t1, 1)
    return out


def _job(cand: dict) -> dict:
    try:
        return measure(cand)
    except Exception as e:
        return dict(cand, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--procs", type=int, default=3)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--only", nargs="*", default=None, help="candidate ids to measure")
    p.add_argument("--out", default=str(MEASUREMENTS))
    args = p.parse_args(argv)
    out = Path(args.out)
    done = set()
    if out.exists() and not args.redo:
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    elif args.redo:
        out.unlink(missing_ok=True)
    todo = [c for c in candidates() if c["id"] not in done and (args.only is None or c["id"] in args.only)]
    print(f"{len(todo)} candidates to measure ({len(done)} already done)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.procs) as pool, out.open("a") as f:
        futures = [pool.submit(_job, c) for c in todo]
        for k, fut in enumerate(as_completed(futures)):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 25 == 0:
                walked = r.get("walk", {})
                print(f"[{(time.time() - t0) / 60:5.1f} min] {k + 1}/{len(todo)} {r['id']}: route={r.get('route_found')} "
                      f"walk={walked.get('exit')} tics={walked.get('tics')} {r.get('error', '')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
