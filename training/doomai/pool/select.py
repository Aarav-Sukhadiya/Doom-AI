"""Decide, label and split the pool from the measurements; write manifest.json, manifest.csv and SELECTION.md.

    python -m doomai.pool.select [--measurements PATH]

Every rule below is applied to every candidate in this order; the first that fails is its recorded reason.

Rejections
  measure_error       the map could not be read or measured (not Doom binary format, engine error)
  too_many_sectors    over 2,048 sectors: ViZDoom reports no more, so rays and objects would miss parts of it
  secret_exit_only    no normal exit line (only secret exits); no_normal_exit: no exit line at all
  no_route            no route from the player start to a normal exit, even through every key on the map
  route_too_long      the route (static estimate at 7.5 units/tic, or the scripted walk) takes over MAX_WALK
                      tics: the longest tick cap (CAP_MAX = 6,300) would leave under 3x the walk
  walk_failed         the scripted walk with the agent's buttons (no jump, no crouch) did not reach the exit
                      within 2,800 tics: a switch puzzle, a gap or a scripted exit it could not solve
  slaughter           over MAX_MONSTERS monsters or MAX_MONSTER_HP total hit points, a boss monster, or more
                      than MAX_DENSITY monsters per 1,000 units of route
  ammo_starved        all the ammo on the map deals under MIN_AMMO_RATIO of the monsters' total hit points
  trivial             no monsters and a route under 1,000 units: nothing to learn
  duplicate           same layout as a kept map (equal line, sector and thing counts and vertex sum), or
                      within 2% on sectors, lines, monsters and route length of one from the same source

Tiers (from measurements, never from the source or the Obsidian settings). "Near the route" is within 512
units of the planned route; pressure is the hit points of the monsters near the route over the damage the
ammo near it deals.
  4  two or more keys on the route; or one key and a gauntlet: 25+ monsters near the route, pressure 0.15+,
     or 10+ monsters near the route with no health on it
  3  exactly one key on the route (the walk to it and back is the backtracking)
  1  no key, at most one door on the route, and 15+ monsters (or 800+ monster hit points) near it: the
     challenge is fighting through
  2  no key otherwise: rooms joined by doors and corridors to find the way through

Balance and split
  Each tier keeps at most TIER_CAP maps. When a tier has more, maps are taken one at a time, each time the one
  adding most new geometry and source coverage (stairs, lifts, height range, off-grid walls, teleporters,
  non-convex rooms, theme / pack), ties broken by a fixed hash of the id. The rest are recorded as
  "spare" (they pass every rule; raise TIER_CAP to use them). Community maps that pass are always kept.
  Kept Obsidian maps are split per tier 70 / 15 / 15 into train / val / heldout by a hash of SPLIT_SEED and the id.
  Kept community maps follow realmaps.held_out (every fifth map of a pack): those are heldout, the rest train, so a
  map the spec test plays as unseen (tier 10) is never practised on here, and one --packs practises on is never
  scored as heldout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from doomai.pool.manifest import CAP_MAX, HERE, MANIFEST, MAX_WALK, MIN_SLACK, SLACK, TICK_FLOOR, tick_cap
from doomai.pool.measure import MAX_SECTORS, MEASUREMENTS, WALK_SPEED, WALK_TICS

MAX_MONSTERS = 60
MAX_MONSTER_HP = 12000
MAX_DENSITY = 10.0
MIN_AMMO_RATIO = 0.5
TIER_CAP = 70
SPLIT_SEED = 2026
SPLIT = (("train", 0.70), ("val", 0.15), ("heldout", 0.15))
REPORT = HERE / "SELECTION.md"
CSV = HERE / "manifest.csv"
DROP = {"route_legs", "trace"}  # bulky fields kept out of the manifest


def _hash(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest(), 16)


def load(path: Path) -> list[dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r  # a later measurement of the same candidate replaces the earlier one
    return [rows[k] for k in sorted(rows)]


def walk_ticks(r: dict) -> float | None:
    w = r.get("walk") or {}
    return float(w["tics"]) if w.get("exit") else None


def reject_reason(r: dict) -> str | None:
    if r.get("error"):
        return "measure_error"
    if r["sectors"] > MAX_SECTORS:
        return "too_many_sectors"
    if r["exits_normal"] == 0:
        return "secret_exit_only" if r["exits_secret"] else "no_normal_exit"
    if not r["route_found"]:
        return "no_route"
    if (r.get("route_walk_estimate") or r["route_length"] / WALK_SPEED) > MAX_WALK:
        return "route_too_long"
    w = r.get("walk") or {}
    if not w.get("exit"):
        return "walk_failed"
    if w["tics"] > MAX_WALK:
        return "route_too_long"
    density = r["route_monsters"] / max(r["route_length"] / 1000.0, 1.0)
    if r["monsters"] > MAX_MONSTERS or r["monster_hp"] > MAX_MONSTER_HP or r["bosses"] > 0 or density > MAX_DENSITY:
        return "slaughter"
    if r["ammo_ratio"] < MIN_AMMO_RATIO:
        return "ammo_starved"
    if r["monsters"] == 0 and r["route_length"] < 1000:
        return "trivial"
    return None


def tier_of(r: dict) -> int:
    keys = len(r["keys_needed"])
    pressure = r["route_monster_hp"] / max(r["route_ammo_damage"], 1.0)
    scarce = r["route_monsters"] >= 10 and r["route_health"] <= 0
    if keys >= 2 or (keys == 1 and (r["route_monsters"] >= 25 or pressure >= 0.15 or scarce)):
        return 4
    if keys == 1:
        return 3
    if r["route_doors"] <= 1 and (r["route_monsters"] >= 15 or r["route_monster_hp"] >= 800):
        return 1
    return 2


def features(r: dict) -> set[str]:
    f = {f"src:{r['source'] if r['source'] != 'obsidian' else 'obsidian-' + r['theme']}"}
    f.add("stairs" if r["stairs"] >= 15 else "few-stairs")
    f.add("lift" if r["route_lifts"] or r["lifts"] else "no-lift")
    f.add("tall" if r["height_range"] >= 128 else "flat")
    f.add("angled" if r["off_grid"] >= 0.10 else "square")
    f.add("teleport" if r["route_teleports"] else "no-teleport")
    f.add("caves" if r["nonconvex_sectors"] >= 20 else "rooms")
    f.add("long" if r["route_length"] >= 4000 else "short")
    return f


def balance(rows: list[dict], cap: int) -> tuple[list[dict], list[dict]]:
    if len(rows) <= cap:
        return rows, []
    left = sorted(rows, key=lambda r: _hash(SPLIT_SEED, "order", r["id"]))
    chosen = [r for r in left if r["source"] != "obsidian"][:cap]  # the few community maps that pass always stay
    left = [r for r in left if r not in chosen]
    seen = Counter(f for r in chosen for f in features(r))
    while len(chosen) < cap:
        best = max(left, key=lambda r: sum(1.0 / (1 + seen[f]) for f in features(r)))
        chosen.append(best)
        left.remove(best)
        seen.update(features(best))
    return chosen, left


def split(rows: list[dict]) -> None:
    from doomai.realmaps import held_out

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["source"] != "obsidian":  # community maps: the realmaps split, so the spec test's unseen maps stay unseen
            r["split"] = "heldout" if held_out(r["map"]) else "train"
            continue
        groups.setdefault(r["tier"], []).append(r)
    for _g, rs in groups.items():
        rs.sort(key=lambda r: _hash(SPLIT_SEED, r["id"]))
        n = len(rs)
        n_val = max(1, round(n * SPLIT[1][1])) if n >= 3 else 0
        n_held = max(1, round(n * SPLIT[2][1])) if n >= 3 else 0
        for i, r in enumerate(rs):
            r["split"] = "val" if i < n_val else "heldout" if i < n_val + n_held else "train"


def obsidian_commit() -> str:
    from doomai.pool.manifest import OBSIDIAN_DIR

    try:
        return subprocess.run(["git", "-C", str(OBSIDIAN_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def select(measurements: Path = MEASUREMENTS, cap: int = TIER_CAP) -> list[dict]:
    rows = load(measurements)
    kept_prints: set[str] = set()
    passed = []
    for r in rows:
        reason = reject_reason(r)
        r["walk_ticks"] = walk_ticks(r)
        if reason is None:
            near = [k for k in passed if k["source"] == r["source"] and all(
                abs(k[f] - r[f]) <= 0.02 * max(abs(k[f]), 1.0) for f in ("sectors", "lines", "monsters", "route_length"))]
            if r["fingerprint"] in kept_prints or near:
                reason = "duplicate"
        if reason is None:
            kept_prints.add(r["fingerprint"])
            r["tier"] = tier_of(r)
            r["ticks"] = tick_cap(r["walk_ticks"], r["tier"])
            passed.append(r)
            r["decision"], r["reason"] = "keep", ""
        else:
            r["decision"], r["reason"], r["tier"], r["ticks"], r["split"] = "reject", reason, None, None, None
    kept = []
    for t in (1, 2, 3, 4):
        chosen, spare = balance([r for r in passed if r["tier"] == t], cap)
        kept += chosen
        for r in spare:
            r["decision"], r["reason"], r["split"] = "spare", f"tier {t} full (cap {cap})", None
    split(kept)
    return rows


def write(rows: list[dict], measurements: Path) -> None:
    from doomai.pool.obsidian import FIXED, MODULES, SETTINGS, THEMES

    clean = [{k: v for k, v in r.items() if k not in DROP} for r in rows]
    meta = {
        "built": time.strftime("%Y-%m-%d"),
        "measurements": str(measurements),
        "obsidian_commit": obsidian_commit(),
        "obsidian_fixed": dict(FIXED, **MODULES), "obsidian_grid": {k: [v for v, _w in c] for k, c in SETTINGS.items()},
        "obsidian_themes": list(THEMES),
        "tick_cap": {"slack": SLACK, "min_slack": MIN_SLACK, "floor": TICK_FLOOR, "cap_max": CAP_MAX, "max_walk": MAX_WALK,
                     "rule": "ticks = min(cap_max, max(floor[tier], slack * walk_ticks)) rounded up to 35; keep only if walk_ticks <= max_walk"},
        "rules": {"max_sectors": MAX_SECTORS, "walk_tics": WALK_TICS, "walk_speed": WALK_SPEED, "max_monsters": MAX_MONSTERS,
                  "max_monster_hp": MAX_MONSTER_HP, "max_density": MAX_DENSITY, "min_ammo_ratio": MIN_AMMO_RATIO,
                  "tier_cap": TIER_CAP, "split_seed": SPLIT_SEED, "split": dict(SPLIT)},
    }
    # One candidate per line: readable diffs when the pool is rebuilt, and about half the size of indented JSON.
    body = ",\n".join(json.dumps(r, separators=(",", ":")) for r in clean)
    MANIFEST.write_text('{"meta": ' + json.dumps(meta) + ',\n"candidates": [\n' + body + "\n]}\n")
    cols = ["id", "source", "file", "map", "decision", "reason", "tier", "split", "ticks", "walk_ticks", "route_length",
            "route_walk_estimate", "keys_needed", "route_locks", "route_doors", "route_lifts", "route_teleports", "backtrack",
            "monsters", "monster_hp", "route_monsters", "route_monster_hp", "ammo_damage", "route_ammo_damage", "ammo_ratio",
            "health", "armor", "sectors", "floor_std", "height_range", "floor_levels", "stairs", "lifts", "doors", "locked_doors",
            "teleporters", "off_grid", "nonconvex_sectors", "liquids", "theme", "wall_textures", "top_walls"]
    with CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in clean:
            w.writerow(["|".join(map(str, r.get(c))) if isinstance(r.get(c), list) else r.get(c, "") for c in cols])
    REPORT.write_text(report(rows, meta))


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def report(rows: list[dict], meta: dict) -> str:
    kept = [r for r in rows if r["decision"] == "keep"]
    spare = [r for r in rows if r["decision"] == "spare"]
    rejected = [r for r in rows if r["decision"] == "reject"]
    sources = sorted({r["source"] for r in rows}, key=lambda s: (s != "obsidian", s))
    lines = [
        "# Curated practice pool: selection report",
        "",
        f"Built {meta['built']} by `python -m doomai.pool.select` from `{Path(meta['measurements']).name}`. "
        f"Rules: the docstring of `training/doomai/pool/select.py`; data: `manifest.json` / `manifest.csv` (every candidate "
        "with its measurements, decision and reason).",
        "",
        f"**{len(rows)} candidates -> {len(kept)} kept** ({len(spare)} more passed every rule but their tier was full; "
        f"{len(rejected)} rejected).",
        "",
        "## How many and why",
        "",
        f"Each tier keeps at most {meta['rules']['tier_cap']} maps, so the pool is at most {4 * meta['rules']['tier_cap']}. "
        "At the planned share (about 15% of practice, two plays per level) a run of a few thousand updates plays each "
        "train map dozens of times: enough to learn from a map, not enough to memorise all of them, while 70% of each "
        "tier stays in train and 15% each in val and heldout, so validation has a handful of unseen maps per tier. "
        "Tiers with fewer passing maps keep all of them. Going past this would mostly add more no-key Obsidian maps, "
        "which already fill tiers 1 and 2.",
        "",
        "## Known biases",
        "",
        "- Only maps the scripted walk finished are kept (`walk_failed` is the main rejection). The walk has no "
        "player-radius clearance in its planner and handles only simple switch puzzles, so the pool leans toward "
        "maps with clear walkways; the hardest navigation (narrow ledges, switch-and-lift chains) is under-represented.",
        "- Keys: single-level Obsidian maps seldom need two keys, so tier 4 is mostly one-key maps that are hard "
        "for their fights or scarce health, not multi-lock maps.",
        "- Community maps were measured with the same rules and few pass: their exits sit behind switch puzzles, "
        "lifts, raised walkways and scripted events the walk could not do (gd's exits are scripted, so it has no "
        "route at all). The pool is therefore almost all Obsidian; the community maps that pass are kept, "
        "whatever their tier's count.",
        "",
        "## Per source",
        "",
        _table(["source", "candidates", "kept", "spare", "rejected"],
               [[s, sum(r["source"] == s for r in rows), sum(r["source"] == s for r in kept), sum(r["source"] == s for r in spare),
                 sum(r["source"] == s for r in rejected)] for s in sources]),
        "",
        "## Rejection reasons",
        "",
        _table(["reason", "count"] + sources, [[k, v] + [sum(r["reason"] == k and r["source"] == s for r in rejected) for s in sources]
                                               for k, v in Counter(r["reason"] for r in rejected).most_common()]),
        "",
        "## Kept maps per tier and split",
        "",
        _table(["tier", "kept", "train", "val", "heldout", "obsidian", "community", "median walk (tics)", "median cap (tics)",
                "median route (units)", "keys (mean)", "monsters near route (mean)"],
               [[t, len(ts), sum(r["split"] == "train" for r in ts), sum(r["split"] == "val" for r in ts), sum(r["split"] == "heldout" for r in ts),
                 sum(r["source"] == "obsidian" for r in ts), sum(r["source"] != "obsidian" for r in ts),
                 _median([r["walk_ticks"] for r in ts]), _median([r["ticks"] for r in ts]), _median([r["route_length"] for r in ts]),
                 _mean([len(r["keys_needed"]) for r in ts]), _mean([r["route_monsters"] for r in ts])]
                for t in (1, 2, 3, 4) for ts in [[r for r in kept if r["tier"] == t]]]),
        "",
        "## Geometry of the kept maps",
        "",
        _table(["feature", "tier 1", "tier 2", "tier 3", "tier 4", "all"],
               [[name] + [sum(fn(r) for r in kept if r["tier"] == t) for t in (1, 2, 3, 4)] + [sum(fn(r) for r in kept)]
                for name, fn in (
                    ("15+ stair runs", lambda r: r["stairs"] >= 15), ("lift on the map", lambda r: r["lifts"] > 0),
                    ("lift on the route", lambda r: r["route_lifts"] > 0), ("floor range on route >= 128", lambda r: r["height_range"] >= 128),
                    ("off-grid walls >= 10%", lambda r: r["off_grid"] >= 0.10), ("teleport on the route", lambda r: r["route_teleports"] > 0),
                    ("20+ non-convex sectors", lambda r: r["nonconvex_sectors"] >= 20), ("door on the route", lambda r: r["route_doors"] > 0),
                    ("locked door on the route", lambda r: r["route_locks"] > 0), ("damaging floor on the route", lambda r: r["route_hazard"] > 0),
                    ("theme tech", lambda r: r["theme"] == "tech"), ("theme urban", lambda r: r["theme"] == "urban"),
                    ("theme hell", lambda r: r["theme"] == "hell"), ("community map", lambda r: r["source"] != "obsidian"))]),
        "",
        "## Tick caps",
        "",
        f"`ticks = min({meta['tick_cap']['cap_max']}, max(floor[tier], {meta['tick_cap']['slack']:g} x walk))`, rounded up to whole "
        f"seconds; floors {meta['tick_cap']['floor']}. The walk is the scripted walk's tic count (agent buttons, doors and lifts "
        f"waited for, monsters removed). A map is kept only if its walk is at most {meta['tick_cap']['max_walk']:.0f} tics, so even the "
        f"longest cap ({meta['tick_cap']['cap_max']}, 3x the evaluation's 2,100) gives at least {meta['tick_cap']['min_slack']:g}x the walk.",
        "",
        "## Obsidian settings",
        "",
        f"Obsidian commit `{meta['obsidian_commit']}`, console build, run under `setarch -R` (deterministic per seed). Fixed: "
        + ", ".join(f"`{k}={v}`" for k, v in meta["obsidian_fixed"].items()) + ". Theme cycles " + "/".join(meta["obsidian_themes"])
        + "; the rest drawn per candidate (seeded by its index) from: "
        + "; ".join(f"`{k}` {'/'.join(map(str, v))}" for k, v in meta["obsidian_grid"].items()) + ".",
        "",
    ]
    return "\n".join(lines)


def _median(v):
    v = sorted(x for x in v if x is not None)
    return round(v[len(v) // 2]) if v else "-"


def _mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 1) if v else "-"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measurements", default=str(MEASUREMENTS))
    p.add_argument("--cap", type=int, default=TIER_CAP)
    args = p.parse_args(argv)
    rows = select(Path(args.measurements), args.cap)
    write(rows, Path(args.measurements))
    kept = [r for r in rows if r["decision"] == "keep"]
    print(f"{len(rows)} candidates, {len(kept)} kept: " + ", ".join(f"tier {t} {sum(r['tier'] == t for r in kept)}" for t in (1, 2, 3, 4)))
    print(Counter(r["reason"] for r in rows if r["decision"] == "reject").most_common())


if __name__ == "__main__":
    main()
