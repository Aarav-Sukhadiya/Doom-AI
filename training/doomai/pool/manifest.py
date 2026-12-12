"""The curated pool as the trainer sees it: where the WADs live, the tick-cap rule, and the manifest loader.

The manifest (manifest.json beside this file) lists every candidate with its measurements and decision; kept
maps carry a tier (1-4), a split (train / val / heldout) and a tick cap. WAD paths are stored relative to a
root, so the pool can be rebuilt on another machine:

    "pool"  -> POOL_DIR (env DOOMAI_POOL_DIR, default ~/Tools/obsidian-out), Obsidian candidates in candidates/
    "wads"  -> DOOM_WADS (env DOOM_WADS, default ~/Projects/Python_Projects/doom-wads), the community packs
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
POOL_DIR = Path(os.environ.get("DOOMAI_POOL_DIR", Path.home() / "Tools" / "obsidian-out"))
CANDIDATE_DIR = POOL_DIR / "candidates"
OBSIDIAN_DIR = Path(os.environ.get("OBSIDIAN_DIR", Path.home() / "Tools" / "obsidian"))
DOOM_WADS = Path(os.environ.get("DOOM_WADS", Path.home() / "Projects" / "Python_Projects" / "doom-wads"))
ROOTS = {"pool": CANDIDATE_DIR, "wads": DOOM_WADS}
SPLITS = ("train", "val", "heldout")

# ---- Tick caps -------------------------------------------------------------------------------------------
# The scripted walk (doomai.pool.walk) follows the shortest route start -> keys -> locked doors -> exit at
# the agent's walking speed with the agent's buttons, waiting for doors and lifts, monsters removed. Its
# tic count is the map's walk. The agent has to find the way and fight, so it gets SLACK times the walk,
# never less than the tier's floor (the floors the generated levels use) and never more than CAP_MAX, three
# times the evaluation's 2,100 tics. A map is kept only if CAP_MAX still gives at least MIN_SLACK times its
# walk, i.e. the walk takes at most CAP_MAX / MIN_SLACK = 2,100 tics (about 15,000 units).
EVAL_TICKS = 2100
SLACK = 4.0
MIN_SLACK = 3.0
TICK_FLOOR = {1: 2100, 2: 2100, 3: 3150, 4: 4200}
CAP_MAX = 3 * EVAL_TICKS
MAX_WALK = CAP_MAX / MIN_SLACK


def tick_cap(walk_ticks: float, tier: int) -> int:
    """Tick cap for a pool map: SLACK x its scripted walk, at least the tier's floor and at most CAP_MAX,
    rounded up to whole seconds (35 tics)."""
    raw = max(TICK_FLOOR[tier], SLACK * float(walk_ticks))
    return int(min(CAP_MAX, 35 * math.ceil(raw / 35)))


def walk_fits(walk_ticks: float) -> bool:
    """Whether a map's walk leaves the agent at least MIN_SLACK times as long under CAP_MAX."""
    return float(walk_ticks) <= MAX_WALK


# ---- Manifest --------------------------------------------------------------------------------------------
def wad_path(entry: dict) -> Path:
    return ROOTS[entry["root"]] / entry["file"]


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[dict, ...]:
    data = json.loads(Path(path).read_text())
    return tuple(data["candidates"])


def load_manifest(path: str | os.PathLike | None = None) -> list[dict]:
    """Every candidate in the manifest (kept and rejected), as dicts."""
    return [dict(e) for e in _load(str(path or MANIFEST))]


def pool_maps(split: str = "train", path: str | os.PathLike | None = None, tiers=None, require_files: bool = True) -> list[dict]:
    """Kept maps of one split (or "all"), each with its resolved "wad" path. Maps whose WAD is not on disk are
    left out when require_files (the pool can be rebuilt with doomai.pool.obsidian)."""
    if split != "all" and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or 'all'")
    out = []
    for e in load_manifest(path):
        if e["decision"] != "keep" or (split != "all" and e["split"] != split):
            continue
        if tiers is not None and e["tier"] not in tiers:
            continue
        wad = wad_path(e)
        if require_files and not wad.exists():
            continue
        out.append(dict(e, wad=str(wad)))
    return out
