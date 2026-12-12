"""Generate Obsidian candidate maps in batch mode with controlled, recorded settings.

Obsidian (https://github.com/dashodanger/Obsidian) is built from source outside the repo, console only:

    git clone https://github.com/dashodanger/Obsidian ~/Tools/obsidian && cd ~/Tools/obsidian
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCONSOLE_ONLY=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    ninja -C build                                      # also copies the binary to ~/Tools/obsidian/obsidian

Every candidate is one single-player Doom 2 map (MAP01) in Doom binary format for the Boom port, which the
Freedoom 2 IWAD the official wrapper loads can play. The settings of candidate i come from a random stream
seeded with i, drawn from the grid in SETTINGS, so the set is reproducible: Obsidian is deterministic for a
fixed seed once address-space randomisation is off (LuaJIT iterates tables keyed by pointers in address
order), so it runs under `setarch -R`, and once the seed comes before any "@module" switch (see MODULES).

    python -m doomai.pool.obsidian --count 1200 --procs 3
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from doomai.pool.manifest import CANDIDATE_DIR, OBSIDIAN_DIR

SEED_BASE = 100_000
THEMES = ("tech", "urban", "hell")
# Fixed for every candidate: one Doom 2 map for the Boom port (Doom binary format, nodes built), no prebuilt
# boss levels, no secrets (secret exits and secret-only routes are useless to us), no boss monsters,
# pistol start, and no sky generator or music swapper (they only add lumps).
FIXED = {
    "engine": "idtech_1",
    "game": "doom2",
    "port": "boom",
    "length": "single",
    "bool_prebuilt_levels": "0",
    "secrets": "none",
    "secret_monsters": "no",
    "bosses": "none",
    "bossesnormal": "no",
    "bool_pistol_starts": "1",
}
# Module switches go last on the command line: after "@module=..." Obsidian reads every later key=value as an
# option of that module, so a seed or theme given after it would be ignored.
MODULES = {"@sky_generator": "0", "@music_swapper": "0"}
# Varied per candidate (value, weight). Sizes are Obsidian's small to medium range (default 36): the
# evaluation caps a map at about 2,100 tics, about 16,000 units of walking.
SETTINGS = {
    "float_size": [(10, 2), (12, 3), (14, 3), (16, 3), (18, 2), (22, 2), (26, 1)],
    "keys": [("none", 3), ("few", 2), ("some", 3), ("more", 2), ("heaps", 1)],
    "switches": [("none", 2), ("few", 2), ("some", 1)],
    "float_mons": [(0.5, 2), (0.75, 2), (1.0, 3), (1.5, 2), (2.0, 1)],
    "health": [("normal", 3), ("bit_less", 2), ("less", 2), ("scarce", 1)],
    "ammo": [("normal", 3), ("bit_less", 2), ("less", 2)],
    "steepness": [("some", 1), ("more", 2), ("heaps", 2), ("mixed", 1)],
    "teleporters": [("none", 2), ("few", 2), ("some", 1)],
    "traps": [("none", 1), ("few", 2), ("some", 2), ("more", 1)],
    "cages": [("none", 2), ("few", 1), ("some", 1)],
    "outdoors": [("few", 1), ("some", 1), ("mixed", 1)],
    "caves": [("none", 2), ("few", 1), ("some", 1)],
    "liquids": [("none", 1), ("few", 1), ("some", 1)],
    "hallways": [("few", 1), ("some", 1), ("mixed", 1)],
    "bool_quiet_start": [("0", 2), ("1", 1)],
}


def settings_for(i: int) -> dict:
    """The Obsidian settings of candidate i (theme cycles so the three are equally common)."""
    rng = random.Random(f"obsidian-{i}")
    out = dict(FIXED, theme=THEMES[i % len(THEMES)], seed=str(SEED_BASE + i))
    for key, choices in SETTINGS.items():
        values, weights = zip(*choices)
        out[key] = str(rng.choices(values, weights)[0])
    return dict(out, **MODULES)


def wad_path(i: int) -> Path:
    return CANDIDATE_DIR / f"obs{i:04d}.wad"


def build(i: int, obsidian_dir: Path = OBSIDIAN_DIR, force: bool = False) -> dict:
    out = wad_path(i)
    cfg = settings_for(i)
    row = {"id": f"obs{i:04d}", "index": i, "settings": cfg, "file": out.name}
    if out.exists() and not force:
        return dict(row, ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log")
    cmd = ["nice", "-n", "15", "setarch", platform.machine(), "-R", str(obsidian_dir / "obsidian"),
           "--install", str(obsidian_dir), "--home", str(out.parent / ".home"), "--log", str(log), "--batch", str(out)]
    cmd += [f"{k}={v}" for k, v in cfg.items()]
    (out.parent / ".home").mkdir(exist_ok=True)
    r = subprocess.run(cmd, cwd=obsidian_dir, capture_output=True, text=True, timeout=600)
    ok = r.returncode == 0 and out.exists()
    if ok:
        log.unlink(missing_ok=True)
    elif out.exists():
        out.unlink()
    return dict(row, ok=ok)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=1200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--procs", type=int, default=3)
    p.add_argument("--obsidian", default=str(OBSIDIAN_DIR))
    p.add_argument("--force", action="store_true", help="rebuild candidates that already exist")
    args = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ids = range(args.start, args.start + args.count)
    rows = []
    with ThreadPoolExecutor(args.procs) as pool:
        for k, row in enumerate(pool.map(lambda i: build(i, Path(args.obsidian), args.force), ids)):
            rows.append(row)
            if k % 50 == 0 or not row["ok"]:
                print(f"{row['id']}: {'ok' if row['ok'] else 'FAILED'}", flush=True)
    index = CANDIDATE_DIR / "obsidian_candidates.jsonl"
    known = {}
    if index.exists():
        known = {json.loads(line)["id"]: json.loads(line) for line in index.read_text().splitlines() if line.strip()}
    known.update({r["id"]: r for r in rows})
    index.write_text("".join(json.dumps(known[k]) + "\n" for k in sorted(known)))
    print(f"{sum(r['ok'] for r in rows)} of {len(rows)} built; index in {index}")


if __name__ == "__main__":
    main()
