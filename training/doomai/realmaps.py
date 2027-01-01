"""Real community maps for practice and testing (training only; never shipped or committed).

The map packs are classic Doom II level sets from the idgames archive, downloaded into DOOM_WADS
(default ~/Projects/Python_Projects/doom-wads/<pack>/<file>.wad). They load on top of the Freedoom 2
IWAD the official wrapper uses, like Freedoom 1 does. Every fifth map of each pack (MAP05, MAP10, ...)
is held out for testing; the rest are practice maps.

Maps are left out when the sensors cannot cover them (over 2048 sectors), when they have no normal
exit (boss maps such as MAP30) or no way from the start to it, or when the player cannot move from the start.

    python -m doomai.realmaps       # list what is on disk
"""

from __future__ import annotations

import os
import struct
from functools import lru_cache
from pathlib import Path

WAD_ROOT = Path(os.environ.get("DOOM_WADS", Path.home() / "Projects/Python_Projects/doom-wads"))
PACKS = {
    "1monster": "1monster.wad",
    "scythe": "SCYTHE.WAD",
    "d2twid": "D2TWID.wad",
    "d2reload": "D2RELOAD.WAD",
    "requiem": "REQUIEM.WAD",
    "av": "AV.WAD",
    "scythe2": "scythe2.wad",
    # Left out: gd.wad (Gothic Deathmatch). Its exit lines sit in sealed rooms and are crossed by a scripted
    # voodoo doll, so the player cannot walk to an exit on any of its maps.
}
# Packs that only background validation plays, never practice or the spec test (python -m doomai.fetch_wads downloads them).
VALIDATION_PACKS = {
    "1klinecp": "1klinecp.wad", "d2ino": "D2INO.wad", "intercep": "intercep.wad", "ksutra": "ksutra.wad", "rebirth": "Rebirth1.wad",
    "reverie": "REVERIE.wad", "vigor": "Vigor.wad",
}
# Four maps of each, with a walk of 1,500 to 6,000 units to a normal exit and nothing that only opens when monsters die. One map of
# every pack comes before the second of any, so a shorter validation still covers all seven.
VALIDATION_MAPS = (
    ("1klinecp", "MAP17"), ("d2ino", "MAP05"), ("intercep", "MAP15"), ("ksutra", "MAP01"), ("rebirth", "MAP13"), ("reverie", "MAP02"), ("vigor", "MAP02"),
    ("1klinecp", "MAP21"), ("d2ino", "MAP02"), ("intercep", "MAP01"), ("ksutra", "MAP19"), ("rebirth", "MAP04"), ("reverie", "MAP01"), ("vigor", "MAP01"),
    ("1klinecp", "MAP03"), ("d2ino", "MAP18"), ("intercep", "MAP06"), ("ksutra", "MAP17"), ("rebirth", "MAP18"), ("reverie", "MAP14"), ("vigor", "MAP17"),
    ("1klinecp", "MAP08"), ("d2ino", "MAP01"), ("intercep", "MAP16"), ("ksutra", "MAP08"), ("rebirth", "MAP12"), ("reverie", "MAP05"), ("vigor", "MAP12"),
)
# Freedoom maps validation plays. The Freedoom 1 ones were practice maps until 2027-01-01: runs started before then have seen them.
FREEDOOM_HELD_OUT = ("E1M5", "E2M5", "E3M5", "E4M5", "MAP29", "MAP30", "MAP32")
NORMAL_EXITS = {11, 52, 197}  # switch, walk-over, Boom gun/switch exit (secret exits do not count)
MAX_SECTORS = 2048
BROKEN = {
    ("scythe2", "MAP31"),  # the player cannot move from the start
    # No way from the player start to an exit line (scripted or boss exits; doomai.envs.exithint finds no route).
    ("requiem", "MAP21"),
    ("av", "MAP30"),
}

# Doors or walls (sector tags 666 and 667) that the game opens only when certain monsters are dead: never practised on,
# because no practice level may require killing (AGENTS.md). Left out even where another way round may exist.
KILL_GATED = {
    "freedoom1/E1M8", "freedoom2/MAP07", "freedoom2/MAP11", "freedoom2/MAP27", "scythe/MAP07", "d2twid/MAP07", "d2twid/MAP31",
    "d2reload/MAP07", "d2reload/MAP32", "requiem/MAP07", "av/MAP07", "scythe2/MAP07",
}


def kill_gated(wad: str, map_name: str) -> bool:
    return f"{Path(wad).stem.lower()}/{map_name}" in KILL_GATED


def _lumps(path: Path):
    d = path.read_bytes()
    n, off = struct.unpack_from("<ii", d, 4)
    for i in range(n):
        o, s, name = struct.unpack_from("<ii8s", d, off + 16 * i)
        yield name.rstrip(b"\0").decode(errors="ignore"), d[o : o + s]


def _maps(path: Path) -> dict[str, dict]:
    out, current = {}, None
    for name, data in _lumps(path):
        if (name.startswith("MAP") and name[3:].isdigit()) or (len(name) == 4 and name[0] == "E" and name[2] == "M"):
            current = out.setdefault(name, {"sectors": 0, "exit": False})
        elif current is not None and name == "LINEDEFS":
            current["exit"] = any(struct.unpack_from("<H", data, 14 * k + 6)[0] in NORMAL_EXITS for k in range(len(data) // 14))
        elif current is not None and name == "SECTORS":
            current["sectors"] = len(data) // 26
        elif current is not None and name in ("BLOCKMAP", "ENDMAP"):
            current = None
    return out


def held_out(map_name: str) -> bool:
    """Every fifth map of a pack (MAP05, MAP10, ... or E1M5, E2M5, ...) is kept for testing, never practised on."""
    number = int(map_name[3:]) if map_name.upper().startswith("MAP") else int(map_name[1]) * 10 + int(map_name[3])
    return number % 5 == 0


@lru_cache(maxsize=1)
def catalog() -> list[dict]:
    """Every usable map on disk: pack, wad path, map name, sectors and its split (train or test)."""
    rows = []
    for pack, filename in PACKS.items():
        path = WAD_ROOT / pack / filename
        if not path.exists():
            continue
        for m, info in sorted(_maps(path).items()):
            if not info["exit"] or info["sectors"] > MAX_SECTORS or (pack, m) in BROKEN:
                continue
            rows.append({"pack": pack, "wad": str(path), "map": m, "sectors": info["sectors"], "split": "test" if held_out(m) else "train"})
    return rows


def practice_maps() -> list[tuple[str, str]]:
    return [(r["wad"], r["map"]) for r in catalog() if r["split"] == "train" and not kill_gated(r["wad"], r["map"])]


def freedoom_maps(names: list | None = None) -> list[tuple[str, str]]:
    """The Freedoom practice maps that come with vizdoom, or just those named (MAP01.. Freedoom 2, E1M1.. Freedoom 1)."""
    import vizdoom

    from doomai.worker import FREEDOOM1_MAPS, FREEDOOM_TRAIN_MAPS

    vz = Path(vizdoom.__file__).parent
    one, two = str(vz / "freedoom1.wad"), str(vz / "freedoom2.wad")
    if names:
        by_name = {**{f"MAP{k:02d}": (two, f"MAP{k:02d}") for k in range(1, 33)}, **{m: (one, m) for m in FREEDOOM1_MAPS}}
        maps = [by_name[m] for m in names]
    else:
        maps = [(two, f"MAP{k:02d}") for k in range(1, FREEDOOM_TRAIN_MAPS + 1)]
        maps += [(one, m) for m in FREEDOOM1_MAPS if m not in FREEDOOM_HELD_OUT] if Path(one).exists() else []
    return [m for m in maps if not kill_gated(*m)]


def validation_maps(count: int = len(VALIDATION_MAPS)) -> list[tuple[str, str]]:
    """(wad, map) of the first `count` community validation maps, without those of packs that are not on disk."""
    maps = [(WAD_ROOT / pack / VALIDATION_PACKS[pack], m) for pack, m in VALIDATION_MAPS[:count]]
    return [(str(wad), m) for wad, m in maps if wad.exists()]


def freedoom_held_out() -> list[tuple[str, str]]:
    import vizdoom

    vz = Path(vizdoom.__file__).parent
    return [(str(vz / ("freedoom1.wad" if m.startswith("E") else "freedoom2.wad")), m) for m in FREEDOOM_HELD_OUT]


def test_maps(per_pack: int = 0) -> list[dict]:
    """Held-out maps; with per_pack, only the first that many of each pack (a quick test)."""
    rows = [r for r in catalog() if r["split"] == "test"]
    if per_pack:
        seen: dict[str, int] = {}
        rows = [r for r in rows if seen.setdefault(r["pack"], 0) < per_pack and not seen.update({r["pack"]: seen[r["pack"]] + 1})]
    return rows


if __name__ == "__main__":
    rows = catalog()
    for pack in PACKS:
        rs = [r for r in rows if r["pack"] == pack]
        print(f"{pack:10s} {len(rs):3d} maps ({sum(r['split'] == 'train' for r in rs)} practice, {sum(r['split'] == 'test' for r in rs)} held out)")
    print(f"total {len(rows)}: {len(practice_maps())} practice, {len(test_maps())} held out, quick test {len(test_maps(1))}; validation only: {len(validation_maps())} of {len(VALIDATION_MAPS)}")
