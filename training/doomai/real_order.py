"""How hard each real practice map is, so practice can open them from easy to hard (--ramp).

The figures are kept in real_order.json: "wad/map" -> [walk, monster_hp], the walking distance from the start to the
exit through the keys, and the hit points of the monsters met at the official skill. Measuring takes minutes, so the
workers only read the file; a map missing from it counts as the hardest.

    python -m doomai.real_order        # measure again, after adding a map pack
"""

from __future__ import annotations

import json
import multiprocessing as mp
import struct
from pathlib import Path

FILE = Path(__file__).with_name("real_order.json")


def key(wad: str, map_name: str) -> str:
    return f"{Path(wad).stem.lower()}/{map_name}"


def by_hardness(maps: list, figures: list) -> list:
    """`maps` from easy to hard: by the sum of their ranks in walk and in monster hit points. figures: (walk, hp) or None."""
    known = [f or (float("inf"), float("inf")) for f in figures]
    rank = lambda k: {v: r for r, v in enumerate(sorted({f[k] for f in known}))}  # noqa: E731
    walk, hp = rank(0), rank(1)
    order = sorted(range(len(maps)), key=lambda i: (walk[known[i][0]] / max(1, len(walk) - 1) + hp[known[i][1]] / max(1, len(hp) - 1), i))
    return [maps[i] for i in order]


def ordered(maps: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """(wad, map) pairs from easy to hard, from the measured file."""
    table = json.loads(FILE.read_text())
    return by_hardness(maps, [tuple(table[key(*m)]) if key(*m) in table else None for m in maps])


def opened(maps: list, scale: float, first: float = 0.1) -> list:
    """The easiest part of an ordered list: a tenth of it at scale 0, all of it at 1."""
    return maps[: max(1, round(len(maps) * (first + (1.0 - first) * min(1.0, max(0.0, scale)))))]


def measure(job: tuple[str, str]) -> tuple[str, list[float]]:
    from doomai.envs.exithint import MULTIPLAYER_ONLY, SKILL_BIT, ExitHint
    from doomai.pool.measure import MONSTERS
    from doomai.realmaps import _lumps

    wad, map_name = job
    walk, hp, current = ExitHint(wad, map_name).start_distance(), 0.0, None
    for name, data in _lumps(Path(wad)):
        if name.startswith("MAP") and name[3:].isdigit() or len(name) == 4 and name[0] == "E" and name[2] == "M":
            current = name
        elif name == "THINGS" and current == map_name:
            for k in range(len(data) // 10):
                *_xya, kind, flags = struct.unpack_from("<hhhhh", data, 10 * k)
                if kind in MONSTERS and flags & SKILL_BIT[3] and not flags & MULTIPLAYER_ONLY:
                    hp += MONSTERS[kind][1]
    return key(wad, map_name), [round(float(walk), 1), hp]


def main() -> None:
    from doomai.realmaps import freedoom_maps, practice_maps

    with mp.Pool(8) as pool:
        rows = dict(pool.imap_unordered(measure, freedoom_maps() + practice_maps()))
    FILE.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(rows[k])}" for k in sorted(rows)) + "\n}\n")
    print(f"{len(rows)} maps measured into {FILE.name}")


if __name__ == "__main__":
    main()
