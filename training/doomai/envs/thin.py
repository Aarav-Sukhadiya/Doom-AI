"""Practice only: real maps with some or all of their monsters left out (--real-ramp).

thin_args() gives the engine arguments: "-nomonsters" for none, or "-file" with a small overlay WAD that repeats the one
map with fewer monsters in its THINGS lump. Everything else of the map stays as it is, and the original WAD is still the
one the sensors and the exit hint read. No practice map has a way out that needs a kill (realmaps.KILL_GATED), so leaving
monsters out never closes one.
"""

from __future__ import annotations

import struct
from contextlib import contextmanager

import vizdoom as vd

from doom_env.wad import MAP_LUMPS_DOOM, Lump, read_wad, write_wad

MONSTER_THINGS = {3004, 9, 65, 3001, 3002, 58, 3006, 3005, 69, 3003, 68, 71, 66, 67, 64, 16, 7, 84}
ALL_SKILLS = 7  # THINGS flag bits: easy, medium, hard


@contextmanager
def game_args(args: str):
    """Games created inside get these engine arguments. DoomEnv starts its game while it is being built, so there is no
    later moment to add them. Like wrapper.SKILL this is per process: only one thread may build games."""
    if not args:
        yield
        return
    plain = vd.DoomGame

    class Game(plain):
        def init(self):
            self.add_game_args(args)
            return super().init()

    vd.DoomGame = Game
    try:
        yield
    finally:
        vd.DoomGame = plain


def thin_args(wad: str, map_name: str, share: float, rng, path: str) -> str:
    """Engine arguments that keep `share` (0 to 1) of the map's monsters, chosen by rng. Writes the overlay to `path`
    when some but not all stay."""
    if share >= 1.0:
        return ""
    if share <= 0.0:
        return "-nomonsters"
    lumps = read_wad(wad)
    at = max(i for i, lump in enumerate(lumps) if lump.name == map_name.upper())  # the engine plays the last one
    out = [lumps[at]]
    for lump in lumps[at + 1 :]:
        if lump.name not in MAP_LUMPS_DOOM:
            break
        data = lump.data
        if lump.name == "THINGS":
            raw = bytearray(data)
            for k in range(len(raw) // 10):
                kind, flags = struct.unpack_from("<hh", raw, 10 * k + 6)
                if kind in MONSTER_THINGS and rng.random() >= share:
                    struct.pack_into("<h", raw, 10 * k + 8, flags & ~ALL_SKILLS)
            data = bytes(raw)
        out.append(Lump(lump.name, data))
    write_wad(path, out)
    return f"-file {path}"
