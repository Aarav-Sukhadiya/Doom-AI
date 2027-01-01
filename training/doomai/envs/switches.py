"""The switches near the player, from the map's own lines: what ShapedDoomEnv adds to the observation as obs["switches"].

The official sensors call a switch a wall; only its texture on the 80x60 screen gives it away, and trained agents walked up to
exit switches without ever turning to them. Every line that USE works from its front side counts (exit, gate, lift and floor switches),
except doors opened by hand, which the rays already show, and lines that only change the light. Doom-format, Hexen and UDMF maps.
Uses the map file, so it is not part of the competition's observation.
"""

from __future__ import annotations

import struct

import numpy as np

from doom_env.mapinfo import DOOM_NAMESPACES, parse_udmf, udmf_namespace
from doom_env.sensors import LevelGeometry, _segments_blocked
from doom_env.wad import map_lumps, read_wad

NUM_SWITCHES, SWITCH_FEATURES = 4, 7  # as in submission/doomobs.py, which says what each feature is; the dashboard imports this without it
SEEN_FROM = 1024.0  # map units, as far as the rays reach
USE_RANGE = 64.0  # Doom's USE reaches this far from the player's centre
# Doom and Boom line types worked with USE (xlat/base.txt in vizdoom.pk3; tests compare), without doors by hand and light changes.
DOOM_EXITS = frozenset({11, 51})
DOOM_SWITCHES = DOOM_EXITS | frozenset(
    (7, 9, 14, 15, 18, 20, 21, 23, 29, 41, 42, 43, 45, 49, 50, 55, *range(60, 72), 78, 99, 101, 102, 103, *range(111, 117), 122, 123, 127,
     *range(131, 138), 140, *range(158, 169), *range(174, 192), 195, 196, 203, 204, 205, 206, 209, 210, 211, 221, 222, 229, 230, 233, 234,
     237, 238, 241, 258, 259))
BOOM_GENERAL = (0x2F80, 0x8000)  # generalized types: the low three bits are the trigger, 2 and 3 a switch
HEXEN_EXITS = frozenset({74, 75, 243, 244})
HEXEN_DOORS = frozenset({10, 11, 12, 13, 14, 202, 249})  # with no tag: the door behind the line, opened by hand
HEXEN_LIGHTS = frozenset(range(109, 118)) | {232, 233, 234}


def _doom(special: int) -> bool:
    return special in DOOM_SWITCHES or (BOOM_GENERAL[0] <= special < BOOM_GENERAL[1] and special & 7 in (2, 3))


def _hexen(special: int, tag: int) -> bool:
    return special > 0 and special not in HEXEN_LIGHTS and not (special in HEXEN_DOORS and tag == 0)


def switch_lines(wad: str, map_name: str) -> list[tuple]:
    """(x1, y1, x2, y2, is an exit) of every switch line; USE works from the right of x1, y1 -> x2, y2."""
    lumps = map_lumps(read_wad(wad), map_name)
    out = []
    if "TEXTMAP" in lumps:
        text = lumps["TEXTMAP"].decode("utf-8", "replace")
        doom = udmf_namespace(text) in DOOM_NAMESPACES
        blocks = parse_udmf(text)
        at = [(float(v.get("x", 0.0)), float(v.get("y", 0.0))) for v in blocks.get("vertex", [])]
        for line in blocks.get("linedef", []):
            special = int(line.get("special", 0) or 0)
            if not line.get("playeruse") or not (_doom(special) if doom else _hexen(special, int(line.get("arg0", 0) or 0))):
                continue
            out.append((*at[int(line["v1"])], *at[int(line["v2"])], special in (DOOM_EXITS if doom else HEXEN_EXITS)))
        return out
    at = [struct.unpack_from("<hh", lumps["VERTEXES"], 4 * i) for i in range(len(lumps["VERTEXES"]) // 4)]
    data, hexen = lumps["LINEDEFS"], "BEHAVIOR" in lumps
    size = 16 if hexen else 14
    for i in range(len(data) // size):
        if hexen:
            v1, v2, flags, special, tag = struct.unpack_from("<HHHBB", data, size * i)
            found, leaves = (flags >> 10) & 7 == 1 and _hexen(special, tag), special in HEXEN_EXITS
        else:
            v1, v2, _flags, special = struct.unpack_from("<HHHH", data, size * i)
            found, leaves = _doom(special), special in DOOM_EXITS
        if found and max(v1, v2) < len(at):
            out.append((*at[v1], *at[v2], leaves))
    return out


class Switches:
    """view() after every decision; press() with the action before it is played, so that a switch once pressed is marked."""

    def __init__(self, wad: str, map_name: str):
        rows = np.array([r for r in switch_lines(wad, map_name) if r[:2] != r[2:4]], np.float64).reshape(-1, 5)
        self.p1, self.p2, self.exit = rows[:, :2], rows[:, 2:4], rows[:, 4] > 0
        self.reset()

    def reset(self) -> None:
        self.pressed = np.zeros(len(self.exit), bool)
        self.holding = False  # USE was down in the last decision: only a fresh press works
        self.ready = np.zeros(0, np.int64)  # the switches USE would work right now

    def view(self, x: float, y: float, angle: float, geometry: LevelGeometry) -> np.ndarray:
        """(NUM_SWITCHES, SWITCH_FEATURES), see doomobs: the switches in line of sight, whichever way the player faces, exits
        first and then the nearest."""
        out = np.zeros((NUM_SWITCHES, SWITCH_FEATURES), np.float32)
        self.ready = np.zeros(0, np.int64)
        if not len(self.exit):
            return out
        me, along = np.array([x, y]), self.p2 - self.p1
        w = me - self.p1
        length = np.hypot(*along.T)
        rim = np.minimum(0.5, 8.0 / length)  # aim a little inside the switch's edges
        near = self.p1 + along * np.clip((w * along).sum(1) / length**2, rim, 1 - rim)[:, None]
        to = near - me
        dist = np.hypot(*to.T)
        front = along[:, 0] * w[:, 1] - along[:, 1] * w[:, 0] < 0
        rows = np.flatnonzero(front & (dist <= SEEN_FROM) & (dist > 1.0))
        if not len(rows):
            return out
        lines = geometry.nearby(x, y, float(dist[rows].max()))
        lines = lines[geometry.sight_block[lines]]
        just_before = near[rows] - to[rows] / dist[rows, None]  # the switch's own wall must not hide it
        rows = rows[~_segments_blocked(me, just_before, geometry.p1[lines], geometry.p2[lines])]
        rows = rows[np.lexsort((dist[rows], ~self.exit[rows]))][:NUM_SWITCHES]
        a = np.radians(angle)
        c, s = np.cos(a), np.sin(a)
        ray = np.array([[USE_RANGE * c, USE_RANGE * s]])
        ready = np.array([_segments_blocked(me, me + ray, self.p1[k : k + 1], self.p2[k : k + 1])[0] for k in rows], bool)
        self.ready = rows[ready]
        n, d = len(rows), dist[rows]
        out[:n, 0] = 1.0
        out[:n, 1] = d / SEEN_FROM
        out[:n, 2] = (to[rows, 1] * c - to[rows, 0] * s) / d  # sine of the turn to it: positive is to the left, as for entities
        out[:n, 3] = (to[rows, 0] * c + to[rows, 1] * s) / d
        out[:n, 4], out[:n, 5], out[:n, 6] = ready, self.exit[rows], self.pressed[rows]
        return out

    def press(self, use: bool) -> bool:
        """Note the action about to be played; True if it presses an exit switch."""
        fresh = use and not self.holding
        self.holding = use
        if fresh:
            self.pressed[self.ready] = True
        return bool(fresh and self.exit[self.ready].any())


FACE_NEAR, FACE_FAR = 48.0, 192.0


def facing(view: np.ndarray) -> float:
    """0 to 1: how close to an exit switch in sight the player stands and how squarely it is faced. Only its change is rewarded, so
    turning to and fro or walking up twice earns nothing."""
    rows = view[(view[:, 0] > 0) & (view[:, 5] > 0)]
    if not len(rows):
        return 0.0
    close = np.clip((FACE_FAR - rows[:, 1] * SEEN_FROM) / (FACE_FAR - FACE_NEAR), 0.0, 1.0)
    return float((close * (1.0 + rows[:, 3]) / 2).max())
