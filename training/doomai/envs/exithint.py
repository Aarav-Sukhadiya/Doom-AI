"""Training-only exit hint for real maps: how far the player is from an exit, walking the map.

Generated levels get a progress hint from their solver (subgoals.py); real maps have no solver, so
nothing pointed at the exit and the agent never learned to look for one. This builds a graph from the
WAD (Doom binary format, as Freedoom and the community packs use). Every two-sided line is cut into
way points at most 128 units apart, each a point on both of its sides; within a sector the player walks
straight from point to point. Moves the map seems not to allow cost extra distance instead of being
forbidden, because stairs that rise, platforms and scripts change the map as it is played: a step up of
more than 24 units where neither sector moves, or a gap too low to walk through, adds 1024 units; an
impassable line adds 4096. Drops cost nothing extra; crossing a teleport line from the front jumps to its
destination thing; locked doors need their key, so the distance runs through the key first. An exit switch
counts as reached from the neighbouring sectors within USE range. Dijkstra from the exits gives every way
point a distance, and the potential of a point is minus the shortest way out from where it stands:

    phi(p) = -min over the exits and way points j of p's sector of (|p - m_j| + rest_j)

Because the way points sit on the lines themselves, phi barely changes when the player crosses a line
(routing via sector centres made it jump by hundreds to thousands of units at most crossings).

With keys: for each set of held key colours K, the way out may only enter a locked door sector whose
colour is in K, and a missing key counts as a way out whose remaining distance is the distance from
that key with the key held. So phi(p, K) runs through the nearest useful key when the exit is behind a
locked door, and picking up the key does not change phi (the shaping pays for getting closer, not for
the pickup itself). start_points() lists thing positions with their distance to the exit (no keys),
for practice starts nearer the exit.

With switches=True (--hint-switches) a barrier on the way that only a switch or a walk-over line elsewhere opens works like
a locked door, and that line like its key: phi runs through the line first, and `held` carries a bit (SWITCH_BIT up)
for every barrier that has moved since the game began. At most MAX_SWITCHES barriers per map (fewer when it has many
keys, none on the very largest maps), those on the way out first.

ShapedDoomEnv adds exit_hint * (phi_new - phi_old) / 64 to the reward. None of this reaches the agent.
"""

from __future__ import annotations

import heapq
import struct

import numpy as np

from doom_env.wad import map_lumps, read_wad

EXITS = {11, 51, 52, 124, 197, 198}
# Teleports the player can use (walk over or switch) that go to a destination thing in the tagged sector.
# 125, 126 and 264-269 teleport monsters only.
TELEPORTS = {39, 97, 174, 195, 207, 208, 209, 210}
LINE_TELEPORTS = {243, 244, 262, 263}  # Boom: to the other line with the same tag
# Tagged specials that never move the tagged sector's floor or ceiling: teleports (the tag marks the landing),
# light changes, and Boom transfers (light, friction, wind, fake heights, translucency, sky) and scrollers.
STILL = (TELEPORTS | LINE_TELEPORTS | {125, 126, 269}
         | {12, 13, 17, 35, 79, 80, 81, 104, 138, 139, 156, 157, 169, 170, 171, 172, 173, 192, 193, 194}
         | {213, 214, 215, 216, 217, 218, 223, 224, 225, 226, 227, 242, 250, 251, 252, 253, 254, 255, 260, 261, 271, 272})
STAIRS = {7, 8, 100, 127, 256, 257, 258, 259}  # build stairs: only the first step is tagged
# Boom generalized line types (p_spec.h): stairs 0x3000-0x33FF, lifts 0x3400-0x37FF, locked doors 0x3800-0x3BFF,
# doors 0x3C00-0x3FFF. (The real-maps branch read 0x3400 as stairs and 0x3C00 as locked doors, which made every
# Boom generalized door a lock and every generalized lift a staircase.)
BOOM_STAIRS = (0x3000, 0x3400)
BOOM_LOCKED = (0x3800, 0x3C00)
TELEPORT_DEST = 14
# Tick caps on real maps (practice, validation, the spec test and the watch tools; none uses a fixed cap): time to walk the route
# to the exit (through the keys) SLACK times over, for searching and fighting, plus a fixed allowance.
WALK_SPEED = 7.5  # map units per tic walking forward (the agent has no run button)
SLACK = 4.0
TICKS_BASE = 2100
TICKS_MIN, TICKS_MAX = 4200, 21000  # 2 to 10 minutes of game time
TICKS_NEAR_MIN = 2100  # practice starts near the exit may get less
TICKS_NO_ROUTE = 8400
PORTAL_LEN = 128.0  # two-sided lines are cut into way points at most this far apart
MANUAL_DOORS = {1, 26, 27, 28, 31, 32, 33, 34, 117, 118}
STEP = 24.0
HEADROOM = 56.0
UNLIKELY = 1024.0  # extra distance for a step or gap the map seems not to allow
BLOCKED = 4096.0  # extra distance for an impassable line
USE_RANGE = 96.0
RED, BLUE, YELLOW = 1, 2, 4  # key colour bits; card and skull of a colour open the same doors
KEY_THINGS = {13: RED, 38: RED, 5: BLUE, 40: BLUE, 6: YELLOW, 39: YELLOW}
LOCKED_MANUAL = {26: BLUE, 27: YELLOW, 28: RED, 32: BLUE, 33: RED, 34: YELLOW}  # door sector behind the line
LOCKED_REMOTE = {99: BLUE, 133: BLUE, 134: RED, 135: RED, 136: YELLOW, 137: YELLOW}  # tagged door sectors
BOOM_LOCK = {1: RED, 2: BLUE, 3: YELLOW, 4: RED, 5: BLUE, 6: YELLOW, 7: RED | BLUE | YELLOW}
MAX_SWITCHES = 3  # barriers per map the hint leads to the switch of
MAX_BITS = 4  # key colours and barriers together: each one doubles the fields to work out, up to 16
MAX_DETOUR = 4.0  # a way through the switches longer than this (plus one BLOCKED) is a misread map: keep the plain hint
MAX_POINTS = 8000  # way points above which a map keeps the plain hint: working out its barriers takes too long
SWITCH_BIT = 8  # first bit after the key colours
SPOT_ROOM = 24.0  # near_spots: free floor around a spot (the player's radius is 16)
MULTIPLAYER_ONLY = 16
SKILL_BIT = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4}  # THINGS flag bit for the skill a thing appears on
# Pickups and deathmatch starts: their positions are open floor the player fits on. Player starts are left
# out: a map may hide extra player 1 starts (voodoo dolls) in sealed rooms, some beside the exit line.
PICKUP_THINGS = {11, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2010, 2011, 2012, 2013, 2014, 2015,
                2018, 2019, 2022, 2023, 2024, 2025, 2026, 2045, 2046, 2047, 2048, 2049, 8, 17}


def held_colours(key_vitals) -> int:
    """Colour bits from the six key flags of the vitals (blue, yellow, red card, then skulls)."""
    k = [float(v) > 0.5 for v in key_vitals]
    return (BLUE if k[0] or k[3] else 0) | (YELLOW if k[1] or k[4] else 0) | (RED if k[2] or k[5] else 0)


class ExitHint:
    def __init__(self, wad: str, map_name: str, skill: int = 3, switches: bool = False):
        lumps = map_lumps(read_wad(wad), map_name)
        if "LINEDEFS" not in lumps or "TEXTMAP" in lumps or "BEHAVIOR" in lumps:
            raise ValueError("exit hint needs a Doom-format binary map")
        verts = np.array([struct.unpack_from("<hh", lumps["VERTEXES"], 4 * i) for i in range(len(lumps["VERTEXES"]) // 4)], np.float64)
        sides = [struct.unpack_from("<H", lumps["SIDEDEFS"], 30 * i + 28)[0] for i in range(len(lumps["SIDEDEFS"]) // 30)]
        sec = lumps["SECTORS"]
        n = len(sec) // 26
        floor = np.array([struct.unpack_from("<h", sec, 26 * i)[0] for i in range(n)], np.float64)
        ceil = np.array([struct.unpack_from("<h", sec, 26 * i + 2)[0] for i in range(n)], np.float64)
        tag = np.array([struct.unpack_from("<h", sec, 26 * i + 24)[0] for i in range(n)])
        flat = [sec[26 * i + 4 : 26 * i + 12] for i in range(n)]
        lines = []
        for k in range(len(lumps["LINEDEFS"]) // 14):
            v1, v2, flags, special, ltag, sf, sb = struct.unpack_from("<HHHHHHH", lumps["LINEDEFS"], 14 * k)
            front = sides[sf] if sf != 0xFFFF and sf < len(sides) else -1
            back = sides[sb] if sb != 0xFFFF and sb < len(sides) else -1
            lines.append((verts[v1], verts[v2], flags, special, ltag, front, back))

        # Kept for doomai.pool (map measurements and the scripted route walk).
        self.lines, self.floor, self.ceil, self.tag = lines, floor, ceil, tag
        moving = np.zeros(n, bool)
        self.moving = moving
        for a, b, flags, special, ltag, front, back in lines:
            if special and ltag and special not in STILL and special not in EXITS:
                moving |= tag == ltag
            if special in MANUAL_DOORS or (special >= 0x2F80 and not ltag):
                for s in (front, back):
                    if s >= 0:
                        moving[s] = True
        # Stairs a switch or line builds: the engine finds the steps after the tagged first one as the sector
        # behind a two-sided line whose front is the previous step, with the same floor flat.
        group = np.zeros(n, np.int64)  # the tag whose switch or walk-over line moves a sector (0: none)
        for a, b, flags, special, ltag, front, back in lines:
            if special and ltag and special not in STILL and special not in EXITS:
                group[tag == ltag] = ltag
        step_after = [[] for _ in range(n)]
        for a, b, flags, special, ltag, front, back in lines:
            if front >= 0 and back >= 0 and front != back:
                step_after[front].append(back)
        for a, b, flags, special, ltag, front, back in lines:
            if ltag and (special in STAIRS or BOOM_STAIRS[0] <= special < BOOM_STAIRS[1]):
                todo = list(np.flatnonzero(tag == ltag))
                while todo:
                    cur = todo.pop()
                    for nxt in step_after[cur]:
                        if not moving[nxt] and flat[nxt] == flat[cur]:
                            moving[nxt] = True
                            group[nxt] = ltag
                            todo.append(nxt)
        for a, b, flags, special, ltag, front, back in lines:
            if back >= 0 and (special in MANUAL_DOORS or (special >= 0x2F80 and not ltag)):
                group[back] = 0  # opened by hand, right there

        pts = [[] for _ in range(n)]
        for a, b, *_rest in lines:
            for s in _rest[3:5]:
                if s >= 0:
                    pts[s] += [a, b]
        self.centre = np.array([np.mean(p, 0) if p else (0.0, 0.0) for p in pts])

        def extra(src: int, dst: int, flags: int) -> float:
            cost = BLOCKED if flags & 1 else 0.0
            opening = min(ceil[src], ceil[dst]) - max(floor[src], floor[dst])
            if opening < HEADROOM and not (moving[src] or moving[dst]):
                cost += UNLIKELY
            if floor[dst] - floor[src] > STEP and not (moving[dst] or moving[src]):  # a lift or rising floor carries the player up
                cost += UNLIKELY
            return cost

        def barrier(src: int, dst: int) -> int:
            """The tag that has to move before the player can go from src to dst, 0 if none does."""
            shut = min(ceil[src], ceil[dst]) - max(floor[src], floor[dst]) < HEADROOM or floor[dst] - floor[src] > STEP
            return int(group[dst] or group[src]) if shut else 0

        lock = np.zeros(n, np.int64)  # colour bits needed to enter each sector
        for a, b, flags, special, ltag, front, back in lines:
            colour, behind = LOCKED_MANUAL.get(special, 0), True
            if not colour and special in LOCKED_REMOTE:
                colour, behind = LOCKED_REMOTE[special], False
            if not colour and BOOM_LOCKED[0] <= special < BOOM_LOCKED[1]:
                colour, behind = BOOM_LOCK.get((special & 0x01C0) >> 6, 0), (special & 7) in (6, 7)
            if not colour:
                continue
            if behind and back >= 0:
                lock[back] |= colour
            elif not behind and ltag:
                lock[tag == ltag] |= colour
        self.lock = lock
        self.keys: list[tuple[int, float, float]] = []  # (colour, x, y)
        self.things: list[tuple[float, float]] = []
        arrivals = []  # teleport destination things
        self.start: tuple[float, float] | None = None
        thing_data = lumps.get("THINGS", b"")
        for k in range(len(thing_data) // 10):
            x, y, _angle, ttype, tflags = struct.unpack_from("<hhhhh", thing_data, 10 * k)
            if ttype == TELEPORT_DEST:
                arrivals.append((float(x), float(y)))
            if ttype == 1:  # the last player 1 start is the player; earlier ones are voodoo dolls
                self.start = (float(x), float(y))
            if tflags & MULTIPLAYER_ONLY or not tflags & SKILL_BIT.get(skill, 2):
                continue
            if ttype in KEY_THINGS:
                self.keys.append((KEY_THINGS[ttype], float(x), float(y)))
            if ttype in PICKUP_THINGS or ttype in KEY_THINGS:
                self.things.append((float(x), float(y)))

        # Sector outlines for point-in-sector tests (even-odd crossings, one entry per sector a line bounds).
        seg_sec, seg = [], []
        for a, b, _flags, _special, _ltag, front, back in lines:
            for sct in {front, back} - {-1}:
                seg_sec.append(sct)
                seg.append((a[0], a[1], b[0], b[1]))
        self._seg_sec = np.array(seg_sec, np.int64)
        # Every line with its front (right) and back sector, for points no outline contains (broken sectors).
        self._line_seg = np.array([(a[0], a[1], b[0], b[1]) for a, b, *_r in lines], np.float64).reshape(-1, 4)
        self._line_side = np.array([(f, bk) for *_r, f, bk in lines], np.int64).reshape(-1, 2)
        self._seg = np.array(seg, np.float64).reshape(-1, 4)

        exits = [[] for _ in range(n)]  # sector -> exit points
        for a, b, flags, special, ltag, front, back in lines:
            if special in EXITS:
                mid = (a + b) / 2
                for sct in (front, back):
                    if sct >= 0:
                        exits[sct].append(mid)
        for a, b, flags, special, ltag, front, back in lines:
            if front >= 0 and back >= 0 and front != back:
                mid = (a + b) / 2
                for s_in, s_out in ((front, back), (back, front)):
                    for e in exits[s_in]:
                        if np.hypot(*(e - mid)) <= USE_RANGE and not any(np.allclose(e, x) for x in exits[s_out]):
                            exits[s_out].append(e)

        # Way points: every two-sided line is cut into pieces of at most PORTAL_LEN, and each piece's
        # middle is a point on both of its sides. Distances are measured point to point, so the hint
        # changes smoothly when the player crosses a line (routing via sector centres jumped by up to
        # thousands of units at a crossing, and the per-decision clip then ate most of it).
        px, py, psec = [], [], []
        cross_in: list[list[tuple[int, float]]] = []  # state -> (predecessor state, extra cost)

        def state(x: float, y: float, sct: int) -> int:
            px.append(x)
            py.append(y)
            psec.append(sct)
            cross_in.append([])
            return len(px) - 1

        barriers: dict[tuple[int, int], int] = {}  # (from way point, to way point) -> the tag that has to move first
        teleports = []  # (state on the entry side, destination sector, arrival point or None for the dest thing)
        for i, (a, b, flags, special, ltag, front, back) in enumerate(lines):
            two_sided = front >= 0 and back >= 0 and front != back
            tele = (special in TELEPORTS or special in LINE_TELEPORTS) and front >= 0 and ltag
            if not two_sided and not tele:
                continue
            pieces = max(1, int(np.ceil(np.hypot(*(b - a)) / PORTAL_LEN)))
            for t in (np.arange(pieces) + 0.5) / pieces:
                x, y = a + t * (b - a)
                f = state(x, y, front)
                if two_sided:
                    k = state(x, y, back)
                    if not tele:  # crossing a teleport line from the front teleports instead
                        cross_in[k].append((f, extra(front, back, flags)))
                    cross_in[f].append((k, extra(back, front, flags)))
                    if switches:
                        barriers.update({pair: t for pair, t in (((f, k), barrier(front, back)), ((k, f), barrier(back, front))) if t})
                if tele and special in TELEPORTS:
                    for dst in np.flatnonzero(tag == ltag):
                        teleports.append((f, int(dst), None))
                elif tele:
                    for j, (a2, b2, _f2, _s2, ltag2, front2, back2) in enumerate(lines):
                        if j != i and ltag2 == ltag:
                            for dst in {front2, back2} - {-1}:
                                teleports.append((f, int(dst), tuple((a2 + b2) / 2)))
        tele_in: dict[int, list[int]] = {}
        for f, dst, spot in teleports:
            if spot is None:
                found = [p for p in arrivals if self.locate(*p) == dst]
                spot = found[0] if found else self.centre[dst]
            tele_in.setdefault(state(spot[0], spot[1], dst), []).append(f)

        # Sectors the player can get to from its start at all (two-sided lines and teleports, whatever the
        # cost). Keys and practice-start spots elsewhere (sealed voodoo-doll rooms, scripted areas) are dropped.
        near = [set() for _ in range(n)]
        for a, b, flags, special, ltag, front, back in lines:
            if front >= 0 and back >= 0 and front != back:
                near[front].add(back)
                near[back].add(front)
        for f, dst, _spot in teleports:
            near[psec[f]].add(dst)
        self.connected = np.ones(n, bool)
        first = self.locate(*self.start) if self.start is not None else -1
        if first >= 0:
            self.connected[:] = False
            self.connected[first] = True
            todo = [first]
            while todo:
                for t in near[todo.pop()]:
                    if not self.connected[t]:
                        self.connected[t] = True
                        todo.append(t)
            ok = lambda x, y: self.connected[self.locate(x, y)] if self.locate(x, y) >= 0 else False  # noqa: E731
            self.keys = [k for k in self.keys if ok(k[1], k[2])]
            self.things = [t for t in self.things if ok(*t)]

        self.n = n
        self.exits = exits
        self._px, self._py, self._psec = np.array(px, np.float64), np.array(py, np.float64), np.array(psec, np.int64)
        self._members = [np.flatnonzero(self._psec == sct) for sct in range(n)]
        self._cross_in = cross_in
        self._tele_in = tele_in
        self._fields: dict[int, tuple[np.ndarray, list]] = {}
        self._next: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._sources: dict[int, list] = {}
        # Straight walks between way points of a sector are allowed unless _vis says otherwise: doomai.pool adds
        # corner points and line-of-sight masks for non-convex sectors (sector -> member x member bool matrix).
        self._vis: dict[int, np.ndarray] = {}
        self._vis_pos = np.zeros(len(px), np.int64)
        self._key_sector: list[int] | None = None
        self._need: dict[tuple[int, int], int] = {}  # switches: crossings that need a barrier's bit in `held`
        self.switch_points: list[tuple[int, float, float]] = []  # (bit, x, y) of the lines that open them
        self.switch_sectors: dict[int, np.ndarray] = {}  # bit -> the sectors that move
        if barriers and first >= 0 and len(px) <= MAX_POINTS:
            self._add_switches(barriers, group)
        dist, _ = self._field(RED | BLUE | YELLOW)
        self.dist = dist
        self.ways = self._field(RED | BLUE | YELLOW)[1]
        self.reachable = float(np.mean(np.isfinite(dist)))

    def locate(self, x: float, y: float) -> int:
        """The sector containing (x, y), or -1. A point exactly on a line (player starts sometimes are) is
        nudged a few units until it falls inside one."""
        for dx, dy in ((0, 0), (2, 1), (-2, -1), (1, -2), (-1, 2), (4, 3), (-4, -3), (3, -4), (-3, 4)):
            s = self._locate(x + dx, y + dy)
            if s >= 0:
                return s
        # Not inside any outline (a sector left unclosed): like the engine's BSP, take the side of the nearest line.
        x1, y1, x2, y2 = self._line_seg.T
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        k = int(np.argmin(np.hypot(x1 + t * dx - x, y1 + t * dy - y)))
        left = dx[k] * (y - y1[k]) - dy[k] * (x - x1[k]) > 0
        side = self._line_side[k]
        return int(side[1] if left and side[1] >= 0 else side[0])

    def _locate(self, x: float, y: float) -> int:
        x1, y1, x2, y2 = self._seg.T
        spans = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside = np.flatnonzero(np.bincount(self._seg_sec[spans & (xint > x)], minlength=len(self.centre)) % 2 == 1)
        return int(inside[0]) if len(inside) else -1

    def _sector_of(self, x: float, y: float) -> int:
        """The sector holding a thing; the nearest sector centre if no outline contains it."""
        s = self.locate(x, y)
        return s if s >= 0 else int(np.argmin(np.hypot(self.centre[:, 0] - x, self.centre[:, 1] - y)))

    def _field(self, held: int) -> tuple[np.ndarray, list]:
        """Distance to the way out for every sector (from its centre), and per sector the rows
        (x, y, remaining) that potential() minimises over, when holding the key colours `held`."""
        if held in self._fields:
            return self._fields[held]
        n, centre = self.n, self.centre
        sources = [[] for _ in range(n)]  # sector -> (x, y, remaining distance from that point)
        for s in range(n):
            for e in self.exits[s]:
                sources[s].append((e[0], e[1], 0.0))
        if self._key_sector is None:
            self._key_sector = [self._sector_of(x, y) for _c, x, y in self.keys + self.switch_points]
        for (colour, x, y), ks in zip(self.keys + self.switch_points, self._key_sector):
            if colour & held:
                continue
            rest = self.potential(ks, x, y, held | colour)
            if rest is not None:
                sources[ks].append((x, y, -rest))
        R, nxt = self._dijkstra(sources, held)
        dist = np.full(n, np.inf)
        ways: list[np.ndarray] = []
        px, py, members = self._px, self._py, self._members
        for s in range(n):
            m = members[s][np.isfinite(R[members[s]])]
            rows = np.concatenate([np.array(sources[s], np.float64).reshape(-1, 3), np.stack([px[m], py[m], R[m]], 1)])
            ways.append(rows)
            if len(rows):
                dist[s] = float(np.min(np.hypot(rows[:, 0] - centre[s, 0], rows[:, 1] - centre[s, 1]) + rows[:, 2]))
        self._fields[held] = (dist, ways)
        self._next[held] = (R, nxt)
        self._sources[held] = sources
        return dist, ways

    def _dijkstra(self, sources: list, held: int, closed=None) -> tuple[np.ndarray, np.ndarray]:
        """Remaining distance R of every way point to the nearest source (per sector, rows (x, y, remaining)) and
        the next way point on that shortest way (-1: the way ends at a source in the point's own sector).
        Sectors in `closed` cannot be entered, like a sector locked to a key not held."""
        allowed = (self.lock & ~held) == 0
        if closed:
            allowed = allowed.copy()
            allowed[list(closed)] = False
        px, py, psec, members = self._px, self._py, self._psec, self._members
        n = self.n
        R = np.full(len(px), np.inf)
        nxt = np.full(len(px), -1)  # the next way point on the shortest way out (-1: a source)
        for s in range(n):
            if sources[s] and len(members[s]):
                m = members[s]
                src = np.array(sources[s], np.float64)
                d = np.hypot(px[m, None] - src[None, :, 0], py[m, None] - src[None, :, 1]) + src[None, :, 2]
                if s in self._vis:  # doomai.pool: only way points the source can see in a non-convex sector
                    d = np.where(np.stack([self._visible_from(s, sx, sy) for sx, sy, _r in sources[s]], 1), d, np.inf)
                R[m] = np.min(d, axis=1)
        heap = [(float(R[i]), int(i)) for i in np.flatnonzero(np.isfinite(R))]
        heapq.heapify(heap)
        done = np.zeros(len(px), bool)
        while heap:
            d, u = heapq.heappop(heap)
            if done[u] or d > R[u]:
                continue
            done[u] = True
            t = psec[u]
            m = members[t]  # walking within the sector (also inside a locked one the player is already in)
            cand = d + np.hypot(px[m] - px[u], py[m] - py[u])
            better = cand < R[m]
            if t in self._vis:
                better &= self._vis[t][self._vis_pos[u]]
            for v, c in zip(m[better], cand[better]):
                R[v] = c
                nxt[v] = u
                heapq.heappush(heap, (float(c), int(v)))
            if not allowed[t]:
                continue  # nobody may enter a sector locked to keys not held
            for v, cost in self._cross_in[u]:
                if self._need and self._need.get((v, u), 0) & ~held:
                    continue  # a barrier its switch has not opened yet
                if d + cost < R[v]:
                    R[v] = d + cost
                    nxt[v] = u
                    heapq.heappush(heap, (R[v], v))
            for v in self._tele_in.get(u, ()):
                if d < R[v]:
                    R[v] = d
                    nxt[v] = u
                    heapq.heappush(heap, (d, v))
        return R, nxt

    def _add_switches(self, barriers: dict, group: np.ndarray) -> None:
        """Choose the barriers that stand on the way out, or on the way to a key or to another barrier's switch, and make
        each one need its switch. Changes nothing when that leaves no sensible way out."""
        lines_of: dict[int, list] = {}
        for a, b, _flags, special, ltag, front, back in self.lines:
            if special and ltag and front >= 0 and special not in STILL and special not in EXITS and self.connected[front]:
                mid = (a + b) / 2
                lines_of.setdefault(int(ltag), []).append((float(mid[0]), float(mid[1]), front))

        def passed(sources: list) -> list[int]:
            """Tags of the barriers on the shortest way from the start to `sources`, nearest the start first."""
            R, nxt = self._dijkstra(sources, RED | BLUE | YELLOW)
            m = self._members[self.locate(*self.start)]
            m = m[np.isfinite(R[m])]
            if not len(m):
                return []
            u = int(m[np.argmin(np.hypot(self._px[m] - self.start[0], self._py[m] - self.start[1]) + R[m])])
            out = []
            while nxt[u] >= 0:
                t = barriers.get((u, int(nxt[u])), 0)
                if t in lines_of and t not in out:
                    out.append(t)
                u = int(nxt[u])
            return out

        def at(points: list) -> list:
            rows = [[] for _ in range(self.n)]
            for x, y, s in points:
                rows[s].append((x, y, 0.0))
            return rows

        limit = min(MAX_SWITCHES, MAX_BITS - len({c for c, _x, _y in self.keys}))
        found = passed([[(e[0], e[1], 0.0) for e in self.exits[s]] for s in range(self.n)])
        for _colour, x, y in self.keys:
            found += [t for t in passed(at([(x, y, self._sector_of(x, y))])) if t not in found]
        for t in found:  # grows while it runs: a switch may stand behind another barrier
            if found.index(t) < limit:
                found += [o for o in passed(at(lines_of[t])) if o not in found]
        before = self.start_distance()
        for cache in (self._fields, self._next, self._sources):
            cache.clear()
        self._key_sector = None
        bits = {t: SWITCH_BIT << i for i, t in enumerate(found[:limit])}
        if not bits:
            return
        self._need = {pair: bits[t] for pair, t in barriers.items() if t in bits}
        self.switch_points = [(bit, x, y) for t, bit in bits.items() for x, y, _s in lines_of[t]]
        self.switch_sectors = {bit: np.flatnonzero(group == t) for t, bit in bits.items()}
        after = self.start_distance()
        if after is None or before is None or after > MAX_DETOUR * before + BLOCKED:
            self._need, self.switch_points, self.switch_sectors = {}, [], {}
            self._key_sector = None
            for cache in (self._fields, self._next, self._sources):
                cache.clear()

    def _solid(self) -> np.ndarray:
        """Lines the player cannot simply walk over: walls, impassable lines, high steps and low gaps."""
        if not hasattr(self, "_solid_mask"):
            f, b = self._line_side.T
            fl, ce = self.floor, self.ceil
            shut = (np.minimum(ce[f], ce[b]) - np.maximum(fl[f], fl[b]) < HEADROOM) | (np.abs(fl[f] - fl[b]) > STEP)
            self._solid_mask = (f < 0) | (b < 0) | shut | np.array([bool(ln[2] & 1) for ln in self.lines])
        return self._solid_mask

    def _clear_walk(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Whether the straight walk crosses no one-sided or impassable line (a point on one does not count)."""
        hard = (self._line_side.min(1) < 0) | np.array([bool(ln[2] & 1) for ln in self.lines])
        ax, ay, bx, by = self._line_seg[hard].T
        side = lambda px, py: (bx - ax) * (py - ay) - (by - ay) * (px - ax)  # noqa: E731
        dx, dy = x1 - x0, y1 - y0
        a, b = dx * (ay - y0) - dy * (ax - x0), dx * (by - y0) - dy * (bx - x0)
        return not bool(np.any((side(x0, y0) * side(x1, y1) < -1e-6) & (a * b < -1e-6)))

    def near_spots(self, held: int, low: float, high: float, rng, count: int = 8) -> list[tuple[float, float, float]]:
        """Up to `count` places (x, y, distance left) on open floor whose way out, holding `held`, is low to high units long:
        halfway between two way points of a route, with room for the player and, for the first few steps, no wall across it."""
        self._field(held)
        R, nxt = self._next[held]
        ok = np.flatnonzero(np.isfinite(R) & (R <= high) & (nxt >= 0))
        ok = ok[(self._psec[ok] == self._psec[nxt[ok]]) & self.connected[self._psec[ok]]]
        solid = self._line_seg[self._solid()]
        x1, y1, x2, y2 = solid.T
        dx, dy = x2 - x1, y2 - y1
        out = []
        for u in rng.permutation(ok)[:200]:
            v = int(nxt[u])
            x, y = (self._px[u] + self._px[v]) / 2, (self._py[u] + self._py[v]) / 2
            left = float(R[u] + R[v]) / 2
            s = int(self._psec[u])
            if not low <= left <= high or self.ceil[s] - self.floor[s] < HEADROOM:
                continue
            t = np.clip(((x - x1) * dx + (y - y1) * dy) / np.maximum(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
            if np.min(np.hypot(x1 + t * dx - x, y1 + t * dy - y), initial=np.inf) < SPOT_ROOM or self.locate(x, y) != s:
                continue
            here, clear = (x, y), True
            for _ in range(8):
                there = (self._px[v], self._py[v])
                clear = clear and self._clear_walk(*here, *there)
                here, v = there, int(nxt[v])
                if v < 0 or not clear:
                    break
            if clear:
                out.append((float(x), float(y), left))
                if len(out) >= count:
                    break
        return out

    def _visible_from(self, sector: int, x: float, y: float) -> np.ndarray:
        """Which way points of `sector` (members order) can be walked to straight from (x, y)."""
        return np.ones(len(self._members[sector]), bool)

    def start_distance(self) -> float | None:
        """Walking distance from the player start to an exit, through the keys it needs (None if unknown)."""
        if self.start is None:
            return None
        s = self.locate(*self.start)
        everything = RED | BLUE | YELLOW | sum(self.switch_sectors)
        for held in (0, everything):  # with every key if the keys cannot be reached
            phi = self.potential(s, *self.start, held) if s >= 0 else None
            if phi is not None:
                return -phi
        return None

    def ticks(self, distance: float | None = None, low: int = TICKS_MIN) -> int:
        """A tick cap that fits the map: SLACK times the walk from the start (or from `distance`) plus a base."""
        d = self.start_distance() if distance is None else distance
        if d is None:
            return TICKS_NO_ROUTE
        return int(np.clip(TICKS_BASE + SLACK * d / WALK_SPEED, low, TICKS_MAX))

    def route(self, x: float, y: float, held: int = RED | BLUE | YELLOW) -> list[tuple[float, float, int, float]]:
        """The way points (x, y, sector, remaining) of the shortest way out from (x, y): for tests and debugging."""
        s = self.locate(x, y)
        if s < 0:
            return []
        self._field(held)
        R, nxt = self._next[held]
        m = self._members[s]
        m = m[np.isfinite(R[m])]
        if not len(m):
            return []
        u = int(m[np.argmin(np.hypot(self._px[m] - x, self._py[m] - y) + R[m])])
        out = []
        while u >= 0 and len(out) < 100000:
            out.append((float(self._px[u]), float(self._py[u]), int(self._psec[u]), float(R[u])))
            u = int(nxt[u])
        return out

    def potential(self, sector: int, x: float, y: float, held: int = RED | BLUE | YELLOW) -> float | None:
        """Minus the walking distance (map units) to the nearest exit, through the keys still needed
        when holding the colours `held` (default: all keys, i.e. locks ignored), or None if unknown here."""
        if sector < 0 or sector >= self.n:
            return None
        _, ways = self._field(held)
        w = ways[sector]
        if not len(w):
            return None
        return -float(np.min(np.hypot(w[:, 0] - x, w[:, 1] - y) + w[:, 2]))

    def start_points(self, locate) -> list[tuple[float, float, float]]:
        """(x, y, distance to the exit holding no keys) for every pickup or start thing with a known way out."""
        out = []
        for x, y in self.things:
            phi = self.potential(locate(x, y), x, y, 0)
            if phi is not None:
                out.append((x, y, -phi))
        return out
