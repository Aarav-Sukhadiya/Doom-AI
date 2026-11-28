"""Training-only exit hint for real maps: how far the player is from an exit, walking the map.

Generated levels get a progress hint from their solver (subgoals.py); real maps have no solver, so
nothing pointed at the exit and the agent never learned to look for one. This builds a graph from the
WAD (Doom binary format, as Freedoom and the community packs use): sectors are nodes, joined across
two-sided lines. Moves the map seems not to allow cost extra distance instead of being forbidden,
because stairs that rise, platforms and scripts change the map as it is played: a step up of more
than 24 units onto a sector nothing moves, or a gap too low to walk through, adds 1024 units; an
impassable line adds 4096. Drops cost nothing extra; teleport lines jump to their destination sector;
keys are ignored. An exit switch counts as reached from the neighbouring sectors within USE range.
Dijkstra from the exits gives each sector a distance, and the potential of a point is minus the
shortest way out of its sector:

    phi(p) = -min over the sector's exits and crossings j of (|p - m_j| + rest_j)

ShapedDoomEnv adds exit_hint * (phi_new - phi_old) / 64 to the reward. None of this reaches the agent.
"""

from __future__ import annotations

import heapq
import struct

import numpy as np

from doom_env.wad import map_lumps, read_wad

EXITS = {11, 51, 52, 124, 197, 198}
TELEPORTS = {39, 97, 125, 126}
MANUAL_DOORS = {1, 26, 27, 28, 31, 32, 33, 34, 117, 118}
STEP = 24.0
HEADROOM = 56.0
UNLIKELY = 1024.0  # extra distance for a step or gap the map seems not to allow
BLOCKED = 4096.0  # extra distance for an impassable line
USE_RANGE = 96.0


class ExitHint:
    def __init__(self, wad: str, map_name: str):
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
        lines = []
        for k in range(len(lumps["LINEDEFS"]) // 14):
            v1, v2, flags, special, ltag, sf, sb = struct.unpack_from("<HHHHHHH", lumps["LINEDEFS"], 14 * k)
            front = sides[sf] if sf != 0xFFFF and sf < len(sides) else -1
            back = sides[sb] if sb != 0xFFFF and sb < len(sides) else -1
            lines.append((verts[v1], verts[v2], flags, special, ltag, front, back))

        moving = np.zeros(n, bool)
        for a, b, flags, special, ltag, front, back in lines:
            if special and ltag:
                moving |= tag == ltag
            if special in MANUAL_DOORS or (special >= 0x2F80 and not ltag):
                for s in (front, back):
                    if s >= 0:
                        moving[s] = True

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
            if floor[dst] - floor[src] > STEP and not moving[dst]:
                cost += UNLIKELY
            return cost

        edges = [[] for _ in range(n)]  # src -> (dst, midpoint, extra cost)
        exits = [[] for _ in range(n)]  # sector -> exit points
        for a, b, flags, special, ltag, front, back in lines:
            mid = (a + b) / 2
            if special in EXITS:
                for s in (front, back):
                    if s >= 0:
                        exits[s].append(mid)
            if special in TELEPORTS and front >= 0:
                for dst in np.flatnonzero(tag == ltag) if ltag else []:
                    edges[front].append((int(dst), mid, 0.0))
            if front < 0 or back < 0 or front == back:
                continue
            edges[front].append((back, mid, extra(front, back, flags)))
            edges[back].append((front, mid, extra(back, front, flags)))
        for a, b, flags, special, ltag, front, back in lines:
            if front >= 0 and back >= 0 and front != back:
                mid = (a + b) / 2
                for s_in, s_out in ((front, back), (back, front)):
                    for e in exits[s_in]:
                        if np.hypot(*(e - mid)) <= USE_RANGE and not any(np.allclose(e, x) for x in exits[s_out]):
                            exits[s_out].append(e)

        dist = np.full(n, np.inf)
        heap = []
        for s in range(n):
            if exits[s]:
                dist[s] = min(float(np.hypot(*(self.centre[s] - e))) for e in exits[s])
                heap.append((dist[s], s))
        heapq.heapify(heap)
        into = [[] for _ in range(n)]  # dst -> (src, midpoint, extra): walk the graph backwards from the exits
        for src in range(n):
            for dst, mid, cost in edges[src]:
                into[dst].append((src, mid, cost))
        while heap:
            d, s = heapq.heappop(heap)
            if d > dist[s]:
                continue
            for src, mid, cost in into[s]:
                nd = d + cost + float(np.hypot(*(self.centre[s] - mid))) + float(np.hypot(*(mid - self.centre[src])))
                if nd < dist[src]:
                    dist[src] = nd
                    heapq.heappush(heap, (nd, src))
        self.dist = dist
        self.ways: list[np.ndarray] = []
        for s in range(n):
            rows = [(e[0], e[1], 0.0) for e in exits[s]]
            rows += [(m[0], m[1], cost + float(np.hypot(*(m - self.centre[t]))) + dist[t]) for t, m, cost in edges[s] if np.isfinite(dist[t])]
            self.ways.append(np.array(rows, np.float64) if rows else np.zeros((0, 3)))
        self.reachable = float(np.mean(np.isfinite(dist)))

    def potential(self, sector: int, x: float, y: float) -> float | None:
        """Minus the walking distance (map units) to the nearest exit, or None if unknown here."""
        if sector < 0 or sector >= len(self.ways) or not len(self.ways[sector]):
            return None
        w = self.ways[sector]
        return -float(np.min(np.hypot(w[:, 0] - x, w[:, 1] - y) + w[:, 2]))
