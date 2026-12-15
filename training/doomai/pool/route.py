"""Routes on real maps for the pool: start -> keys -> locked doors -> exit, and paths to any point.

Built on doomai.envs.exithint.ExitHint (way points on every two-sided line, Dijkstra with keys as extra goals,
extra cost for steps and gaps the map seems not to allow). The pool needs a little more than the exit hint:

- path(): the way points of the current shortest way out, ending at the exit or key it leads to, so a
  scripted walk can follow it;
- path_to(): the same toward any set of points (a switch that opens a barrier);
- ban(): forbid one crossing (the walk could not get through it) and plan again;
- legs(): the route from the start leg by leg (each key, then the exit), with its length, the crossings
  that cost extra and the sectors it passes, for the static measurements.
"""

from __future__ import annotations

import numpy as np

from doomai.envs.exithint import BLOCKED, BLUE, EXITS, LINE_TELEPORTS, MANUAL_DOORS, RED, STILL, TELEPORTS, UNLIKELY, YELLOW, ExitHint

ALL = RED | BLUE | YELLOW
COLOUR_NAME = {RED: "red", BLUE: "blue", YELLOW: "yellow"}
MONSTER_TELEPORTS = {125, 126, 269}
# Vanilla and Boom line specials triggered by walking over the line (W1/WR); the rest are pressed or shot.
WALK_TRIGGERS = {2, 3, 4, 5, 6, 8, 10, 12, 13, 16, 17, 19, 22, 25, 30, 35, 36, 37, 38, 39, 40, 44, 52, 53, 54, 56, 57, 58, 59,
                 72, 73, 74, 75, 76, 77, 79, 80, 81, 82, 83, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100, 104, 105,
                 106, 107, 108, 109, 110, 119, 120, 121, 124, 125, 126, 128, 129, 130, 141, 142, 143, 145, 146, 147, 148, 149, 150,
                 151, 152, 153, 154, 155, 156, 157, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 219, 220, 227, 228, 231, 232,
                 239, 240, 241, 243, 244, 256, 257, 262, 263, 264, 265, 266, 267, 268, 269}


def walk_trigger(special: int) -> bool:
    if special >= 0x2F80:  # Boom generalized: trigger type in the low 3 bits (0 W1, 1 WR)
        return (special & 7) in (0, 1)
    return special in WALK_TRIGGERS


NORMAL_EXITS = {11, 52, 197}
SECRET_EXITS = {51, 124, 198}
SWITCH_EXITS = {11, 51, 197, 198}  # 197/198 are Boom gun exits, also pressed or shot from in front
CORNER = 24.0  # corner way points sit this far inside a non-convex sector
PENALTY = UNLIKELY / 2  # an extra cost at least this large on a crossing marks it as one the map seems not to allow


class Planner(ExitHint):
    def __init__(self, wad: str, map_name: str, skill: int = 3, visibility: bool = True):
        super().__init__(wad, map_name, skill)
        # Lines that act on tagged sectors (switches, walk-over and gun triggers): tag -> line indices.
        self.triggers: dict[int, list[int]] = {}
        for i, (_a, _b, _flags, special, ltag, _f, _bk) in enumerate(self.lines):
            if special and ltag and special not in EXITS | STILL:
                self.triggers.setdefault(int(ltag), []).append(i)
        # Tagged sectors some trigger moves (bars, gates, remote doors), with their outlines, for spotting a
        # closed one beside the walk even when the route squeezes past it.
        self.barriers = {}
        for s in np.flatnonzero(self.moving):
            if int(self.tag[s]) in self.triggers:
                self.barriers[int(s)] = self._seg[self._seg_sec == s]
        self.exit_lines = [i for i, ln in enumerate(self.lines) if ln[3] in EXITS]
        # Sectors a USE on their own line opens (doors behind manual door lines, vanilla or Boom generalized).
        self.manual = set()
        for _a, _b, _flags, special, ltag, front, back in self.lines:
            if back >= 0 and (special in MANUAL_DOORS or (special >= 0x2F80 and not ltag and (special & 7) in (6, 7))):
                self.manual.add(int(back))
        self.bans = 0
        self.closed: frozenset[int] = frozenset()  # sectors found shut during a walk (not entered until reopened)
        if visibility:
            self._add_visibility()

    # ---- line of sight inside non-convex sectors -------------------------------------------------------------
    def _add_visibility(self) -> None:
        """ExitHint walks straight between any two way points of a sector, which goes through walls in the
        ring-shaped yards and caves Obsidian builds. Here every sector where some pair of way points cannot see
        each other gets a way point near each reflex corner (CORNER units inside), and walks inside it are
        limited to pairs with a clear line of sight (_vis), so routes go round the corners."""
        order = np.argsort(self._seg_sec, kind="stable")
        bounds = np.searchsorted(self._seg_sec[order], np.arange(self.n + 1))
        self._sec_lines = [self._seg[order[bounds[s]:bounds[s + 1]]] for s in range(self.n)]
        px, py, psec = list(self._px), list(self._py), list(self._psec)
        nonconvex = []
        for s in range(self.n):
            if len(self._sec_lines[s]) < 5:
                continue
            corners = self._reflex_corners(s)
            if not corners:
                continue  # no corner sticks into the sector: every straight walk inside it is clear
            nonconvex.append(s)
            for cx, cy in corners:
                px.append(cx)
                py.append(cy)
                psec.append(s)
                self._cross_in.append([])
        if not nonconvex:
            return
        self._px, self._py, self._psec = np.array(px, np.float64), np.array(py, np.float64), np.array(psec, np.int64)
        self._members = [np.flatnonzero(self._psec == sct) for sct in range(self.n)]
        self._vis_pos = np.zeros(len(px), np.int64)
        for s in range(self.n):
            self._vis_pos[self._members[s]] = np.arange(len(self._members[s]))
        for s in nonconvex:
            m = self._members[s]
            P = np.stack([self._px[m], self._py[m]], 1)
            self._vis[s] = _pairs_visible(P, P, self._sec_lines[s], symmetric=True)
        self._drop_fields()
        self.dist, self.ways = self._field(ALL)
        self.reachable = float(np.mean(np.isfinite(self.dist)))

    def _reflex_corners(self, s: int) -> list[tuple[float, float]]:
        lines = self._sec_lines[s]
        ends: dict[tuple[float, float], list[np.ndarray]] = {}
        for x1, y1, x2, y2 in lines:
            ends.setdefault((x1, y1), []).append(np.array([x2 - x1, y2 - y1]))
            ends.setdefault((x2, y2), []).append(np.array([x1 - x2, y1 - y2]))
        out = []
        for (vx, vy), dirs in ends.items():
            if len(dirs) != 2:
                continue
            u = [d / max(1e-9, float(np.hypot(*d))) for d in dirs]
            b = u[0] + u[1]
            nb = float(np.hypot(*b))
            if nb < 1e-3:
                continue  # straight through: no corner
            b /= nb
            if self.locate(vx + 4 * b[0], vy + 4 * b[1]) == s:
                continue  # the corner does not stick into the sector
            # Way point CORNER units in; on narrow ledges and rims (pits beside them) closer to the corner.
            for depth, clear in ((CORNER, 15.0), (8.0, 4.0)) if len(lines) >= 8 else ((CORNER, 15.0),):
                inside = (vx - depth * b[0], vy - depth * b[1])
                if self.locate(*inside) == s and _point_line_distance(np.array([inside]), lines).min() >= clear:
                    out.append(inside)
                    break
        return out

    def _visible_from(self, sector: int, x: float, y: float) -> np.ndarray:
        m = self._members[sector]
        if sector not in self._vis:
            return np.ones(len(m), bool)
        P = np.stack([self._px[m], self._py[m]], 1)
        return _pairs_visible(np.array([[x, y]]), P, self._sec_lines[sector])[0]

    def _dijkstra(self, sources: list, held: int, closed=None) -> tuple[np.ndarray, np.ndarray]:
        return super()._dijkstra(sources, held, set(closed or ()) | set(getattr(self, "closed", ())))

    def _drop_fields(self) -> None:
        self._fields.clear()
        self._next.clear()
        self._sources.clear()

    def set_closed(self, sectors) -> None:
        """Sectors the walk found shut (a barrier only a switch opens, or one it could not open): plans avoid
        them until they are reopened."""
        sectors = frozenset(int(s) for s in sectors)
        if sectors != self.closed:
            self.closed = sectors
            self._drop_fields()

    # ---- following a field --------------------------------------------------------------------------------
    def _walk_field(self, x: float, y: float, R: np.ndarray, nxt: np.ndarray, sources: list) -> list[tuple]:
        """Way points (x, y, sector, remaining, index) from (x, y) along the field, ending with the source
        (index -1) it leads to."""
        s = self.locate(x, y)
        if s < 0:
            return []
        m = self._members[s]
        seen = self._visible_from(s, x, y)
        m = m[np.isfinite(R[m]) & seen] if (np.isfinite(R[m]) & seen).any() else m[np.isfinite(R[m])]
        best_way = np.inf
        if len(m):
            d = np.hypot(self._px[m] - x, self._py[m] - y) + R[m]
            k = int(np.argmin(d))
            best_way, u = float(d[k]), int(m[k])
        src = np.array(sources[s], np.float64).reshape(-1, 3)
        if len(src):
            d = np.hypot(src[:, 0] - x, src[:, 1] - y) + src[:, 2]
            k = int(np.argmin(d))
            if d[k] <= best_way:
                return [(float(src[k, 0]), float(src[k, 1]), s, float(src[k, 2]), -1)]
        if not np.isfinite(best_way):
            return []
        out = []
        while u >= 0 and len(out) < 100000:
            out.append((float(self._px[u]), float(self._py[u]), int(self._psec[u]), float(R[u]), u))
            if nxt[u] < 0:
                t = int(self._psec[u])
                src = np.array(sources[t], np.float64).reshape(-1, 3)
                if len(src):
                    d = np.hypot(src[:, 0] - self._px[u], src[:, 1] - self._py[u]) + src[:, 2]
                    k = int(np.argmin(d))
                    out.append((float(src[k, 0]), float(src[k, 1]), t, float(src[k, 2]), -1))
                break
            u = int(nxt[u])
        return out

    def path(self, x: float, y: float, held: int) -> list[tuple]:
        """The shortest way out from (x, y) holding the key colours `held`: to the exit, or to the next key."""
        self._field(held)
        R, nxt = self._next[held]
        return self._walk_field(x, y, R, nxt, self._sources[held])

    def target_kind(self, px: float, py: float) -> tuple[str, int]:
        """What a path's last point is: ("exit", line) or ("key", colour)."""
        for colour, kx, ky in self.keys:
            if abs(kx - px) < 1e-6 and abs(ky - py) < 1e-6:
                return "key", colour
        best, line = np.inf, -1
        for i in self.exit_lines:
            a, b = self.lines[i][0], self.lines[i][1]
            d = float(np.hypot(*((a + b) / 2 - (px, py))))
            if d < best:
                best, line = d, i
        return "exit", line

    def field_to(self, points: list[tuple[float, float]], held: int, closed=None):
        """A field toward the nearest of `points`, for follow(), not entering the sectors in `closed`; None if no
        point lies in a sector."""
        sources = [[] for _ in range(self.n)]
        for px, py in points:
            s = self.locate(px, py)
            if s >= 0:
                sources[s].append((px, py, 0.0))
        if not any(sources):
            return None
        R, nxt = self._dijkstra(sources, held, closed)
        return R, nxt, sources

    def follow(self, x: float, y: float, field) -> list[tuple]:
        return self._walk_field(x, y, *field) if field is not None else []

    def path_to(self, x: float, y: float, points: list[tuple[float, float]], held: int) -> list[tuple]:
        """The shortest way from (x, y) to the nearest of `points`."""
        return self.follow(x, y, self.field_to(points, held))

    def ban(self, u: int) -> None:
        """Make every crossing into way point u cost BLOCKED more (the walk could not get through) and drop the
        cached fields so the next plan goes another way if there is one."""
        self._cross_in[u] = [(v, c + BLOCKED) for v, c in self._cross_in[u]]
        self._drop_fields()
        self.bans += 1

    def front_point(self, line: int, depth: float = 20.0) -> tuple[float, float]:
        """A point `depth` units in front of a line's middle (the side a switch is pressed from)."""
        a, b = self.lines[line][0], self.lines[line][1]
        d = b - a
        n = np.array([d[1], -d[0]]) / max(1e-9, float(np.hypot(*d)))  # Doom: the front side is on the right
        mid = (a + b) / 2
        return float(mid[0] + depth * n[0]), float(mid[1] + depth * n[1])

    def line_mid(self, line: int) -> tuple[float, float]:
        a, b = self.lines[line][0], self.lines[line][1]
        return float((a[0] + b[0]) / 2), float((a[1] + b[1]) / 2)

    # ---- the route from the start, leg by leg ------------------------------------------------------------
    def legs(self) -> dict | None:
        """The route from the player start: each leg (to a key, then the exit), the key order, the walking
        length, how many crossings cost extra (steps or gaps the map seems not to allow, impassable lines) and
        the sectors passed. None if no route reaches a normal exit."""
        if self.start is None:
            return None
        x, y = self.start
        held, legs, sectors, keys_order, points = 0, [], [], [], [(x, y)]
        total = penalised = 0.0
        jumps = 0
        for _ in range(8):
            pts = self.path(x, y, held)
            if not pts:
                return None
            length, extra, tele = measure_path(x, y, pts)
            jumps += tele
            sectors += [p[2] for p in pts]
            points += [(p[0], p[1]) for p in pts]
            kind, what = self.target_kind(pts[-1][0], pts[-1][1])
            legs.append({"to": kind if kind == "exit" else COLOUR_NAME.get(what, str(what)), "length": round(length, 1), "extra": round(extra, 1)})
            total += length
            penalised += extra
            if kind == "exit":
                exit_special = int(self.lines[what][3]) if what >= 0 else 0
                return {"length": round(total, 1), "extra": round(penalised, 1), "legs": legs, "keys": keys_order,
                        "sectors": sectors, "points": points, "teleports": jumps, "exit_special": exit_special}
            if what & held:
                return None  # a key it already holds: the plan cannot make progress
            held |= what
            keys_order.append(COLOUR_NAME.get(what, str(what)))
            x, y = pts[-1][0], pts[-1][1]
        return None

    def direct_length(self) -> float | None:
        """Walking distance from the start to an exit with every lock ignored (for the backtracking measure)."""
        if self.start is None:
            return None
        pts = self.path(*self.start, ALL)
        return measure_path(*self.start, pts)[0] if pts else None


def measure_path(x: float, y: float, pts: list[tuple]) -> tuple[float, float, int]:
    """Walking length of a path from (x, y), the extra cost of its crossings the map seems not to allow, and
    how many teleports it takes (a long jump that spends none of the remaining distance is not walked)."""
    length, extra, jumps = float(np.hypot(pts[0][0] - x, pts[0][1] - y)), 0.0, 0
    for (px, py, _s, r, _u), (nx, ny, _s2, r2, _u2) in zip(pts, pts[1:]):
        step = float(np.hypot(nx - px, ny - py))
        if r - r2 < 1.0 and step > 64:
            jumps += 1
            continue
        if r - r2 - step > PENALTY:
            extra += r - r2 - step
        length += step
    return length, extra, jumps




def _point_line_distance(P: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Distance from each point (k, 2) to each segment (n, 4): (k, n)."""
    a, b = L[None, :, :2], L[None, :, 2:]
    d = b - a
    t = np.clip(np.sum((P[:, None] - a) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-9), 0.0, 1.0)
    return np.hypot(*np.moveaxis(a + t[..., None] * d - P[:, None], -1, 0))


def _pairs_visible(A: np.ndarray, B: np.ndarray, L: np.ndarray, chunk: int = 4096, symmetric: bool = False) -> np.ndarray:
    """(len(A), len(B)) bool: whether the segment from A[i] to B[j] crosses none of the segments L (n, 4)
    in their interiors (touching at an end, as way points on lines do, does not count). symmetric: A is B,
    so only pairs i < j are tested."""
    out = np.ones((len(A), len(B)), bool)
    if not len(L):
        return out
    A, B, L = A.astype(np.float32), B.astype(np.float32), L.astype(np.float32)
    e = L[:, 2:] - L[:, :2]
    if symmetric:
        pairs = np.stack(np.triu_indices(len(A), 1), -1)
    else:
        pairs = np.stack(np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij"), -1).reshape(-1, 2)
    eps = np.float32(1e-3)
    for k in range(0, len(pairs), chunk):
        idx = pairs[k:k + chunk]
        P, Q = A[idx[:, 0]], B[idx[:, 1]]
        d = Q - P
        denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
        w = L[None, :, :2] - P[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / denom
            u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / denom
        hit = (np.abs(denom) > 1e-9) & (t > eps) & (t < 1 - eps) & (u > eps) & (u < 1 - eps)
        out[idx[:, 0], idx[:, 1]] = ~hit.any(1)
    if symmetric:
        out &= out.T
    return out
