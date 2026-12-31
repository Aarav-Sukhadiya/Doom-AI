"""Procedural training levels for the four evaluation tiers, built on the grid compiler.

Rooms are rectangles attached to each other as a tree through 1-cell-wide corridors, so every map has
branches and dead ends. Seven tiers, each a step up from the one before:
  1. combat arenas;
  2. 3-8 rooms with doors;
  3. the exit sits behind a locked door whose key is down another branch;
  4. halfway from 3 to 5: 5-9 rooms, two locks whose keys can be taken in either order, about five
     enemies with at most one hard one, tier 3's health and ammo;
  5. the gauntlet: two nested locks, ambushes, little ammo (the official tier 4 category);
  6. halfway from 5 to 7: 8-12 rooms, two locks (now and then three), more doors, about nine enemies;
  7. the complex gauntlet: 9-15 rooms, two or three locks whose keys may sit far back across the map,
     long corridors with a second door in them, and more enemies.
Tiers 5 and 7 were tier 4 and "complex tier 4" before the split and build exactly the same levels
(SEED_TAG keeps their old random streams).

The breadth-first solver here is training-only scaffolding (map validation and tick budgets); the
agent never sees it.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import deque
from dataclasses import dataclass, field, replace

from doomai.tiers import ARENA, SCATTER

HITSCAN = ["z", "z", "s"]
MELEE_PROJ = ["i", "i", "d"]
HARD = ["c", "k", "l"]
HEALTH = ["h", "h", "m"]
AMMO = ["a", "a", "e"]
ARMOR = ["v", "v", "o"]
KEYS = {"R": "r", "B": "b", "Y": "y"}
WEAK = ("z", "i")  # zombieman and imp: the first enemies of the combat ramp
COMBAT_MIXED = 0.4  # combat level from which shotgunners and demons join
COMBAT_HARD = 0.7  # combat level from which chaingunners, cacodemons and the like join (tiers that have them), see hard_share
TIERS = (1, 2, 3, 4, 5, 6, 7)
SEED_TAG = {1: "1", 2: "2", 3: "3", 4: "3.5", 5: "4", 6: "4.5", 7: "4c"}  # random-stream names; 5 and 7 keep tier 4's and complex tier 4's
# First seed of each tier's validation and test levels (doomai.evaluate, doomai.spec_test). Tiers 5 and 7 keep the
# starts old tier 4 and the complex row had, so their levels match results recorded before the 7-tier split.
EVAL_SEED_START = {1: 10_000, 2: 20_000, 3: 30_000, 4: 50_000, 5: 40_000, 6: 60_000, 7: 40_000, SCATTER: 70_000}


@dataclass
class Room:
    x: int
    y: int
    w: int
    h: int
    parent: int | None = None
    door: tuple[int, int] | None = None
    depth: int = 0
    corridor: list = field(default_factory=list)

    def cells(self):
        for yy in range(self.y, self.y + self.h):
            for xx in range(self.x, self.x + self.w):
                yield yy, xx


@dataclass
class Level:
    grid: str
    tier: int
    seed: int
    player_angle: int
    episode_ticks: int
    exit_kind: str
    locks: list[str] = field(default_factory=list)
    shortest_steps: int = 0
    mechanics: str = ""  # lift / gate / tele: real-map mechanics in this practice level
    looks: dict | None = None  # doomai.maps.scatter only: the rooms and the seed of their looks, for compile_grid


class _Canvas:
    def __init__(self, size: int):
        self.size = size
        self.g = [["#"] * size for _ in range(size)]

    def free(self, x0: int, y0: int, x1: int, y1: int, ignore: set | None = None) -> bool:
        if x0 < 1 or y0 < 1 or x1 >= self.size - 1 or y1 >= self.size - 1:
            return False
        for yy in range(y0 - 1, y1 + 2):
            for xx in range(x0 - 1, x1 + 2):
                if self.g[yy][xx] != "#" and (ignore is None or (yy, xx) not in ignore):
                    return False
        return True

    def carve(self, room: Room) -> None:
        for yy, xx in room.cells():
            self.g[yy][xx] = "."


DIRS = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}


def _attach(rng: random.Random, canvas: _Canvas, rooms: list[Room], parent_idx: int, size_range: tuple[int, int], max_corridor: int = 4) -> bool:
    a = rooms[parent_idx]
    for _ in range(40):
        side = rng.choice("NSWE")
        length = rng.randint(1, max_corridor)
        w, h = rng.randint(*size_range), rng.randint(*size_range)
        dy, dx = DIRS[side]
        if side in "NS":
            cx = rng.randint(a.x, a.x + a.w - 1)
            cy = a.y - 1 if side == "N" else a.y + a.h
            corridor = [(cy + dy * k, cx) for k in range(length)]
            end_y = corridor[-1][0] + dy
            nx = rng.randint(cx - w + 1, cx)
            ny = end_y - h + 1 if side == "N" else end_y
        else:
            cy = rng.randint(a.y, a.y + a.h - 1)
            cx = a.x - 1 if side == "W" else a.x + a.w
            corridor = [(cy, cx + dx * k) for k in range(length)]
            end_x = corridor[-1][1] + dx
            ny = rng.randint(cy - h + 1, cy)
            nx = end_x - w + 1 if side == "W" else end_x
        new = Room(nx, ny, w, h, parent=parent_idx, depth=a.depth + 1)
        if not canvas.free(nx, ny, nx + w - 1, ny + h - 1):
            continue
        ok = all(0 < yy < canvas.size - 1 and 0 < xx < canvas.size - 1 and canvas.g[yy][xx] == "#" for yy, xx in corridor)
        side_cells = set()
        for yy, xx in corridor:
            for py, px in ((yy + dx, xx + dy), (yy - dx, xx - dy)):
                side_cells.add((py, px))
        ok = ok and all(canvas.g[yy][xx] == "#" for yy, xx in side_cells if (yy, xx) not in set(a.cells()))
        if not ok:
            continue
        canvas.carve(new)
        for yy, xx in corridor:
            canvas.g[yy][xx] = "."
        new.door = corridor[len(corridor) // 2]
        new.corridor = corridor
        rooms.append(new)
        return True
    return False


def _path_to_root(rooms: list[Room], idx: int) -> list[int]:
    out = [idx]
    while rooms[out[-1]].parent is not None:
        out.append(rooms[out[-1]].parent)
    return out


def _subtree(rooms: list[Room], idx: int) -> set[int]:
    out = {idx}
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(rooms):
            if r.parent in out and i not in out:
                out.add(i)
                changed = True
    return out


def _empty_cells(canvas: _Canvas, room: Room, rng: random.Random) -> list[tuple[int, int]]:
    cells = [(yy, xx) for yy, xx in room.cells() if canvas.g[yy][xx] in ".="]
    rng.shuffle(cells)
    return cells


def _place(canvas: _Canvas, room: Room, ch: str, rng: random.Random, avoid: set | None = None) -> tuple[int, int] | None:
    for yy, xx in _empty_cells(canvas, room, rng):
        if avoid and (yy, xx) in avoid:
            continue
        canvas.g[yy][xx] = ch
        return yy, xx
    return None


def _distances(canvas: _Canvas, start: tuple[int, int]) -> dict[tuple[int, int], int]:
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dy, dx in DIRS.values():
            n = (r + dy, c + dx)
            if n not in dist and canvas.g[n[0]][n[1]] != "#":
                dist[n] = dist[(r, c)] + 1
                queue.append(n)
    return dist


def _far_choice(options: list[tuple[int, int]], dist: dict, rng: random.Random) -> tuple[int, int]:
    ranked = sorted(options, key=lambda cell: -dist.get(cell, 0))
    return rng.choice(ranked[: max(1, len(ranked) // 3)])


def _exit_pad(canvas: _Canvas, room: Room, rng: random.Random, dist: dict) -> bool:
    options = [(yy, xx) for yy, xx in room.cells() if canvas.g[yy][xx] in ".="]
    if not options:
        return False
    yy, xx = _far_choice(options, dist, rng)
    canvas.g[yy][xx] = "E"
    return True


def _exit_switch(canvas: _Canvas, room: Room, rng: random.Random, dist: dict, ch: str = "X") -> bool:
    options = []
    for yy, xx in room.cells():
        for dy, dx in DIRS.values():
            wy, wx = yy + dy, xx + dx
            if not (1 <= wy <= canvas.size - 2 and 1 <= wx <= canvas.size - 2) or canvas.g[wy][wx] != "#":
                continue
            floor_neighbours = sum(canvas.g[wy + a][wx + b] not in "#XS" for a, b in DIRS.values() if 0 <= wy + a < canvas.size and 0 <= wx + b < canvas.size)
            if floor_neighbours == 1:
                options.append((wy, wx))
    if not options:
        return False
    adjacent = {}
    for wy, wx in options:
        adjacent[(wy, wx)] = max(dist.get((wy + a, wx + b), 0) for a, b in DIRS.values())
    wy, wx = _far_choice(options, adjacent, rng)
    canvas.g[wy][wx] = ch
    return True


def _leaves(rooms: list[Room]) -> list[int]:
    return [i for i in range(1, len(rooms)) if not any(r.parent == i for r in rooms)]


def _mechanics(rng: random.Random, canvas: _Canvas, rooms: list[Room], exit_room: int, player) -> list[str]:
    """Add the mechanics real maps are full of, each where the route needs it:
    lift  - a side room (preferably the exit room or a key room) is raised; its entry cell is a lift
    tele  - the exit room is sealed off and reached through a teleporter pad behind every lock
    gate  - a door on the way to the exit (or the pad) only opens from a switch not behind it."""
    applied = []
    locked = set()
    for i, r in enumerate(rooms):
        if i and canvas.g[r.door[0]][r.door[1]] in "RBY":
            locked |= _subtree(rooms, i)

    if rng.random() < 0.6:
        options = []
        for i in _leaves(rooms):
            r = rooms[i]
            end = r.corridor[-1]
            entry = next(((yy, xx) for yy, xx in r.cells() if abs(yy - end[0]) + abs(xx - end[1]) == 1), None)
            door = canvas.g[r.door[0]][r.door[1]]
            if entry is None or canvas.g[entry[0]][entry[1]] != "." or (r.door == end and door in "RBY"):
                continue
            if any(canvas.g[yy][xx] == "P" for yy, xx in r.cells()) or r.w * r.h < 4:
                continue
            useful = i == exit_room or any(canvas.g[yy][xx] in "rby" for yy, xx in r.cells())
            options.append((useful, rng.random(), i, entry))
        if options:
            _, _, i, entry = max(options)
            r = rooms[i]
            if r.door == r.corridor[-1] and canvas.g[r.door[0]][r.door[1]] == "D":
                canvas.g[r.door[0]][r.door[1]] = "."
            for yy, xx in r.cells():
                if canvas.g[yy][xx] == ".":
                    canvas.g[yy][xx] = "="
            canvas.g[entry[0]][entry[1]] = "L"
            applied.append("lift")

    target = exit_room
    if rng.random() < 0.7 and exit_room and exit_room in _leaves(rooms):
        x = rooms[exit_room]
        sealable = all(canvas.g[yy][xx] in ".D" for yy, xx in x.corridor) and not any(canvas.g[yy][xx] == "L" for yy, xx in x.cells())
        lock_rooms = [i for i in range(1, len(rooms)) if canvas.g[rooms[i].door[0]][rooms[i].door[1]] in "RBY"]
        deepest = max(lock_rooms, key=lambda i: rooms[i].depth) if lock_rooms else 0
        hosts = [j for j in (_subtree(rooms, deepest) if lock_rooms else range(len(rooms))) if j != exit_room and not any(canvas.g[yy][xx] in "=L" for yy, xx in rooms[j].cells())]
        pads = [(yy, xx) for j in hosts for yy, xx in rooms[j].cells() if canvas.g[yy][xx] == "." and all(canvas.g[yy + a][xx + b] in ".#" for a, b in DIRS.values())]
        dest = [(yy, xx) for yy, xx in x.cells() if canvas.g[yy][xx] == "."]
        if sealable and pads and len(dest) > 1:
            for yy, xx in x.corridor:
                canvas.g[yy][xx] = "#"
            ty, tx = rng.choice(dest)
            canvas.g[ty][tx] = "t"
            py, px = rng.choice(pads)
            canvas.g[py][px] = "T"
            target = next(j for j in hosts if (py, px) in set(rooms[j].cells()))
            applied.append("tele")

    if rng.random() < 0.6:
        route = [i for i in _path_to_root(rooms, target) if i and canvas.g[rooms[i].door[0]][rooms[i].door[1]] in ".D"]
        if route:
            gate = rng.choice(route)
            behind = _subtree(rooms, gate)
            spots = [j for j in range(len(rooms)) if j not in behind and j not in locked and not any(canvas.g[yy][xx] in "=L" for yy, xx in rooms[j].cells())]
            rng.shuffle(spots)
            dist = _distances(canvas, player)
            for j in spots:
                if _exit_switch(canvas, rooms[j], rng, dist, "S"):
                    gy, gx = rooms[gate].door
                    canvas.g[gy][gx] = "G"
                    applied.append("gate")
                    break

    return applied


def _add_pillars(canvas: _Canvas, room: Room, rng: random.Random, count: int) -> None:
    if room.w < 5 or room.h < 5:
        return
    for _ in range(count):
        yy = rng.randint(room.y + 1, room.y + room.h - 2)
        xx = rng.randint(room.x + 1, room.x + room.w - 2)
        if canvas.g[yy][xx] == ".":
            canvas.g[yy][xx] = "#"


def _crop(canvas: _Canvas) -> list[str]:
    rows = [r for r in range(canvas.size) if any(c != "#" for c in canvas.g[r])]
    cols = [c for c in range(canvas.size) if any(canvas.g[r][c] != "#" for r in range(canvas.size))]
    r0, r1, c0, c1 = rows[0] - 1, rows[-1] + 1, cols[0] - 1, cols[-1] + 1
    return ["".join(canvas.g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1)]


def solve_path(lines: list[str]) -> list[tuple[int, int]] | None:
    """Shortest cell path from P to an exit cell (E, or the X switch itself), collecting keys on the way.
    Mechanics: an S switch is "entered" (pressed) from its floor cell and opens every G; stepping onto
    a T pad continues from the t destination; lifts (L) and high floor (=) are walkable."""
    start = next((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "P")
    dest = next(((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "t"), None)
    key_bit = {"r": 1, "b": 2, "y": 4, "S": 8}
    lock_bit = {"R": 1, "B": 2, "Y": 4, "G": 8}
    parent = {(start, 0): None}
    queue = deque([(start, 0)])
    while queue:
        (r, c), keys = queue.popleft()
        if lines[r][c] == "T" and dest is not None:
            state = (dest, keys)
            if state not in parent:
                parent[state] = ((r, c), keys)
                queue.append(state)
            continue
        if lines[r][c] == "S":
            moves = [(dy, dx) for dy, dx in DIRS.values() if lines[r + dy][c + dx] not in "#XS"]
        else:
            moves = list(DIRS.values())
        for dy, dx in moves:
            nr, nc = r + dy, c + dx
            ch = lines[nr][nc]
            if ch in "XE":
                path = [(nr, nc)]
                node = ((r, c), keys)
                while node is not None:
                    path.append(node[0])
                    node = parent[node]
                return path[::-1]
            if ch == "#" or (ch in lock_bit and not keys & lock_bit[ch]):
                continue
            state = ((nr, nc), keys | key_bit.get(ch, 0))
            if state not in parent:
                parent[state] = ((r, c), keys)
                queue.append(state)
    return None


def solve(lines: list[str]) -> int | None:
    path = solve_path(lines)
    return None if path is None else len(path) - 1


def _populate(canvas, rooms, rng, n_enemies, pool, n_health, n_ammo, n_armor, skip_room=0):
    candidates = [i for i in range(len(rooms)) if i != skip_room] or [0]
    for _ in range(n_enemies):
        _place(canvas, rooms[rng.choice(candidates)], rng.choice(pool), rng)
    for pool_items, count in ((HEALTH, n_health), (AMMO, n_ammo), (ARMOR, n_armor)):
        for _ in range(count):
            _place(canvas, rooms[rng.randrange(len(rooms))], rng.choice(pool_items), rng)


def hard_share(combat: float | None) -> float:
    """How much of a tier's normal share of hard enemies a combat level has: none below COMBAT_HARD, a quarter
    there, and all of it at 1.0 or None. They used to arrive all at once, and exits fell by up to 28 points."""
    if combat is None or combat >= 1.0:
        return 1.0
    return 0.0 if combat < COMBAT_HARD else (round(100 * combat) - 60) / 40


def _enemies(count: int, pool: list, combat: float | None) -> tuple[int, list]:
    """Enemy count and kinds for a level. combat None keeps the tier's normal enemies (as at evaluation).
    Practice with a combat level in [0, 1]: 0 = no enemies; above it the count is scaled down
    (at least one), weak kinds first, then the tier's mixed kinds, then more and more of its hard kinds; 1 = normal."""
    if combat is None or combat >= 1.0:
        return count, pool
    if combat <= 0.0 or count == 0:
        return 0, pool
    n = max(1, round(count * combat))
    if combat < COMBAT_MIXED:
        return n, [c for c in pool if c in WEAK]
    easy, hard = [c for c in pool if c not in HARD], [c for c in pool if c in HARD]
    if combat < COMBAT_HARD or not hard:
        return n, easy
    # Repeat both kinds so that a random pick is hard with hard_share times the full pool's chance.
    q = round(40 * hard_share(combat))
    return n, easy * (40 * len(pool) - q * len(hard)) + hard * (q * len(easy))


def _build(tier: int, rng: random.Random, difficulty: float, mechanics: bool = False, combat: float | None = None):
    canvas = _Canvas(72)
    max_corridor = {6: 5, 7: 6}.get(tier, 4)
    if tier == 1:
        size = (6 + int(5 * difficulty), 9 + int(6 * difficulty))
        n_rooms = 1 + (rng.random() < 0.5)
    elif tier == 2:
        size = (3, 8)
        n_rooms = rng.randint(3, 4 + int(4 * difficulty))
    elif tier == 3:
        size = (3, 7)
        n_rooms = rng.randint(4, 5 + int(3 * difficulty))
    elif tier == 4:
        size = (3, 7)
        n_rooms = rng.randint(5, 6 + int(3 * difficulty))
    elif tier == 6:
        size = (3, 7)
        n_rooms = rng.randint(8, 9 + int(3 * difficulty))
    elif tier == 7:
        size = (3, 7)
        n_rooms = rng.randint(9, 11 + int(4 * difficulty))
    else:
        size = (3, 7)
        n_rooms = rng.randint(6, 7 + int(3 * difficulty))
    w, h = rng.randint(*size), rng.randint(*size)
    rooms = [Room(36 - w // 2, 36 - h // 2, w, h)]
    canvas.carve(rooms[0])
    tries = 0
    while len(rooms) < n_rooms and tries < 200:
        tries += 1
        parent = rng.randrange(len(rooms))
        _attach(rng, canvas, rooms, parent, size, max_corridor)

    player = _place(canvas, rooms[0], "P", rng)
    leaves = [i for i in range(len(rooms)) if not any(r.parent == i for r in rooms)]
    far_leaves = sorted(leaves, key=lambda i: -rooms[i].depth)
    exit_room = far_leaves[0] if far_leaves and far_leaves[0] != 0 else len(rooms) - 1
    locks: list[str] = []

    if tier == 2:
        for i, r in enumerate(rooms[1:], 1):
            if rng.random() < 0.6:
                canvas.g[r.door[0]][r.door[1]] = "D"
    if tier >= 3:
        three_locks = {6: 0.05 + 0.1 * difficulty, 7: 0.3 + 0.4 * difficulty}
        n_locks = 1 if tier == 3 else 3 if tier in three_locks and rng.random() < three_locks[tier] else 2
        colours = rng.sample(list(KEYS), n_locks)
        path = _path_to_root(rooms, exit_room)
        lockable = [i for i in path if i != 0]
        lock_rooms = sorted(rng.sample(lockable, min(len(colours), len(lockable))), key=lambda i: rooms[i].depth)
        blocked: set[int] = set()
        for colour, lock_room in zip(colours, lock_rooms):
            behind = _subtree(rooms, lock_room)
            open_rooms = [i for i in range(len(rooms)) if i not in behind and i not in blocked]
            # A nested lock's key sits behind the lock before it. Tier 4 never nests (either key first), 5 always,
            # 6 three times in four, 7 one time in two.
            nested = tier >= 5 and locks and not (tier >= 6 and rng.random() < (0.25 if tier == 6 else 0.5))
            if nested:
                open_rooms = [i for i in _subtree(rooms, lock_rooms[len(locks) - 1]) if i not in behind] or open_rooms
            if len(open_rooms) > 1:
                open_rooms = [i for i in open_rooms if i != 0]
            elif not open_rooms or open_rooms == [0]:
                return None
            key_room = max(open_rooms, key=lambda i: (rooms[i].depth, rng.random()))
            dy, dx = rooms[lock_room].door
            canvas.g[dy][dx] = colour
            _place(canvas, rooms[key_room], KEYS[colour], rng)
            locks.append(colour)
            blocked |= behind
        for i, r in enumerate(rooms[1:], 1):
            if canvas.g[r.door[0]][r.door[1]] == "." and rng.random() < {6: 0.55, 7: 0.75}.get(tier, 0.4):
                canvas.g[r.door[0]][r.door[1]] = "D"
        if tier >= 6:
            for r in rooms[1:]:
                if len(r.corridor) >= 4 and rng.random() < (0.3 if tier == 6 else 0.6):
                    yy, xx = r.corridor[0]
                    if canvas.g[yy][xx] == ".":
                        canvas.g[yy][xx] = "D"

    applied = _mechanics(rng, canvas, rooms, exit_room, player) if mechanics else []
    dist = _distances(canvas, player)
    exit_kind = "switch" if rng.random() < 0.3 else "pad"
    if exit_kind == "switch" and not _exit_switch(canvas, rooms[exit_room], rng, dist):
        exit_kind = "pad"
    if exit_kind == "pad":
        _exit_pad(canvas, rooms[exit_room], rng, dist)

    if tier == 1:
        pool = HITSCAN + MELEE_PROJ + (HARD if difficulty > 0.5 else [])
        for r in rooms:
            _add_pillars(canvas, r, rng, rng.randint(0, 4))
        n, pool = _enemies(rng.randint(2, 3 + int(5 * difficulty)), pool, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 1), skip_room=-1)
    elif tier == 2:
        n, pool = _enemies(rng.randint(0, 1 + int(3 * difficulty)), HITSCAN + MELEE_PROJ, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(0, 2), rng.randint(0, 2), 0)
    elif tier == 3:
        n, pool = _enemies(rng.randint(1, 2 + int(3 * difficulty)), HITSCAN + MELEE_PROJ, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(1, 2), rng.randint(1, 2), rng.randint(0, 1))
    elif tier == 4:
        n, pool = _enemies(rng.randint(3, 4 + int(3 * difficulty)), HITSCAN + MELEE_PROJ, combat)
        share = hard_share(combat)
        hard = n > 0 and share > 0 and rng.random() < 0.6 * share  # at most one hard enemy
        _populate(canvas, rooms, rng, n - hard, pool, rng.randint(1, 2), rng.randint(1, 2), rng.randint(0, 1))
        if hard:
            _populate(canvas, rooms, rng, 1, HARD, 0, 0, 0)
    elif tier == 6:
        pool = HITSCAN + MELEE_PROJ + HARD
        n, pool = _enemies(rng.randint(5, 7 + int(6 * difficulty)), pool, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(0, 3), rng.randint(0, 2), rng.randint(0, 1))
    elif tier == 7:
        pool = HITSCAN + MELEE_PROJ + HARD
        n, pool = _enemies(rng.randint(6, 8 + int(7 * difficulty)), pool, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(1, 3), rng.randint(1, 2), rng.randint(0, 1))
    else:
        pool = HITSCAN + MELEE_PROJ + HARD
        n, pool = _enemies(rng.randint(4, 6 + int(6 * difficulty)), pool, combat)
        _populate(canvas, rooms, rng, n, pool, rng.randint(0, 2), rng.randint(0, 1), rng.randint(0, 1))
    return _crop(canvas), exit_kind, locks, applied


EXPECTED_LOCKS = {1: (0,), 2: (0,), 3: (1,), 4: (2,), 5: (2,), 6: (2, 3), 7: (2, 3)}
MAX_EPISODE_TICKS = 10500  # no generated level's tick cap is longer
# Longest tick cap measured per tier: 3150 seeds x layout 0 / 0.5 / 1 x mechanics off / on (tiers 2-6). Sampled, not a
# bound: the trainer adds headroom and raises its own figure if a longer game turns up.
TIER_MAX_TICKS = {1: 2200, 2: 4320, 3: 5040, 4: 5480, 5: 6320, 6: 6880, 7: 8480, ARENA: 5120}
TICK_FLOOR = {1: 2100, 2: 3150, 3: 4200, 4: 4200, 5: 4200, 6: 5250, 7: 6300}


WEAPON_CHANCE = (("g", 0.5), ("n", 0.2))


def _add_weapons(lines: list[str], wrng: random.Random) -> list[str]:
    """Sometimes drop a shotgun and/or chaingun on open floor. Uses its own random stream, so the
    layout, enemies and items of every level stay exactly as they were without weapons."""
    rows = [list(line) for line in lines]
    for ch, chance in WEAPON_CHANCE:
        if wrng.random() >= chance:
            continue
        free = [
            (r, c) for r, row in enumerate(rows) for c, cell in enumerate(row)
            if cell == "." and all(
                0 <= r + dr < len(rows) and 0 <= c + dc < len(rows[r + dr]) and rows[r + dr][c + dc] not in "DRBYEPGLTS"
                for dr, dc in DIRS.values()
            )
        ]
        if free:
            r, c = wrng.choice(free)
            rows[r][c] = ch
    return ["".join(row) for row in rows]


def _add_ammo(lines: list[str], arng: random.Random, count: int) -> list[str]:
    """Practice only: drop `count` clips or shell boxes on empty floor (high floor included)."""
    rows = [list(line) for line in lines]
    free = [(r, c) for r, row in enumerate(rows) for c, cell in enumerate(row) if cell in ".="]
    for r, c in arng.sample(free, min(count, len(free))):
        rows[r][c] = arng.choice("aae")
    return ["".join(row) for row in rows]


def _all_reachable(lines: list[str]) -> bool:
    start = next((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "P")
    dest = next(((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "t"), None)
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        nexts = [(r + dy, c + dx) for dy, dx in DIRS.values()]
        if lines[r][c] == "T" and dest is not None:
            nexts.append(dest)
        for n in nexts:
            if n not in seen and lines[n[0]][n[1]] not in "#XS":
                seen.add(n)
                queue.append(n)
    open_cells = sum(ch not in "#XS" for line in lines for ch in line)
    return len(seen) == open_cells


def generate(tier: int, seed: int, difficulty: float = 1.0, mechanics: bool = False, extra_ammo: int = 0, combat: float | None = None) -> Level:
    """A solvable level for `tier` (1-7, see the module docstring). `difficulty` in [0, 1] scales size and enemy count.
    `mechanics` (tiers 2-7, practice only) adds lifts, remote switches with gates and teleporters.
    `extra_ammo` (practice only) adds that many ammo pickups from a separate random stream, so the
    level is otherwise the same as without it.
    `combat` (practice only, explore-first curriculum) in [0, 1] sets the enemies apart from the layout:
    0 = no enemies and no weapon pickups, 1 or None = the tier's normal enemies; see _enemies."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    if mechanics and tier == 1:
        raise ValueError("tier 1 is a single arena; mechanics need tiers 2-7")
    name = SEED_TAG[tier]
    tag = name + ("m" if mechanics else "")
    rng = random.Random(f"{tag}-{seed}-{difficulty:.3f}")
    for _ in range(50):
        try:
            built = _build(tier, rng, difficulty, mechanics, combat)
        except IndexError:
            continue
        if built is None:
            continue
        lines, exit_kind, locks, applied = built
        if sum(ch == "P" for line in lines for ch in line) != 1 or len(locks) not in EXPECTED_LOCKS[tier]:
            continue
        if not _all_reachable(lines):
            continue
        moves = solve(lines)
        if moves is None:
            continue
        steps = moves * 2
        ticks = int(min(MAX_EPISODE_TICKS, max(TICK_FLOOR[tier], steps * 4 * 5)))
        if combat is None or combat > 0.0:
            lines = _add_weapons(lines, random.Random(f"weapons-{name}-{seed}-{difficulty:.3f}"))
        if extra_ammo:
            lines = _add_ammo(lines, random.Random(f"ammo-{tag}-{seed}-{difficulty:.3f}"), extra_ammo)
        return Level("\n".join(lines), tier, seed, rng.randrange(0, 360, 45), ticks, exit_kind, locks, steps, ",".join(applied))
    raise RuntimeError(f"could not build a solvable tier {tier} level for seed {seed}")


ENEMY_HP = {"z": 20, "s": 30, "i": 60, "d": 150, "c": 70, "k": 400, "l": 100}
# Enemies of a practice arena at each tenth of its level: (weak, shotgunners or demons, hard). A single hard enemy
# is met early, next to few others; the last step is about a gauntlet's worth at once.
ARENA_STEPS = ((1, 0, 0), (2, 0, 0), (1, 1, 0), (0, 1, 1), (2, 0, 1), (1, 1, 1), (0, 2, 1), (1, 1, 2), (0, 2, 2), (1, 2, 2), (1, 2, 3))


def generate_arena(seed: int, level: float) -> Level:
    """Practice only: one closed room with no exit, won by killing everything (ShapedDoomEnv clear_to_win), because on
    the normal tiers running past the enemies pays better than learning to fight them. `level` in [0, 1] picks
    the enemies (ARENA_STEPS). The bullets in it can kill everything with half the shots missing."""
    rng = random.Random(f"arena-{seed}-{level:.2f}")
    weak, mixed, hard = ARENA_STEPS[int(level * 10 + 1e-6)]
    enemies = rng.choices(WEAK, k=weak) + rng.choices("sd", k=mixed) + rng.sample(HARD, hard)
    hp = sum(ENEMY_HP[ch] for ch in enemies)
    clips = max(2, math.ceil((2 * hp - 500) / 100))  # 50 bullets to start with, 10 a clip, about 10 damage each
    items = ["a"] * clips + rng.choices(HEALTH, k=1 + hard)
    while True:
        canvas = _Canvas(18)
        w, h = rng.randint(8, 14), rng.randint(8, 14)
        room = Room(1, 1, w, h)
        canvas.carve(room)
        _add_pillars(canvas, room, rng, rng.randint(0, 5))
        py, px = _place(canvas, room, "P", rng)
        near = {(yy, xx) for yy, xx in room.cells() if abs(yy - py) + abs(xx - px) < 4}
        placed = [_place(canvas, room, ch, rng, near) for ch in enemies] + [_place(canvas, room, ch, rng) for ch in items]
        lines = _crop(canvas)
        if all(placed) and _all_reachable(lines):
            break
    lines = _add_weapons(lines, random.Random(f"weapons-arena-{seed}-{level:.2f}"))
    return Level("\n".join(lines), ARENA, seed, rng.randrange(0, 360, 45), 1400 + 4 * hp, "clear")


FIGHT_SHARE = 0.75  # fight-to-exit practice: share of a level's enemies to kill for the full exit reward


def with_fight_ammo(level: Level) -> Level:
    """Practice only: the level with clips added until its bullets can kill FIGHT_SHARE of its enemies with one shot in
    five missing (a gauntlet's own ammo often cannot). Everything else stays the same."""
    hp = sum(level.grid.count(ch) * v for ch, v in ENEMY_HP.items())
    short = math.ceil((1.25 * FIGHT_SHARE * hp - 500) / 100) - level.grid.count("a")
    if short <= 0:
        return level
    cells = list(level.grid)
    free = [k for k, ch in enumerate(cells) if ch in ".="]
    for k in random.Random(f"fight-{level.tier}-{level.seed}").sample(free, min(short, len(free))):
        cells[k] = "a"
    return replace(level, grid="".join(cells))


def split_of(seed: int) -> str:
    """Stable 80/10/10 train/validation/test split by seed."""
    bucket = int(hashlib.sha1(str(seed).encode()).hexdigest(), 16) % 10
    return "test" if bucket == 9 else "val" if bucket == 8 else "train"


def seeds_for(split: str, count: int, start: int = 0) -> list[int]:
    out, seed = [], start
    while len(out) < count:
        if split_of(seed) == split:
            out.append(seed)
        seed += 1
    return out
