"""A second style of generated level, for practice and for testing how well a policy carries over.

doomai.maps.generate grows a tree of rooms outwards from the start, all with the same light and ceiling, so there is one
way to anywhere. Here the rooms are scattered over the map first and then joined: the cheapest corridors that connect
them all, plus a few extra ones that close loops. Every room has its own light, floor and ceiling height and
textures (Level.looks, drawn by doomai.maps.grid.compile_grid). A tier holds the same kind of locks, enemies and items
as generate()'s tier of that number.

A lock is never bypassed by a loop: `zone` counts the locks passed on the way to a room, and loops only join rooms of
one zone.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

from doomai.maps.generate import (
    DIRS,
    HARD,
    HITSCAN,
    KEYS,
    MAX_EPISODE_TICKS,
    MELEE_PROJ,
    TICK_FLOOR,
    Level,
    Room,
    _add_ammo,
    _add_pillars,
    _add_weapons,
    _all_reachable,
    _Canvas,
    _crop,
    _distances,
    _enemies,
    _exit_pad,
    _exit_switch,
    _place,
    _populate,
    solve,
)

SCATTER_TIERS = (2, 3, 4, 5, 6, 7)
TEST_TIER = 5  # the validation and spec-test row: a full gauntlet, to compare with the normal tier 5 row
# Per tier (low, high, extra): a number drawn from low to high + extra * difficulty.
ROOMS = {2: (4, 5, 2), 3: (5, 6, 2), 4: (6, 7, 2), 5: (7, 8, 3), 6: (8, 9, 3), 7: (9, 11, 3)}
ENEMIES = {2: (0, 1, 3), 3: (1, 2, 3), 4: (3, 4, 3), 5: (4, 6, 6), 6: (5, 7, 6), 7: (6, 8, 7)}
ITEMS = {2: (0, 2, 0, 2, 0), 3: (1, 2, 1, 2, 1), 4: (1, 2, 1, 2, 1), 5: (0, 2, 0, 1, 1), 6: (0, 3, 0, 2, 1), 7: (1, 3, 1, 2, 1)}  # health from-to, ammo from-to, most armor
LOOPS = 0.25  # extra corridors per room
TICKS_PER_STEP = 28  # time for each step of the shortest route, what normal tier 5 levels average (their routes are shorter, so TICK_FLOOR sets it)
GAP = 3  # rock left between two rooms, room enough for a corridor to pass


@dataclass
class _Hall:
    a: int
    b: int
    cells: list
    door: tuple[int, int] | None  # a cell a door fits in: the corridor runs straight through it


def _hall(rng: random.Random, canvas: _Canvas, rooms: list[Room], a: int, b: int) -> _Hall | None:
    """An L-shaped corridor between two rooms that touches nothing else, or None if a few tries find none."""
    in_a, in_b = set(rooms[a].cells()), set(rooms[b].cells())
    for _ in range(12):
        (y0, x0), (y1, x1) = rng.choice(sorted(in_a)), rng.choice(sorted(in_b))
        across = lambda y: [(y, x) for x in range(x0, x1, 1 if x1 > x0 else -1)]  # noqa: E731
        down = lambda x: [(y, x) for y in range(y0, y1, 1 if y1 > y0 else -1)]  # noqa: E731
        walk = (across(y0) + down(x1) if rng.random() < 0.5 else down(x0) + across(y1)) + [(y1, x1)]
        first = max(k for k, cell in enumerate(walk) if cell in in_a) + 1
        last = min((k for k, cell in enumerate(walk) if cell in in_b), default=0)
        cells = walk[first:last]
        ends = {walk[first - 1], walk[last]}
        touching = {(y + dy, x + dx) for y, x in cells for dy, dx in DIRS.values()} - set(cells) - ends
        if not cells or any(canvas.g[y][x] != "#" for y, x in [*cells, *touching]):
            continue
        straight = [k for k in range(first, last) if walk[k - 1][0] == walk[k + 1][0] or walk[k - 1][1] == walk[k + 1][1]]
        door = walk[min(straight, key=lambda k: abs(2 * k - first - last + 1))] if straight else None
        return _Hall(a, b, cells, door)
    return None


def _join(rng: random.Random, canvas: _Canvas, rooms: list[Room], halls: list[_Hall], a: int, b: int) -> bool:
    hall = _hall(rng, canvas, rooms, a, b)
    if hall is None:
        return False
    for y, x in hall.cells:
        canvas.g[y][x] = "."
    halls.append(hall)
    return True


def _routes(halls: list[_Hall], count: int, start: int) -> list[list[int] | None]:
    """For every room, the corridors (indices into halls) on the way there from the start, or None if there is no way."""
    routes: list = [None] * count
    routes[start] = []
    queue = deque([start])
    while queue:
        room = queue.popleft()
        for k, hall in enumerate(halls):
            if room in (hall.a, hall.b):
                other = hall.a + hall.b - room
                if routes[other] is None:
                    routes[other] = [*routes[room], k]
                    queue.append(other)
    return routes


def _scatter_rooms(rng: random.Random, count: int) -> tuple[_Canvas, list[Room]] | None:
    size = 12 + int(8 * math.sqrt(count))
    canvas, rooms = _Canvas(size), []
    for _ in range(600):
        w, h = rng.randint(4, 7), rng.randint(4, 7)
        x, y = rng.randint(1, size - w - 1), rng.randint(1, size - h - 1)
        pad = GAP - 1
        if all(x - pad > r.x + r.w or r.x - pad > x + w or y - pad > r.y + r.h or r.y - pad > y + h for r in rooms) and canvas.free(x, y, x + w - 1, y + h - 1):
            rooms.append(Room(x, y, w, h))
            canvas.carve(rooms[-1])
            if len(rooms) == count:
                return canvas, rooms
    return None


def _layout(rng: random.Random, tier: int, difficulty: float, gate: bool = False):
    """Rooms, corridors, locks and keys, player and exit; None when the draw does not work out. gate (doomai.maps.terrain): one
    more barrier on the way, which a switch elsewhere opens."""
    low, high, extra = ROOMS[tier]
    placed = _scatter_rooms(rng, rng.randint(low, high + int(extra * difficulty)))
    if placed is None:
        return None
    canvas, rooms = placed
    count = len(rooms)
    apart = lambda a, b: abs(2 * a.x + a.w - 2 * b.x - b.w) + abs(2 * a.y + a.h - 2 * b.y - b.h)  # noqa: E731
    pairs = sorted((apart(rooms[a], rooms[b]) * rng.uniform(1.0, 1.4), a, b) for a in range(count) for b in range(a))
    halls: list[_Hall] = []
    group = list(range(count))
    for _, a, b in pairs:
        if group[a] != group[b] and _join(rng, canvas, rooms, halls, a, b):
            group = [group[a] if g == group[b] else g for g in group]
    if len(set(group)) > 1:
        return None

    start = rng.randrange(count)
    routes = _routes(halls, count, start)
    far = [sum(len(halls[k].cells) + 6 for k in route) for route in routes]
    exit_room = max(range(count), key=lambda i: far[i])
    n_locks = {2: 0, 3: 1, 7: 2 + (rng.random() < 0.5)}.get(tier, 2)
    lockable = [k for k in routes[exit_room] if halls[k].door]
    if len(lockable) < n_locks + gate:
        return None
    chosen = set(rng.sample(lockable, n_locks + gate))
    locked = [k for k in routes[exit_room] if k in chosen]  # in the order they are met
    colours = rng.sample(list(KEYS), n_locks)
    if gate:
        colours.insert(rng.randint(0, n_locks), "G")
    zone = [sum(k in locked for k in route) for route in routes]

    joined = {frozenset((h.a, h.b)) for h in halls}
    loops = max(1, round(LOOPS * count))
    for _, a, b in pairs:
        if loops and zone[a] == zone[b] and exit_room not in (a, b) and frozenset((a, b)) not in joined and _join(rng, canvas, rooms, halls, a, b):
            loops -= 1

    player = _place(canvas, rooms[start], "P", rng)
    for i, (k, colour) in enumerate(zip(locked, colours)):
        # As in generate(): tier 4's keys are both in the open, tier 5's second key is behind the first lock, and the
        # bigger tiers mix the two.
        anywhere = tier == 4 or (tier >= 6 and rng.random() < (0.25 if tier == 6 else 0.5))
        zones = {0} if tier == 4 else set(range(i + 1)) if anywhere else {i}
        options = sorted((r for r in range(count) if zone[r] in zones and r != start), key=lambda r: -far[r])
        if not options:
            return None
        canvas.g[halls[k].door[0]][halls[k].door[1]] = colour
        if colour == "G":
            options = [r for r in range(count) if zone[r] <= i]
            rng.shuffle(options)
            if not any(_exit_switch(canvas, rooms[r], rng, _distances(canvas, player), "S") for r in options):
                return None
            continue
        _place(canvas, rooms[rng.choice(options[: (len(options) + 1) // 2])], KEYS[colour], rng)
    for k, hall in enumerate(halls):
        if k not in locked and hall.door and rng.random() < 0.4:
            canvas.g[hall.door[0]][hall.door[1]] = "D"
    for room in rooms:
        _add_pillars(canvas, room, rng, rng.choice((0, 0, 1, 2)))
    dist = _distances(canvas, player)
    exit_kind = "switch" if rng.random() < 0.3 and _exit_switch(canvas, rooms[exit_room], rng, dist) else "pad"
    if exit_kind == "pad" and not _exit_pad(canvas, rooms[exit_room], rng, dist):
        return None
    return canvas, rooms, start, [c for c in colours if c != "G"], exit_kind, halls


def generate_scatter(tier: int, seed: int, difficulty: float = 1.0, combat: float | None = None, extra_ammo: int = 0) -> Level:
    """A solvable scattered level with the contents of `tier` (2-7). difficulty, combat and extra_ammo as in generate()."""
    if tier not in SCATTER_TIERS:
        raise ValueError(f"tier must be one of {SCATTER_TIERS}")
    name = f"scatter-{tier}-{seed}-{difficulty:.3f}"
    rng = random.Random(name)
    for _ in range(200):
        built = _layout(rng, tier, difficulty)
        if built is None:
            continue
        canvas, rooms, start, locks, exit_kind, _halls = built
        lines = _crop(canvas)
        moves = solve(lines)
        if moves is None or not _all_reachable(lines):
            continue
        break
    else:
        raise RuntimeError(f"could not build a solvable scattered tier {tier} level for seed {seed}")
    angle = rng.randrange(0, 360, 45)  # before the enemies, whose number depends on the combat level

    low, high, extra = ENEMIES[tier]
    n, pool = _enemies(rng.randint(low, high + int(extra * difficulty)), HITSCAN + MELEE_PROJ + (HARD if tier >= 5 else []), combat)
    health_low, health_high, ammo_low, ammo_high, armor = ITEMS[tier]
    _populate(canvas, rooms, rng, n, pool, rng.randint(health_low, health_high), rng.randint(ammo_low, ammo_high), rng.randint(0, armor), skip_room=start)
    lines = _crop(canvas)
    if combat is None or combat > 0.0:
        lines = _add_weapons(lines, random.Random(f"weapons-{name}"))
    if extra_ammo:
        lines = _add_ammo(lines, random.Random(f"ammo-{name}"), extra_ammo)
    top = next(r for r, row in enumerate(canvas.g) if any(ch != "#" for ch in row)) - 1
    left = next(c for c in range(canvas.size) if any(row[c] != "#" for row in canvas.g)) - 1
    looks = {"seed": seed, "rooms": [(r.y - top, r.x - left, r.h, r.w) for r in rooms]}
    ticks = int(min(MAX_EPISODE_TICKS, max(TICK_FLOOR[tier], moves * 2 * TICKS_PER_STEP)))
    return Level("\n".join(lines), tier, seed, angle, ticks, exit_kind, locks, moves * 2, looks=looks)
