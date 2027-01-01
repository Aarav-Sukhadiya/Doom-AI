"""The seven tiers: from a few plain rooms (tier 1) to levels built to the measure of real maps (tier 7).

Tier 7 aims at the medians of the 58 Freedoom and 189 community maps: about 2450 cells of floor, a walk of about 5000 units from
start to exit, some ten floor heights, lifts, drops and a switch-opened gate on the way, about a hundred monsters of
every common kind, diagonal walls, solid decorations, damage floors, open sky, and keys on well under half the maps. What each
tier adds:

  1 one to three plain rooms, flat, a few weak enemies
  2 more rooms with doors, cut corners and different light
  3 loops, stairs, platforms, pillars and decorations; often one keycard
  4 lifts, drops, gates with a switch elsewhere, damage floors; the first hard enemies
  5 halfway to a real map in everything but size
  6 about 1500 cells, sixty monsters, hell knights and revenants among them
  7 a real map's size, monsters and mechanics

Rooms are scattered and joined as in doomai.maps.scatter, and heights come from doomai.maps.terrain, so no drop is a trap. Killing is
never needed. `difficulty` moves every number of a tier from about the tier before (0) to its own (1). Below 1, tier 4 brings its
features in one at a time and tier 5 mixes only a few per level (features_at); tiers 6 and 7 always have them all.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, replace

from doomai.maps.generate import COMBAT_HARD, COMBAT_MIXED, DIRS, KEYS, MAX_EPISODE_TICKS, WEAK, Level, Room, _Canvas, _distances, _exit_pad, _exit_switch, hard_share, solve, solve_path
from doomai.maps.grid import THINGS
from doomai.maps.scatter import GAP, _join, _routes
from doomai.maps.terrain import LIFT_TICKS, _heights
from doomai.pool.measure import AMMO, DAMAGE_PER, DROPS, MONSTERS

TICKS_PER_CELL = 36  # time for each cell of the shortest way out: about what real maps get (doomai.envs.exithint)
AMMO_RATIO = 2.0  # damage the ammo on a level can deal, per hit point of its monsters (the real maps' median)


@dataclass(frozen=True)
class Tier:
    """Pairs are the values at difficulty 0 and 1."""

    area: tuple[int, int]  # cells of floor
    rooms: tuple[int, int]
    route: tuple[int, int]  # cells from start to exit
    monsters: tuple[int, int]
    mix: str  # monster kinds, repeated by weight
    ticks: int  # shortest tick cap
    relief: float | None = None  # how far heights vary, doomai.maps.terrain's difficulty; None = flat
    lifts: bool = False
    keys: tuple[float, ...] = ()  # chance of at least one, two, three keycards
    gate: float = 0.0  # chance of a gate that a switch elsewhere opens
    loops: float = 0.0  # extra corridors per room
    doors: float = 0.0
    bevels: float = 0.0  # chance that a room corner is cut
    inside: float = 0.0  # pillars, platforms, pools and patches, per 30 cells of room
    pools: bool = False
    decor: float = 0.0  # solid decorations per 100 cells
    looks: bool = True  # every room its own light, ceiling and textures
    weapons: str = "g"


TIERS = {
    1: Tier((50, 130), (1, 3), (8, 14), (1, 3), "zi", 2100, looks=False),
    2: Tier((110, 210), (3, 5), (14, 24), (2, 5), "zzsiid", 3150, doors=0.5, bevels=0.3),
    3: Tier((190, 340), (4, 7), (22, 36), (4, 9), "zzsiid", 4200, relief=0.0, keys=(0.6,), loops=0.25, doors=0.4, bevels=0.4, inside=0.5, decor=0.8),
    4: Tier((320, 560), (6, 10), (32, 50), (8, 18), "zzzssiiiddcl", 4800, relief=0.35, lifts=True, keys=(0.5, 0.15), gate=0.35, loops=0.3, doors=0.35, bevels=0.5,
            inside=0.7, pools=True, decor=1.1, weapons="gn"),
    5: Tier((520, 920), (9, 14), (46, 66), (16, 36), "zzzsssiiiiddqckl", 5400, relief=0.6, lifts=True, keys=(0.45, 0.2), gate=0.5, loops=0.35, doors=0.3, bevels=0.55,
            inside=0.85, pools=True, decor=1.3, weapons="gnw"),
    6: Tier((880, 1550), (13, 19), (62, 88), (32, 65), "zzzzssssiiiiiidddqccckklHV", 6000, relief=0.8, lifts=True, keys=(0.42, 0.18, 0.05), gate=0.6, loops=0.35, doors=0.3,
            bevels=0.75, inside=1.15, pools=True, decor=1.4, weapons="gnwj"),
    7: Tier((1400, 2250), (18, 27), (84, 108), (60, 115), "zzzzzssssscccciiiiiiiiidddqkkkllHHVVMAOO", 6600, relief=1.0, lifts=True, keys=(0.4, 0.15, 0.05), gate=0.65, loops=0.4,
            doors=0.3, bevels=0.9, inside=1.3, pools=True, decor=1.5, weapons="gnwj"),
}
# What a player has to learn beyond walking, doors and keys, in the order tier 4 brings it in: lifts from the start, each of the others from
# this difficulty on. Full-size levels (difficulty 1, what validation plays) always have everything.
FEATURES = {"lift": 0.0, "ledge": 0.25, "gate": 0.5, "pool": 0.75}
PRACTISED = 0.6  # of the smaller tier 4 and 5 levels surely have the feature that is being learned
HARD_KINDS = "cklHVMAO"
BIG = "HVMAOk"  # need open floor around them
DECOR = (48, 2028, 2028, 2035, 2035, 30, 31, 32, 33, 35, 44, 45, 46, 55, 56, 57)  # columns, lamps, barrels, torches: radius 10 to 16
OPEN_GROUND = 7  # cells around the start without monsters


def _rooms(rng: random.Random, area: float, count: int) -> tuple[_Canvas, list[Room]]:
    """Rooms of very different sizes, about `area` cells together, the largest placed first."""
    size = 12 + int(math.sqrt(area / 0.31))
    canvas, rooms = _Canvas(size), []
    shares = [rng.uniform(0.35, 1.0) ** 2 for _ in range(count)]
    for share in sorted(shares, reverse=True):
        cells = 0.9 * area * share / sum(shares)
        for _ in range(80):
            w = math.sqrt(cells) * rng.uniform(0.7, 1.4)
            w, h = (max(4, min(22, round(v))) for v in (w, cells / w))
            x, y = rng.randint(2, size - w - 2), rng.randint(2, size - h - 2)
            if all(x - GAP >= r.x + r.w or r.x - GAP >= x + w or y - GAP >= r.y + r.h or r.y - GAP >= y + h for r in rooms):
                rooms.append(Room(x, y, w, h))
                canvas.carve(rooms[-1])
                break
    return canvas, rooms


def _connect(rng: random.Random, canvas: _Canvas, rooms: list[Room]) -> tuple[list[Room], list, list]:
    """Join the rooms into a tree of short corridors; rooms no corridor reaches are filled in again."""
    gap = lambda a, b: max(a.x - b.x - b.w, b.x - a.x - a.w, 0) + max(a.y - b.y - b.h, b.y - a.y - a.h, 0)  # noqa: E731
    pairs = sorted((gap(rooms[a], rooms[b]) * rng.uniform(1.0, 1.5), a, b) for a in range(len(rooms)) for b in range(a))
    halls: list = []
    group = list(range(len(rooms)))
    for _, a, b in pairs:
        if group[a] != group[b] and _join(rng, canvas, rooms, halls, a, b):
            group = [group[a] if g == group[b] else g for g in group]
    main = max(set(group), key=lambda g: sum(rooms[i].w * rooms[i].h for i in range(len(rooms)) if group[i] == g))
    keep = [i for i in range(len(rooms)) if group[i] == main]
    for i, room in enumerate(rooms):
        if i not in keep:
            for y, x in room.cells():
                canvas.g[y][x] = "#"
    for hall in halls:
        if hall.a not in keep:
            for y, x in hall.cells:
                canvas.g[y][x] = "#"
    halls = [h for h in halls if h.a in keep]
    new = {i: k for k, i in enumerate(keep)}
    for hall in halls:
        hall.a, hall.b = new[hall.a], new[hall.b]
    return [rooms[i] for i in keep], halls, [(d, new[a], new[b]) for d, a, b in pairs if a in new and b in new]


def _cut_corners(rng: random.Random, canvas: _Canvas, room: Room, chance: float) -> None:
    """Take corners off a room, as a triangle (diagonal walls, see _wedges) or now and then a rectangle."""
    most = min(room.w, room.h) // 2 - 1
    for top in (True, False):
        for left in (True, False):
            if most < 1 or rng.random() >= chance:
                continue
            k, square = rng.randint(1, min(5, most)), rng.random() < 0.25
            cells = []
            for i in range(k):
                for j in range(k if square else k - 1 - i):
                    cells.append((room.y + i if top else room.y + room.h - 1 - i, room.x + j if left else room.x + room.w - 1 - j))
            own = set(cells)
            inside = set(room.cells())
            if all((y + dy, x + dx) in inside or canvas.g[y + dy][x + dx] == "#" for y, x in own for dy, dx in DIRS.values()):
                for y, x in own:
                    canvas.g[y][x] = "#"


def _widen(rng: random.Random, canvas: _Canvas, hall, high: dict) -> None:
    """Make a corridor two cells wide, except beside its doors, gates and lifts."""
    sy, sx = rng.choice((-1, 1)), rng.choice((-1, 1))
    index = {cell: i for i, cell in enumerate(hall.cells)}
    special = [i for i, (y, x) in enumerate(hall.cells) if canvas.g[y][x] != "."]
    for i, (y, x) in enumerate(hall.cells):
        if any(abs(i - s) <= 1 for s in special):
            continue
        for q in ((y + sy, x), (y, x + sx), (y + sy, x + sx)):
            if canvas.g[q[0]][q[1]] != "#" or not (2 <= q[0] < canvas.size - 2 and 2 <= q[1] < canvas.size - 2):
                continue
            around = [(q[0] + a, q[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and canvas.g[q[0] + a][q[1] + b] != "#"]
            if all(n in index and abs(index[n] - i) <= 2 and index[n] not in special for n in around):
                canvas.g[q[0]][q[1]] = "."
                index[q] = i
                high[q] = high[y, x]


def _furnish(rng: random.Random, canvas: _Canvas, room: Room, spec: Tier, high: dict, patch) -> None:
    """Pillars, walls, platforms, ledges, pools and patches of light inside a room. Each keeps a ring of open floor around it, so
    none can close a way. patch(cells, kind) marks cells as an area of their own."""
    taken: set = set()
    for _ in range(round(spec.inside * room.w * room.h / 30 + rng.random() * 0.8) if spec.inside else 0):
        kind = rng.choice(("pillar", "pillar", "wall", "platform", "ledge", "ledge", "patch", "patch") + (("pool", "pool") if spec.pools else ()))
        long, short = rng.randint(2, 6), rng.randint(2, 4)
        h, w = {"pillar": (rng.randint(1, 2), rng.randint(1, 2)), "wall": (1, long)}.get(kind, (short, long))
        if rng.random() < 0.5:
            h, w = w, h
        if w > room.w - 2 or h > room.h - 2:
            continue
        y0, x0 = rng.randint(room.y + 1, room.y + room.h - 1 - h), rng.randint(room.x + 1, room.x + room.w - 1 - w)
        cells = {(y, x) for y in range(y0, y0 + h) for x in range(x0, x0 + w)}
        ring = {(y, x) for y in range(y0 - 1, y0 + h + 1) for x in range(x0 - 1, x0 + w + 1)} - cells
        if cells & taken or any(canvas.g[y][x] != "." for y, x in cells | ring) or len({high[c] for c in cells | ring}) > 1:
            continue
        taken |= cells | ring
        by = {"platform": rng.choice((-24, -16, -8, 8, 16, 24)), "ledge": rng.choice((40, 56, 72)), "pool": rng.choice((-8, -16))}.get(kind, 0)
        if kind in ("pillar", "wall"):
            for y, x in cells:
                canvas.g[y][x] = "#"
            continue
        if spec.relief is not None:
            for cell in cells:
                high[cell] += by
        patch(cells, "pool" if kind == "pool" else "patch")


def _wedges(lines: list[str], high: list, region: list) -> list[tuple[int, int, str]]:
    """Floor cells in a corner of plain rock with open floor all the way round the other side: their corner is cut diagonally."""
    out = []
    for r in range(1, len(lines) - 1):
        for c in range(1, len(lines[0]) - 1):
            if lines[r][c] != ".":
                continue
            for corner, (dy, dx) in {"NE": (-1, 1), "SE": (1, 1), "SW": (1, -1), "NW": (-1, -1)}.items():
                open_side = ((r - dy, c), (r, c - dx), (r - dy, c - dx))
                if lines[r + dy][c] == lines[r][c + dx] == "#" and all(lines[y][x] == "." and high[y][x] == high[r][c] and region[y][x] == region[r][c] for y, x in open_side):
                    out.append((r, c, corner))
    # Two cut cells side by side would leave no way between them.
    cut = {(r, c) for r, c, _ in out}
    return [(r, c, k) for r, c, k in out if not any((r + dy, c + dx) in cut for dy, dx in DIRS.values())]


def _reach(lines: list[str], high: list, blocked: set, closed: str = "") -> dict[tuple[int, int], int]:
    """Steps from the start to every cell the player can walk to, with doors open unless listed in `closed`."""
    start = next((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "P")
    dist, queue = {start: 0}, deque([start])
    while queue:
        r, c = queue.popleft()
        for dy, dx in DIRS.values():
            n = (r + dy, c + dx)
            ch = lines[n[0]][n[1]]
            if n in dist or ch in "#XS" or ch in closed or n in blocked or (ch != "L" and high[n[0]][n[1]] - high[r][c] > 24):
                continue
            dist[n] = dist[r, c] + 1
            queue.append(n)
    return dist


def _decorate(rng: random.Random, lines: list[str], region: list, count: int, skip: set) -> list[tuple[int, int, int]]:
    """Solid decorations where the floor around them stays in one piece."""
    circle = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    out, near = [], set()
    cells = [(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "."]
    rng.shuffle(cells)
    for r, c in cells:
        if len(out) >= count:
            break
        around = [(r + a, c + b) for a, b in circle]
        if (r, c) in near or any(lines[y][x] not in "#." or (y, x) in skip or lines[y][x] == "." and region[y][x] != region[r][c] for y, x in [(r, c), *around]):
            continue
        free = [lines[y][x] == "." for y, x in around]
        if sum(free) < 4 or sum(free[k] and not free[k - 1] for k in range(8)) > 1:
            continue
        out.append((r, c, rng.choice(DECOR)))
        near |= {(r + a, c + b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)}
    return out


def _layout(rng: random.Random, spec: Tier, d: float, n_keys: int, gate: bool):
    """Everything but the monsters and items, or None when the draw does not work out."""
    at = lambda pair: pair[0] + (pair[1] - pair[0]) * d  # noqa: E731
    area = at(spec.area) * rng.uniform(0.85, 1.15)
    canvas, rooms = _rooms(rng, area, max(1, round(at(spec.rooms) * rng.uniform(0.8, 1.2))))
    rooms, halls, pairs = _connect(rng, canvas, rooms)
    if sum(r.w * r.h for r in rooms) < 0.6 * area:
        return None
    for room in rooms:
        _cut_corners(rng, canvas, room, spec.bevels)

    # Start and exit about the tier's walk apart; keys make it longer, so they ask for a shorter one.
    count = len(rooms)
    target = at(spec.route) * rng.uniform(0.8, 1.2) / (1.0 + 0.35 * n_keys + 0.2 * gate)
    middle = []
    for room in rooms:
        cells = [(y, x) for y, x in room.cells() if canvas.g[y][x] == "."]
        middle.append(min(cells, key=lambda p: abs(p[0] - room.y - room.h / 2) + abs(p[1] - room.x - room.w / 2)))
    far = [_distances(canvas, m) for m in middle]
    options = [(abs(far[a][middle[b]] - target) + rng.uniform(0, 4), a, b) for a in range(count) for b in range(count) if a != b] or [(0, 0, 0)]
    start = exit_room = None
    for _, a, b in sorted(options)[:12]:
        route = _routes(halls, count, a)[b]
        lockable = [k for k in route if halls[k].door]
        if len(lockable) >= n_keys + gate:
            start, exit_room = a, b
            break
    if start is None:
        return None
    routes = _routes(halls, count, start)
    chosen = set(rng.sample(lockable, n_keys + gate))
    locked = [k for k in route if k in chosen]  # in the order they are met
    colours = rng.sample(list(KEYS), n_keys)
    if gate:
        colours.insert(rng.randint(0, n_keys), "G")
    zone = [sum(k in chosen for k in r) for r in routes]
    joined = {frozenset((h.a, h.b)) for h in halls}
    loops = round(spec.loops * count)
    for _, a, b in pairs:  # loops never lead past a lock
        if loops and zone[a] == zone[b] and frozenset((a, b)) not in joined and _join(rng, canvas, rooms, halls, a, b):
            loops -= 1

    free = [(y, x) for y, x in rooms[start].cells() if canvas.g[y][x] == "."]
    player = rng.choice(free)
    canvas.g[player[0]][player[1]] = "P"
    dist = _distances(canvas, player)
    for i, (k, colour) in enumerate(zip(locked, colours)):
        canvas.g[halls[k].door[0]][halls[k].door[1]] = colour
        behind_last = [r for r in range(count) if zone[r] <= i and (r != start or count < 3)]
        rng.shuffle(behind_last)
        detour = {r: far[start][middle[r]] + far[r][middle[exit_room]] for r in behind_last}
        behind_last = sorted(behind_last, key=detour.get)[: max(1, len(behind_last) // 2)]  # not at the far end of the map
        rng.shuffle(behind_last)
        if colour == "G":
            if not any(_exit_switch(canvas, rooms[r], rng, dist, "S") for r in behind_last):
                return None
            continue
        spots = [(y, x) for r in behind_last[:1] for y, x in rooms[r].cells() if canvas.g[y][x] == "."]
        if not spots:
            return None
        y, x = rng.choice(spots)
        canvas.g[y][x] = KEYS[colour]
    for k, hall in enumerate(halls):
        if k not in chosen and hall.door and rng.random() < spec.doors:
            canvas.g[hall.door[0]][hall.door[1]] = "D"
    exit_kind = "switch" if rng.random() < 0.4 and _exit_switch(canvas, rooms[exit_room], rng, dist) else "pad"
    if exit_kind == "pad" and not _exit_pad(canvas, rooms[exit_room], rng, dist):
        return None

    features: list[str] = ["gate"] if gate else []
    if spec.relief is None:
        high = {(y, x): 0 for y in range(canvas.size) for x in range(canvas.size) if canvas.g[y][x] != "#"}
    else:
        high, used = _heights(rng, canvas, rooms, halls, start, spec.relief, lifts=spec.lifts)
        features += used
    if spec.loops:
        for hall in halls:
            if rng.random() < 0.6:
                _widen(rng, canvas, hall, high)

    region, areas = {}, []
    for i, room in enumerate(rooms):
        areas.append({"kind": "sky" if spec.looks and count > 4 and rng.random() < 0.15 else "room"})
        region.update({cell: i for cell in room.cells()})
    for hall in halls:
        areas.append({"kind": "pool" if spec.pools and len(hall.cells) < 9 and rng.random() < 0.06 else "hall"})
    for (y, x) in high:  # corridors, widened ones included: the area of the nearest corridor cell
        if (y, x) not in region and canvas.g[y][x] != "#":
            region[y, x] = -1
    for k, hall in enumerate(halls):
        todo = [c for c in hall.cells]
        while todo:
            y, x = todo.pop()
            if region.get((y, x)) == -1:
                region[y, x] = count + k
                todo += [(y + dy, x + dx) for dy, dx in DIRS.values()]

    def patch(cells, kind):
        areas.append({"kind": kind, "of": region[next(iter(cells))]})
        region.update({cell: len(areas) - 1 for cell in cells})
        features.append(kind)

    for room in rooms:
        _furnish(rng, canvas, room, spec, high, patch)

    open_rows = [r for r in range(canvas.size) if any(ch != "#" for ch in canvas.g[r])]
    open_cols = [c for c in range(canvas.size) if any(row[c] != "#" for row in canvas.g)]
    ys, xs = range(open_rows[0] - 1, open_rows[-1] + 2), range(open_cols[0] - 1, open_cols[-1] + 2)
    lines = ["".join(canvas.g[y][x] for x in xs) for y in ys]
    heights = [[high.get((y, x), 0) for x in xs] for y in ys]
    regions = [[region.get((y, x), 0) for x in xs] for y in ys]
    return lines, heights, regions, areas, exit_kind, [c for c in colours if c != "G"], features


def _monsters(rng: random.Random, spec: Tier, count: int, spots: list, on_way: list, big: set) -> list[tuple[tuple[int, int], str]]:
    """Cells and kinds of a level's monsters, in groups of one to five of a kind."""
    free, out = set(spots), []
    for _ in range(40 * count):
        if len(out) >= count or not free:
            break
        kind = rng.choice(spec.mix)
        centre = rng.choice(on_way if on_way and rng.random() < 0.25 else spots)
        here = [(r, c) for r in range(centre[0] - 3, centre[0] + 4) for c in range(centre[1] - 3, centre[1] + 4) if (r, c) in free and (kind not in BIG or (r, c) in big)]
        for cell in rng.sample(here, min(len(here), count - len(out), 1 if kind in BIG else rng.randint(1, 5 if count > 20 else 2))):
            out.append((cell, kind))
            size = 2 if kind in BIG else 0
            free -= {(cell[0] + a, cell[1] + b) for a in range(-size, size + 1) for b in range(-size, size + 1)}
    rng.shuffle(out)
    return out


def _thin(monsters: list, spec: Tier, combat: float | None) -> list:
    """The monsters of a practice level at a combat level, by generate()'s rules: fewer, the weak kinds first, hard ones last."""
    if combat is None or combat >= 1.0:
        return monsters
    if combat <= 0.0 or not monsters:
        return []
    kept = monsters[: max(1, round(len(monsters) * combat))]
    easy = [k for k in spec.mix if k in WEAK] if combat < COMBAT_MIXED else [k for k in spec.mix if k not in HARD_KINDS]
    share = hard_share(combat) if combat >= COMBAT_HARD else 0.0
    return [(cell, kind if kind in easy or (kind in HARD_KINDS and (17 * i % 40) / 40 < share) else easy[i % len(easy)]) for i, (cell, kind) in enumerate(kept)]


def _items(rng: random.Random, spec: Tier, monsters: list) -> tuple[list[str], list[str]]:
    """Weapons, and ammo, health and armour to match the full set of monsters."""
    weapons = [w for w in spec.weapons if rng.random() < (0.9 if w == "g" and len(monsters) > 8 else 0.55)]
    hp = sum(MONSTERS[THINGS[k]][1] for _, k in monsters)
    damage = lambda kind, table: sum(n * DAMAGE_PER[a] for a, n in table.get(kind, {}).items())  # noqa: E731
    have = 500.0 + sum(damage(THINGS[k], DROPS) for _, k in monsters) + sum(damage(THINGS[w], AMMO) for w in weapons)
    kinds = "aaU" if len(monsters) < 8 else "aauuUUe" + ("J" if "j" in weapons else "")
    items = [rng.choice(kinds) for _ in range(rng.randint(0, 2))]
    while have + sum(damage(THINGS[k], AMMO) for k in items) < AMMO_RATIO * hp:
        items.append(rng.choice(kinds))
    items += [rng.choice("hhm" if len(monsters) < 8 else "hmm") for _ in range(round(len(monsters) * rng.uniform(0.15, 0.35)) + rng.randint(0, 1))]
    items += [rng.choice("vvo") for _ in range(rng.randint(0, 1 + len(monsters) // 20))]
    items += ["W"] * (len(monsters) > 40 and rng.random() < 0.4)
    return weapons, items


def clear_lines(level: Level) -> list[str]:
    """The level's grid with cut corners and decorations as walls: where a walker can go from cell middle to cell middle."""
    rows = [list(line) for line in level.grid.splitlines()]
    for r, c, _ in [*level.looks.get("wedges", ()), *level.looks.get("decor", ())]:
        rows[r][c] = "#"
    return ["".join(row) for row in rows]


def features_at(tier: int, seed: int, difficulty: float) -> tuple[set[str], str | None]:
    """The features a level may have and the one it is to have, if any. Tier 4 adds them one by one, the newest the one to have; tier 5
    mixes one kind, then two, then three; from difficulty 0.75 on, and in the other tiers, nothing is held back."""
    if tier not in (4, 5) or difficulty >= 1.0:
        return set(FEATURES), None
    rng = random.Random(f"features-{tier}-{seed}-{difficulty:.3f}")
    known = [f for f, at in FEATURES.items() if difficulty >= at]
    may = known if tier == 4 else rng.sample(list(FEATURES), len(known))
    return set(may), may[-1] if rng.random() < PRACTISED else None


def generate_ladder(tier: int, seed: int, difficulty: float = 1.0, combat: float | None = None, extra_ammo: int = 0) -> Level:
    """A solvable level of `tier` (1-7). Arguments as in doomai.maps.generate.generate, which calls this."""
    spec = TIERS[tier]
    name = f"ladder-{tier}-{seed}-{difficulty:.3f}"
    rng = random.Random(name)
    # Decided before the tries: levels with locks fail more often, and drawing again each time would make them rare.
    draw, gate = rng.random(), rng.random() < spec.gate
    n_keys = sum(draw < chance for chance in spec.keys)
    may, practised = features_at(tier, seed, difficulty)
    gate = "gate" in may and (gate or practised == "gate")
    spec = replace(spec, lifts=spec.lifts and "lift" in may, pools=spec.pools and "pool" in may)
    for attempt in range(1, 600):
        if attempt % 60 == 0:  # too small a level for its locks: one fewer
            n_keys, gate = (n_keys - 1, gate) if n_keys else (0, False)
        built = _layout(rng, spec, difficulty, n_keys, gate)
        if built is None:
            continue
        lines, heights, region, areas, exit_kind, locks, features = built
        if "ledge" in features and "ledge" not in may or attempt < 110 and practised and practised not in features:
            continue
        wedges = _wedges(lines, heights, region) if spec.bevels else []
        cut = {(r, c) for r, c, _ in wedges}
        floor = sum(ch not in "#XS" for line in lines for ch in line)
        decor = _decorate(rng, lines, region, round(spec.decor * floor / 100), cut)
        blocked = cut | {(r, c) for r, c, _ in decor}
        clear = [[("#" if (r, c) in blocked else ch) for c, ch in enumerate(line)] for r, line in enumerate(lines)]
        clear = ["".join(row) for row in clear]
        path = solve_path(clear, heights)
        moves = len(path or ()) - 1
        if path is None or any(solve([line.replace(k, "." if k != "S" else "#") for line in clear], heights) is not None for k in [KEYS[c] for c in locks] + ["S"] * ("gate" in features)):
            continue  # no way out, or a way round a lock
        wanted = spec.route[0] + (spec.route[1] - spec.route[0]) * difficulty
        if not 0.5 * wanted <= moves <= 1.7 * wanted and tier > 1:
            continue
        break
    else:
        raise RuntimeError(f"could not build a solvable tier {tier} level for seed {seed}")
    angle = rng.randrange(0, 360, 45)

    # Monsters and items have a random stream of their own: the layout is the same at every combat level.
    crng = random.Random(f"contents-{name}")
    dist = _reach(lines, heights, blocked)
    empty = [(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "." and (r, c) not in blocked]
    free = set(empty)
    big = {(r, c) for r, c in empty if all((r + a, c + b) in free and heights[r + a][c + b] == heights[r][c] for a in (-1, 0, 1) for b in (-1, 0, 1))}
    beside = {(r + dy, c + dx) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch in "DRBYGLSX" for dy, dx in DIRS.values()}
    near = OPEN_GROUND if tier > 1 else 3
    spots = [cell for cell in empty if cell not in beside and dist.get(cell, 99) > near]
    low, high = spec.monsters
    count = round((low + (high - low) * difficulty) * crng.uniform(0.75, 1.15))
    beat = {(r + a, c + b) for r, c in path for a in range(-4, 5) for b in range(-4, 5)}
    monsters = _monsters(crng, spec, max(1, count), spots, [cell for cell in spots if cell in beat], big)
    weapons, items = _items(crng, spec, monsters)
    for _ in range(extra_ammo):
        items.append(crng.choice("aae"))
    rows = [list(line) for line in lines]
    where = {cell for cell, _ in monsters}
    walkable = sorted(cell for cell in empty if cell in dist and cell not in where and cell not in beside)
    crng.shuffle(walkable)
    early = sorted(walkable[: max(1, len(walkable) // 2)], key=lambda cell: dist[cell])
    for kind in weapons:  # in the nearer half of the level
        if early:
            cell = early.pop(crng.randrange(max(1, len(early) // 2)))
            walkable.remove(cell)
            if combat is None or combat > 0.0:
                rows[cell[0]][cell[1]] = kind
    for kind, (r, c) in zip(items, walkable):
        rows[r][c] = kind
    for (r, c), kind in _thin(monsters, spec, combat):
        rows[r][c] = kind

    ticks = int(min(MAX_EPISODE_TICKS, max(spec.ticks, moves * TICKS_PER_CELL) + LIFT_TICKS * sum(lines[r][c] == "L" for r, c in path)))
    looks = {"seed": seed, "region": region, "areas": areas, "heights": heights, "wedges": wedges, "decor": decor} if spec.looks else {"seed": seed, "region": [[0] * len(lines[0]) for _ in lines], "areas": [{"kind": "room"}], "heights": heights}
    return Level("\n".join("".join(row) for row in rows), tier, seed, angle, ticks, exit_kind, locks, moves * 2, ",".join(sorted(set(features))), looks=looks)
