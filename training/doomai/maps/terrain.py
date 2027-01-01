"""Practice levels with the things real maps are full of: stairs, raised and sunken rooms, ledges to drop off, lifts, gates
that a switch elsewhere opens, and rooms that are not plain rectangles (--terrain-share, logged as tier 19).

They are scattered-rooms levels (doomai.maps.scatter) with a floor height for every cell. Every corridor that the way to a
room depends on can be walked both ways, by stairs or by a lift, so no drop is ever a trap; only the extra corridors that
close loops may be one-way ledges. How many of these features a level has, and how high they go, grows with its
difficulty, together with its size and enemies. Practice only: validation and the tests do not play them.
"""

from __future__ import annotations

import random
from collections import deque

from doomai.maps.generate import DIRS, HARD, HITSCAN, MAX_EPISODE_TICKS, MELEE_PROJ, TICK_FLOOR, Level, _add_ammo, _add_weapons, _all_reachable, _crop, _enemies, _populate, solve
from doomai.maps.scatter import ENEMIES, ITEMS, SCATTER_TIERS, TICKS_PER_STEP, _layout

STEP = 24  # the highest step the player can walk up
LIFT_TICKS = 350  # extra time for each lift: call it, wait, ride


def _heights(rng: random.Random, canvas, rooms: list, halls: list, start: int, difficulty: float, lifts: bool = True) -> tuple[dict, list[str]]:
    """A floor height for every open cell, and the features used. Marks lift cells on the canvas; without `lifts`, stairs take their place."""
    share = 0.35 + 0.65 * difficulty  # of the corridors that change height
    top = 32 + round(12 * difficulty) * 8  # the most one corridor climbs or falls: 32 to 128 units
    high, used = {start: 0}, []
    cell_height: dict[tuple[int, int], int] = {}
    tree, queue = set(), deque([start])
    while queue:
        a = queue.popleft()
        for k, hall in enumerate(halls):
            if k in tree or a not in (hall.a, hall.b) or hall.a + hall.b - a in high:
                continue
            tree.add(k)
            b = hall.a + hall.b - a
            cells = hall.cells if hall.a == a else hall.cells[::-1]
            n, change = len(cells), 0
            lift_at = [i for i in range(1, n - 1) if all(canvas.g[y][x] == "." for y, x in cells[i - 1 : i + 2])]
            if rng.random() < share:
                change = rng.choice((-1, 1)) * 8 * rng.randint(2, top // 8)
            if lifts and change and lift_at and abs(change) >= 48 and rng.random() < 0.5:
                at = rng.choice(lift_at)
                upper = high[a] + max(0, change)
                for i, cell in enumerate(cells):
                    cell_height[cell] = high[a] + (change if i > at else 0)
                cell_height[cells[at]] = upper
                canvas.g[cells[at][0]][cells[at][1]] = "L"
                used.append("lift")
            else:
                change = max(-STEP * (n + 1), min(STEP * (n + 1), change))
                change = int(change / 8) * 8
                for i, cell in enumerate(cells):
                    cell_height[cell] = high[a] + round(change * (i + 1) / (n + 1) / 8) * 8
                if change:
                    used.append("stairs")
            high[b] = high[a] + change
            queue.append(b)
    for k, hall in enumerate(halls):
        if k in tree:
            continue
        low, up, cells = hall.a, hall.b, hall.cells
        if high[low] > high[up]:
            low, up, cells = up, low, cells[::-1]
        rise, n = high[up] - high[low], len(cells)
        if rise <= 16 * (n + 1):
            for i, cell in enumerate(cells):
                cell_height[cell] = high[low] + round(rise * (i + 1) / (n + 1) / 8) * 8
        else:  # a ledge: the whole corridor lies high, and its low end is a drop
            for cell in cells:
                cell_height[cell] = high[up]
            used.append("ledge")
    for i, room in enumerate(rooms):
        for cell in room.cells():
            cell_height[cell] = high[i]
        if room.w >= 5 and room.h >= 5 and rng.random() < share:  # a low platform or pit in the middle
            w, h = rng.randint(2, room.w - 3), rng.randint(2, room.h - 3)
            x, y = rng.randint(room.x + 1, room.x + room.w - 1 - w), rng.randint(room.y + 1, room.y + room.h - 1 - h)
            by = rng.choice((-24, -16, 16, 24))
            for yy in range(y, y + h):
                for xx in range(x, x + w):
                    cell_height[yy, xx] = high[i] + by
            used.append("platform")
    return cell_height, used


def _notch(rng: random.Random, canvas, rooms: list, difficulty: float) -> int:
    """Fill corners of rooms with rock, where nothing stands and no corridor starts, so rooms are L, T and Z shaped."""
    done = 0
    for room in rooms:
        for top in (True, False):
            for left in (True, False):
                if rng.random() >= 0.2 + 0.4 * difficulty:
                    continue
                h, w = rng.randint(1, max(1, room.h // 2 - 1)), rng.randint(1, max(1, room.w // 2 - 1))
                ys = range(room.y, room.y + h) if top else range(room.y + room.h - h, room.y + room.h)
                xs = range(room.x, room.x + w) if left else range(room.x + room.w - w, room.x + room.w)
                cells = {(y, x) for y in ys for x in xs}
                inside = set(room.cells())
                around = {(y + dy, x + dx) for y, x in cells for dy, dx in DIRS.values()} - inside
                if any(canvas.g[y][x] != "." for y, x in cells) or any(canvas.g[y][x] != "#" for y, x in around):
                    continue
                for y, x in cells:
                    canvas.g[y][x] = "#"
                if _all_reachable(_crop(canvas)):
                    done += 1
                else:  # it cut a cell off (a pillar beside it)
                    for y, x in cells:
                        canvas.g[y][x] = "."
    return done


def generate_terrain(tier: int, seed: int, difficulty: float = 1.0, combat: float | None = None, extra_ammo: int = 0) -> Level:
    """A solvable scattered level with real-map features and the contents of `tier` (2-7). Arguments as in generate()."""
    if tier not in SCATTER_TIERS:
        raise ValueError(f"tier must be one of {SCATTER_TIERS}")
    name = f"terrain-{tier}-{seed}-{difficulty:.3f}"
    rng = random.Random(name)
    for _ in range(400):
        gate = rng.random() < 0.2 + 0.4 * difficulty
        built = _layout(rng, tier, difficulty, gate)
        if built is None:
            continue
        canvas, rooms, start, locks, exit_kind, halls = built
        if not _all_reachable(_crop(canvas)):
            continue
        notches = _notch(rng, canvas, rooms, difficulty)
        cell_height, used = _heights(rng, canvas, rooms, halls, start, difficulty)
        top = next(r for r, row in enumerate(canvas.g) if any(ch != "#" for ch in row)) - 1
        left = next(c for c in range(canvas.size) if any(row[c] != "#" for row in canvas.g)) - 1
        lines = _crop(canvas)
        heights = [[cell_height.get((r + top, c + left), 0) for c in range(len(lines[0]))] for r in range(len(lines))]
        moves = solve(lines, heights)
        if moves is not None:
            break
    else:
        raise RuntimeError(f"could not build a solvable terrain tier {tier} level for seed {seed}")
    angle = rng.randrange(0, 360, 45)

    low, high, extra = ENEMIES[tier]
    n, pool = _enemies(rng.randint(low, high + int(extra * difficulty)), HITSCAN + MELEE_PROJ + (HARD if tier >= 5 else []), combat)
    health_low, health_high, ammo_low, ammo_high, armor = ITEMS[tier]
    _populate(canvas, rooms, rng, n, pool, rng.randint(health_low, health_high), rng.randint(ammo_low, ammo_high), rng.randint(0, armor), skip_room=start)
    lines = _crop(canvas)
    if combat is None or combat > 0.0:
        lines = _add_weapons(lines, random.Random(f"weapons-{name}"))
    if extra_ammo:
        lines = _add_ammo(lines, random.Random(f"ammo-{name}"), extra_ammo)
    looks = {"seed": seed, "rooms": [(r.y - top, r.x - left, r.h, r.w) for r in rooms], "heights": heights}
    ticks = int(min(MAX_EPISODE_TICKS, max(TICK_FLOOR[tier], moves * 2 * TICKS_PER_STEP) + LIFT_TICKS * used.count("lift")))
    features = sorted(set(used) | ({"gate"} if gate else set()) | ({"notch"} if notches else set()))
    return Level("\n".join(lines), tier, seed, angle, ticks, exit_kind, locks, moves * 2, ",".join(features), looks=looks)
