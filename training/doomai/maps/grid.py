"""Compile ASCII grid layouts into UDMF (zdoom namespace) WADs in the same format as the template fixtures.

Legend (one character per 64x64 cell; row 0 is the top / north edge):
  #  wall                 .  floor              P  player start (faces east)
  E  walk-over exit pad   X  exit switch (wall cell; USE its face from an adjacent floor cell)
  D  door                 R/B/Y  red/blue/yellow locked door
  r/b/y  red/blue/yellow key card
  z zombieman  s shotgun guy  c chaingunner  i imp  d demon  k cacodemon  l lost soul
  h stimpack  m medikit  a clip  e shell box  g shotgun  n chaingun  o green armor  v armor bonus
More of what real maps hold (doomai.maps.ladder):
  q spectre  H hell knight  V revenant  M mancubus  A arachnotron  O baron
  u bullet box  U shells  J rocket box  w super shotgun  j rocket launcher  W soulsphere
Mechanics found in real maps (used by practice levels only):
  L  lift: raised to the high floor; USE its face from below to lower it, ride it up
  =  high floor (96 units up), reached by a lift; things and exits in a high area sit on it
  T  teleporter pad (step on it to arrive at t)    t  teleport destination
  S  remote switch (wall cell; USE it to open every G)    G  gate: a door only the switch opens
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from doom_env.wad import Lump, write_wad

CELL = 64

ROOM_STYLES = [
    ("FLOOR0_1", "STARTAN2"),
    ("FLAT1", "STONE2"),
    ("FLAT14", "BROWN1"),
    ("FLOOR4_8", "GRAY1"),
    ("FLOOR4_8", "STARTAN3"),
    ("FLOOR5_1", "BROWN96"),
    ("FLAT20", "TEKGREN2"),
    ("FLOOR1_1", "COMPBLUE"),
    ("FLAT5_5", "WOOD1"),
    ("RROCK19", "STONE3"),
    ("FLOOR7_1", "BROWNGRN"),
    ("FLAT3", "METAL1"),
    ("GRNROCK", "GSTONE1"),
]

DOOR_STYLE = {"D": ("BIGDOOR2", 0), "R": ("DOORRED", 129), "B": ("DOORBLU", 130), "Y": ("DOORYEL", 131)}

THINGS = {
    "P": 1,
    "r": 13, "b": 5, "y": 6,
    "z": 3004, "s": 9, "c": 65, "i": 3001, "d": 3002, "k": 3005, "l": 3006,
    "h": 2011, "m": 2012, "a": 2007, "e": 2049, "g": 2001, "n": 2002, "o": 2018, "v": 2015,
    "t": 14,
    "q": 58, "H": 69, "V": 66, "M": 67, "A": 68, "O": 3003,
    "u": 2048, "U": 2008, "J": 2046, "w": 82, "j": 2003, "W": 2013,
}
HIGH = 96  # floor height of "=" areas and of a raised lift
LIFT_TAG, GATE_TAG, TELEPORT_TID = 10, 20, 1
SWITCH_TEXTURE = {"X": "SW1EXIT", "S": "SW1BRN1"}

# Looks of scattered-room levels (compile_grid's looks): floors at most one step up from the corridors, which stay at 0.
CEILINGS = ("CEIL1_1", "CEIL3_3", "CEIL3_5", "CEIL4_2", "CEIL5_1", "FLAT20")
FLOOR_HEIGHTS = (0, 0, 8, 16, 24)
HEAD_ROOM = (96, 112, 128, 160, 192)
LIGHTS = tuple(range(112, 256, 16))

# Looks of ladder levels (looks["areas"]): textures the Freedoom 2 maps use, a spread of light levels, damage floors.
REAL_WALLS = (
    "STARTAN2", "STARTAN3", "STARGR1", "STARGR2", "STARG1", "STARG2", "STARBR2", "STONE", "STONE2", "STONE3", "STONE6", "METAL", "METAL1",
    "METAL2", "METAL3", "METAL5", "BROWN1", "BROWN96", "BROWNGRN", "BROWNHUG", "BRONZE1", "BRONZE3", "BRICK1", "BRICK8", "BRICK10", "BIGBRIK1",
    "BIGBRIK2", "GRAY1", "GRAY7", "GRAYBIG", "GSTONE1", "MARBLE1", "MARBGRAY", "ROCK4", "ROCK5", "ROCKRED1", "TANROCK5", "ASHWALL2", "ASHWALL4",
    "ASHWALL7", "TEKGREN1", "TEKGREN2", "TEKGREN3", "TEKWALL1", "TEKWALL4", "TEKWALL6", "COMPBLUE", "COMPTILE", "SHAWN1", "SHAWN2", "SILVER1",
    "WOOD1", "WOOD8", "WOODMET1", "CEMENT7", "SP_HOT1", "REDWALL", "PIPEWAL1", "ICKWALL1", "BSTONE2",
)
REAL_ACCENTS = (
    "SUPPORT2", "SUPPORT3", "COMPSTA1", "COMPSTA2", "COMPTALL", "COMPWERD", "COMPUTE1", "COMPSPAN", "COMP2", "LITE3", "LITE4", "LITE5", "LITEBLU1",
    "LITEBLU4", "PIPES", "SPACEW3", "EGSUPRT3", "AQSUPP04", "AQSUPP08", "MARBFACE", "SKULWAL3", "SFALL1", "WFALL1", "PLANET1", "METAL7",
)
REAL_FLATS = (
    "FLOOR0_1", "FLOOR0_3", "FLOOR1_6", "FLOOR4_6", "FLOOR4_8", "FLOOR5_1", "FLOOR5_3", "FLOOR6_1", "FLOOR6_2", "FLOOR7_1", "FLOOR7_2", "FLAT1",
    "FLAT3", "FLAT5_2", "FLAT5_3", "FLAT5_4", "FLAT5_5", "FLAT10", "FLAT14", "FLAT19", "FLAT20", "FLAT22", "FLAT23", "SLIME13", "SLIME14", "SLIME15",
    "SLIME16", "MFLR8_1", "MFLR8_2", "RROCK03", "RROCK04", "RROCK09", "RROCK10", "RROCK11", "RROCK16", "RROCK17", "RROCK18", "RROCK19", "DEM1_5",
    "DEM1_6", "GRASS1", "CEIL5_1", "CEIL5_2",
)
REAL_CEILINGS = CEILINGS + ("CEIL5_2", "FLAT5_4", "FLAT19", "FLAT23", "FLOOR7_1", "MFLR8_1", "RROCK03", "SLIME14", "SLIME15")
REAL_LIGHTS = (96, 112, 128, 128, 144, 144, 144, 160, 160, 160, 176, 176, 192, 208, 224)
POOL_FLATS = ("NUKAGE1", "LAVA1", "SLIME01")
DAMAGE_FLOOR = 69  # UDMF sector special: 5 damage a second or so, Doom's nukage

SOLID = {"#", "X", "S"}
KNOWN = SOLID | set(DOOR_STYLE) | set(THINGS) | {".", "E", "T", "L", "=", "G"}


@dataclass
class _Builder:
    rows: int
    vertices: dict[tuple[int, int], int] = field(default_factory=dict)
    sectors: list[str] = field(default_factory=list)
    sidedefs: list[str] = field(default_factory=list)
    linedefs: list[str] = field(default_factory=list)

    def vertex(self, x: int, y: int) -> int:
        return self.vertices.setdefault((x, y), len(self.vertices))

    def side(self, sector: int, top: str = "-", middle: str = "-", bottom: str = "-") -> int:
        self.sidedefs.append(
            f'sidedef {{ sector = {sector}; texturetop = "{top}"; texturemiddle = "{middle}"; texturebottom = "{bottom}"; }}'
        )
        return len(self.sidedefs) - 1


def _edge(r: int, c: int, side: str, rows: int) -> tuple[tuple[int, int], tuple[int, int]]:
    x0, x1 = c * CELL, (c + 1) * CELL
    y0 = (rows - 1 - r) * CELL
    y1 = y0 + CELL
    return {
        "W": ((x0, y0), (x0, y1)),
        "E": ((x1, y1), (x1, y0)),
        "N": ((x0, y1), (x1, y1)),
        "S": ((x1, y0), (x0, y0)),
    }[side]


NEIGHBOUR = {"W": (0, -1), "E": (0, 1), "N": (-1, 0), "S": (1, 0)}


def _parse(grid: str) -> list[str]:
    lines = grid.strip("\n").splitlines()
    width = max(len(line) for line in lines)
    return [line.ljust(width, "#") for line in lines]


def _kind(ch: str) -> str:
    if ch in SOLID:
        return "solid"
    if ch in DOOR_STYLE or ch == "G":
        return "door"
    if ch == "E":
        return "exit"
    if ch == "T":
        return "tele"
    if ch == "L":
        return "lift"
    return "room"


def _levels(cells: list[str]) -> list[list[int]]:
    """1 for cells on the high floor: "=" cells and anything standing in a high area (things, exit
    pads, teleporters), found by spreading from "=" through non-floor content; 0 elsewhere."""
    rows, cols = len(cells), len(cells[0])
    level = [[1 if cells[r][c] == "=" else 0 for c in range(cols)] for r in range(rows)]
    stack = [(r, c) for r in range(rows) for c in range(cols) if level[r][c]]
    while stack:
        y, x = stack.pop()
        for dy, dx in NEIGHBOUR.values():
            ny, nx = y + dy, x + dx
            if 0 <= ny < rows and 0 <= nx < cols and not level[ny][nx] and _kind(cells[ny][nx]) in ("room", "exit", "tele") and cells[ny][nx] != ".":
                level[ny][nx] = 1
                stack.append((ny, nx))
    return level


def _sectors(cells: list[str], level: list[list[int]] | None = None, region: list[list[int]] | None = None) -> tuple[list[list[int]], list[tuple[str, str]]]:
    rows, cols = len(cells), len(cells[0])
    region = region or [[0] * cols for _ in range(rows)]
    level = level or [[0] * cols for _ in range(rows)]
    owner = [[-1] * cols for _ in range(rows)]
    groups: list[tuple[str, str]] = []
    for r in range(rows):
        for c in range(cols):
            kind = _kind(cells[r][c])
            if kind == "solid" or owner[r][c] >= 0:
                continue
            sid = len(groups)
            groups.append((kind, cells[r][c]) if not level[r][c] else (kind, cells[r][c], 1))
            stack = [(r, c)]
            owner[r][c] = sid
            while stack:
                y, x = stack.pop()
                for dy, dx in NEIGHBOUR.values():
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < rows and 0 <= nx < cols) or owner[ny][nx] >= 0:
                        continue
                    nch = cells[ny][nx]
                    same = _kind(nch) == kind and (kind != "door" or nch == cells[r][c]) and level[ny][nx] == level[r][c] and region[ny][nx] == region[r][c]
                    if same:
                        owner[ny][nx] = sid
                        stack.append((ny, nx))
    return owner, groups


def _looks(owner: list[list[int]], groups: list, region: list[list[int]], seed: int) -> list[dict]:
    """Floor and ceiling height, light and textures of every sector: one draw per room (its exit pad shares the heights)
    and per corridor."""
    rng = random.Random(f"looks-{seed}")

    def draw(floors: tuple) -> dict:
        floor = rng.choice(floors)
        flat, wall = rng.choice(ROOM_STYLES)
        return {"floor": floor, "ceiling": floor + rng.choice(HEAD_ROOM), "light": rng.choice(LIGHTS), "flat": flat, "top": rng.choice(CEILINGS), "wall": wall}

    rooms = [draw(FLOOR_HEIGHTS) for _ in range(1 + max(map(max, region)))]
    pad_light = rng.choice((192, 224, 255))
    where = {sid: region[r][c] for r, row in enumerate(owner) for c, sid in enumerate(row) if sid >= 0}
    out = []
    for sid, (kind, _ch) in enumerate(groups):
        look = rooms[where[sid]] if where[sid] >= 0 else draw((0,))
        if kind == "door":
            look = dict(look, floor=0, ceiling=0, flat="FLAT5_4", wall="DOORTRAK")
        elif kind == "exit":
            look = dict(look, flat="GATE3", light=pad_light)
        out.append(look)
    return out


def _area_looks(owner: list[list[int]], groups: list, region: list[list[int]], looks: dict) -> list[dict]:
    """Like _looks for ladder levels: looks["areas"] says what each region is, {"kind": room, hall, sky, patch or pool, "of": the
    region a patch or pool lies in}. Sectors of one region share one look, whatever their heights."""
    rng = random.Random(f"areas-{looks['seed']}")
    theme = rng.sample(REAL_WALLS, 12 if len(looks["areas"]) < 60 else 30), rng.sample(REAL_FLATS, 24)  # a map keeps to part of the textures
    areas: list[dict] = []
    for area in looks["areas"]:
        if "of" in area:  # a patch of light or another floor in a room, or a pool
            look = dict(areas[area["of"]])
            look["light"] = rng.choice(REAL_LIGHTS) if area["kind"] == "patch" else max(look["light"], 160)
            if area["kind"] == "pool":
                look.update(flat=rng.choice(POOL_FLATS), special=DAMAGE_FLOOR)
            elif rng.random() < 0.6:
                look.update(flat=rng.choice(theme[1]), wall=rng.choice(theme[0]))
        else:
            sky = area["kind"] == "sky"
            look = {"floor": 0, "ceiling": rng.choice((192, 256, 320)) if sky else rng.choice(HEAD_ROOM), "light": rng.choice((192, 208, 224, 255)) if sky else rng.choice(REAL_LIGHTS),
                    "flat": rng.choice(theme[1]), "top": "F_SKY1" if sky else rng.choice(REAL_CEILINGS), "wall": rng.choice(theme[0])}
            if area["kind"] == "pool":
                look.update(flat=rng.choice(POOL_FLATS), special=DAMAGE_FLOOR)
        areas.append(look)
    where = {sid: region[r][c] for r, row in enumerate(owner) for c, sid in enumerate(row) if sid >= 0}
    out = []
    for sid, (kind, _ch) in enumerate(groups):
        look = dict(areas[where[sid]])
        if kind == "door":
            look = dict(look, flat="FLAT5_4", wall="DOORTRAK")
        elif kind == "exit":
            look = dict(look, flat="GATE3", light=255)
        out.append(look)
    return out


def _set_heights(look: list[dict], groups: list, owner: list[list[int]], heights: list[list[int]]) -> None:
    """Put every sector's floor at its cells' height, with head room above the highest floor beside it; tag lifts and gates."""
    rows, cols, top = len(owner), len(owner[0]), {}
    for r in range(rows):
        for c in range(cols):
            sid = owner[r][c]
            if sid < 0:
                continue
            look[sid]["base"] = heights[r][c]
            for dy, dx in ((0, 0), *NEIGHBOUR.values()):
                if owner[r + dy][c + dx] >= 0:
                    top[sid] = max(top.get(sid, -9999), heights[r + dy][c + dx])
    for sid, (kind, ch) in enumerate(groups):
        v = look[sid]
        room = max(96, v["ceiling"] - v["floor"])
        v["floor"] = v.pop("base")
        v["ceiling"] = v["floor"] if kind == "door" else top[sid] + room
        if kind == "lift":
            v.update(id=LIFT_TAG + 100 + sid, flat="STEP2", wall="PLAT1")
        elif ch == "G":
            v["id"] = GATE_TAG


def compile_grid(grid: str, style_seed: int | None = None, player_angle: int = 0, looks: dict | None = None) -> str:
    """Return the TEXTMAP text for an ASCII layout. looks (scattered-room levels, Level.looks) lists the rooms as
    (row, column, height, width) and gives each room and corridor its own sector, heights, light and textures.
    looks["heights"] (doomai.maps.terrain) sets the floor of every cell; a lift's is where it waits, raised.
    Ladder levels (doomai.maps.ladder) give, in place of the rooms, "region" (the area of every cell) and "areas" (see _area_looks),
    "wedges" (row, column, corner: that corner of the floor cell is cut off by a diagonal wall) and "decor" (row, column, thing type)."""
    cells = _parse(grid)
    unknown = {ch for line in cells for ch in line} - KNOWN
    if unknown:
        raise ValueError(f"unknown grid characters: {sorted(unknown)}")
    rows, cols = len(cells), len(cells[0])
    level = _levels(cells) if "=" in grid else None
    region = None
    heights = looks.get("heights") if looks else None
    if looks:
        if set(grid) & set("=Tt" if heights else "L=TtSG"):
            raise ValueError("looks cannot be combined with lifts, high floors, teleporters or gates")
        region = looks["region"] if "region" in looks else [[-1] * cols for _ in range(rows)]
        for k, (r0, c0, h, w) in enumerate(looks.get("rooms", ())):
            for r in range(r0, r0 + h):
                region[r][c0 : c0 + w] = [k] * w
    owner, groups = _sectors(cells, level, region if not heights else [list(zip(*row)) for row in zip(region, heights)])
    areas = bool(looks) and "areas" in looks
    look = _area_looks(owner, groups, region, looks) if areas else _looks(owner, groups, region, looks["seed"]) if looks else None
    wedges = {(r, c): corner for r, c, corner in looks.get("wedges", ())} if looks else {}
    if heights:
        look = [dict(v) for v in look]
        _set_heights(look, groups, owner, heights)
    styles = list(ROOM_STYLES)
    if style_seed is not None:
        random.Random(style_seed).shuffle(styles)

    b = _Builder(rows)
    def high(sid: int) -> bool:
        return len(groups[sid]) > 2 or groups[sid][0] == "lift"

    # Low areas beside a lift get a tall ceiling: stepping off a raised lift needs head room.
    tall = set()
    for r in range(rows):
        for c in range(cols):
            if owner[r][c] >= 0 and groups[owner[r][c]][0] == "lift":
                for dy, dx in NEIGHBOUR.values():
                    ny, nx = r + dy, c + dx
                    if 0 <= ny < rows and 0 <= nx < cols and owner[ny][nx] >= 0:
                        tall.add(owner[ny][nx])

    for sid, group in enumerate(groups):
        kind, ch = group[0], group[1]
        floor, wall = styles[sid % len(styles)]
        lo = HIGH if len(group) > 2 else 0
        if look:
            v = look[sid]
            tag = (f' id = {v["id"]};' if "id" in v else "") + (f' special = {v["special"]};' if "special" in v else "")
            b.sectors.append(
                f'sector {{ texturefloor = "{v["flat"]}"; textureceiling = "{v["top"]}"; heightfloor = {v["floor"]}; heightceiling = {v["ceiling"]}; lightlevel = {v["light"]};{tag} }}'
            )
        elif kind == "room":
            ceiling = HIGH + 128 if sid in tall else lo + 128
            b.sectors.append(
                f'sector {{ texturefloor = "{floor}"; textureceiling = "CEIL1_1"; heightfloor = {lo}; heightceiling = {ceiling}; lightlevel = 192; }}'
            )
        elif kind == "door" and ch == "G":
            b.sectors.append(
                f'sector {{ texturefloor = "FLAT5_4"; textureceiling = "CEIL1_1"; heightfloor = 0; heightceiling = 0; lightlevel = 192; id = {GATE_TAG}; }}'
            )
        elif kind == "door":
            b.sectors.append(
                'sector { texturefloor = "FLAT5_4"; textureceiling = "CEIL1_1"; heightfloor = 0; heightceiling = 0; lightlevel = 192; }'
            )
        elif kind == "tele":
            b.sectors.append(
                f'sector {{ texturefloor = "GATE1"; textureceiling = "CEIL1_1"; heightfloor = {lo}; heightceiling = {lo + 128}; lightlevel = 224; }}'
            )
        elif kind == "lift":
            b.sectors.append(
                f'sector {{ texturefloor = "STEP2"; textureceiling = "CEIL1_1"; heightfloor = {HIGH}; heightceiling = {HIGH + 128}; lightlevel = 192; id = {LIFT_TAG}; }}'
            )
        else:
            b.sectors.append(
                f'sector {{ texturefloor = "GATE3"; textureceiling = "CEIL1_1"; heightfloor = {lo}; heightceiling = {lo + 128}; lightlevel = 192; }}'
            )

    def wall_texture(sid: int) -> str:
        if look:
            return look[sid]["wall"]
        kind = groups[sid][0]
        if kind == "door":
            return "DOORTRAK"
        if kind == "lift":
            return "PLAT1"
        return styles[sid % len(styles)][1]

    runs: dict[tuple, list] = {}
    order: list[tuple] = []

    def add_run(key: tuple, start: tuple[int, int], end: tuple[int, int]) -> None:
        if key in runs:
            last_start, last_end = runs[key][-1]
            if last_end == start:
                runs[key][-1] = (last_start, end)
                return
            if end == last_start:
                runs[key][-1] = (start, last_end)
                return
        if key not in runs:
            runs[key] = []
            order.append(key)
        runs[key].append((start, end))

    for r in range(rows):
        for c in range(cols):
            sid = owner[r][c]
            if sid < 0:
                continue
            corner = wedges.get((r, c), "")
            if corner:  # one diagonal wall in place of the two sides that meet in this corner
                first, last = {"NE": "NE", "SE": "ES", "SW": "SW", "NW": "WN"}[corner]
                add_run(("wall", sid, corner, (r, c), False), _edge(r, c, first, rows)[0], _edge(r, c, last, rows)[1])
            for side, (dy, dx) in NEIGHBOUR.items():
                if side in corner:
                    continue
                ny, nx = r + dy, c + dx
                inside = 0 <= ny < rows and 0 <= nx < cols
                nsid = owner[ny][nx] if inside else -1
                start, end = _edge(r, c, side, rows)
                line_pos = start[0] if side in ("W", "E") else start[1]
                if nsid < 0:
                    switch = inside and cells[ny][nx] in SWITCH_TEXTURE and cells[ny][nx]
                    add_run(("wall", sid, side, line_pos, switch), start, end)
                    continue
                if nsid == sid:
                    continue
                kind, nkind = groups[sid][0], groups[nsid][0]
                front_is_me = (kind == "room" and not (nkind == "room" and sid > nsid)) or (kind == "door" and nkind in ("exit", "tele", "lift")) or (kind == "door" and nkind == "door" and sid < nsid) or (kind == "lift" and nkind in ("exit", "tele"))
                if not front_is_me:
                    continue
                add_run(("two", sid, nsid, side, line_pos), start, end)

    for key in order:
        for start, end in runs[key]:
            v1, v2 = b.vertex(*start), b.vertex(*end)
            if key[0] == "wall":
                _, sid, _, _, switch = key
                if switch == "S":
                    front = b.side(sid, middle=SWITCH_TEXTURE["S"])
                    b.linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; blocking = true; dontpegbottom = true; special = 11; arg0 = {GATE_TAG}; arg1 = 16; playeruse = true; }}"
                    )
                elif switch:
                    front = b.side(sid, middle="SW1EXIT")
                    b.linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; blocking = true; dontpegbottom = true; special = 243; playeruse = true; }}"
                    )
                else:
                    texture = wall_texture(sid)
                    if areas and groups[sid][0] == "room":
                        panel = random.Random(f"panel-{looks['seed']}-{start}-{end}")
                        texture = panel.choice(REAL_ACCENTS) if panel.random() < 0.2 else texture
                    front = b.side(sid, middle=texture)
                    b.linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; blocking = true; dontpegbottom = true; }}"
                    )
                continue
            _, sid, nsid, _, _ = key
            kind, nkind = groups[sid][0], groups[nsid][0]
            step = bool(look) or high(sid) != high(nsid) or "lift" in (kind, nkind)
            if step and nkind not in ("door",):
                # Floors or ceilings differ: both sides need upper and lower textures. A lift's faces
                # lower it when USEd (from below, or from the top to ride down).
                tex = wall_texture(nsid if nkind == "lift" else sid)
                front = b.side(sid, top=tex, bottom=tex)
                back = b.side(nsid, top=tex, bottom=tex)
                extra = ""
                if nkind == "lift" or kind == "lift":
                    lift = look[nsid if nkind == "lift" else sid]["id"] if look else LIFT_TAG
                    extra = f" special = 62; arg0 = {lift}; arg1 = 32; arg2 = 105; playeruse = true; repeatspecial = true;"
                if nkind == "tele":
                    extra = f" special = 70; arg0 = {TELEPORT_TID}; playercross = true; repeatspecial = true;"
                elif nkind == "exit":
                    extra = " special = 243; playercross = true;"
                b.linedefs.append(f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true;{extra} }}")
            elif nkind == "door" and kind != "door" and groups[nsid][1] == "G":
                front = b.side(sid, top="BIGDOOR6", bottom=wall_texture(sid)) if heights else b.side(sid, top="BIGDOOR6")
                back = b.side(nsid, bottom=wall_texture(sid)) if heights else b.side(nsid)
                b.linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; }}"
                )
            elif nkind == "tele":
                front = b.side(sid)
                back = b.side(nsid)
                b.linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; special = 70; arg0 = {TELEPORT_TID}; playercross = true; repeatspecial = true; }}"
                )
            elif nkind == "door" and kind != "door":
                tex, lock = DOOR_STYLE[groups[nsid][1]]
                front = b.side(sid, top=tex, bottom=wall_texture(sid)) if heights else b.side(sid, top=tex)
                back = b.side(nsid, bottom=wall_texture(sid)) if look else b.side(nsid)  # the room may lie a step higher
                if lock:
                    b.linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; special = 13; arg0 = 0; arg1 = 16; arg2 = 0; arg3 = {lock}; playeruse = true; monsteruse = false; repeatspecial = true; }}"
                    )
                else:
                    b.linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; special = 12; arg0 = 0; arg1 = 16; arg2 = 150; playeruse = true; monsteruse = true; repeatspecial = true; }}"
                    )
            elif nkind == "exit":
                front = b.side(sid)
                back = b.side(nsid)
                b.linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; special = 243; playercross = true; }}"
                )
            else:
                front = b.side(sid)
                back = b.side(nsid)
                b.linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {front}; sideback = {back}; twosided = true; }}"
                )

    things = []
    for r in range(rows):
        for c in range(cols):
            ch = cells[r][c]
            if ch not in THINGS:
                continue
            x = c * CELL + CELL // 2
            y = (rows - 1 - r) * CELL + CELL // 2
            angle = player_angle if ch == "P" else 180
            tid = f"id = {TELEPORT_TID}; " if ch == "t" else ""
            things.append(
                f"thing {{ {tid}x = {x:.1f}; y = {y:.1f}; angle = {angle}; type = {THINGS[ch]}; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
            )

    for r, c, kind in looks.get("decor", ()) if looks else ():
        things.append(
            f"thing {{ x = {c * CELL + CELL / 2:.1f}; y = {(rows - 1 - r) * CELL + CELL / 2:.1f}; angle = 0; type = {kind}; skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
        )

    verts = sorted(b.vertices.items(), key=lambda kv: kv[1])
    out = ['namespace = "zdoom";']
    out += [f"vertex {{ x = {x:.1f}; y = {y:.1f}; }}" for (x, y), _ in verts]
    out += b.sectors + b.sidedefs + b.linedefs + things
    return "\n".join(out) + "\n"


def write_grid_wad(grid: str, path: str | Path, map_name: str = "MAP01", **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = compile_grid(grid, **kwargs)
    write_wad(path, [Lump(map_name, b""), Lump("TEXTMAP", text.encode()), Lump("ENDMAP", b"")])
    return path
