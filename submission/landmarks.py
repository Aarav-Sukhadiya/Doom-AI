"""Landmark memory inputs: dead-reckoned pose plus typed slots of where important things were seen.

The game never tells the agent its position, so Odometry rebuilds it from the agent's own turn presses
(Doom's exact turn rule) and the observed player-frame velocity. LandmarkTracker then writes a slot
whenever the observation shows a key, a locked door, a door or a pickup, storing the sighting in the
start frame. Each decision it reports every slot relative to where the agent is now, so the network
can learn to head back to a locked door once it holds the key. With true_pose (config key) the game's real
position, obs["pose"], replaces the estimate in the same start frame. Writes are rule-triggered
preprocessing of observation fields; how the slots are used is learned (attention in DoomNet).
"""

from __future__ import annotations

import math

import numpy as np

TURN_LEFT, TURN_RIGHT = 4, 5
VEL_FWD, VEL_RIGHT = 14, 15
SLOW_TURN_TICS = 6
SLOW_DEG = 320 / 65536 * 360
FAST_DEG = 640 / 65536 * 360
FIRST_TURN_TIC = 8
BLEND = (1.6020745162454768, 2.821983769288885)

RAY_RANGE = 1024.0
NUM_RAYS = 64
RAY_DOOR, RAY_LOCKED = 2, 3
ENT_HEALTH, ENT_ARMOR, ENT_AMMO, ENT_WEAPON, ENT_KEY = 5, 6, 7, 8, 9

SLOT_TYPES = ("start", "key", "locked_door", "door", "health", "ammo", "weapon", "armor")
NUM_SLOTS = len(SLOT_TYPES)
SLOT_FEATURES = 7
_ENTITY_SLOT = {ENT_KEY: 1, ENT_HEALTH: 4, ENT_AMMO: 5, ENT_WEAPON: 6, ENT_ARMOR: 7}

CRUMB_CELL = 128.0
CRUMB_DIRECTIONS = 8
CRUMB_RADII = (1, 2, 4)
CRUMB_FEATURES = 2 + CRUMB_DIRECTIONS * len(CRUMB_RADII)

MAP_CELL = 64.0
MAP_WORLD = 1024
MAP_VIEW = 32
MAP_CHANNELS = 4  # open floor seen, wall, door (128) or locked door (255), walked on
RAY_WALL, RAY_HIT_DOOR, RAY_HIT_LOCKED = 1, 2, 3
COARSE = 4  # coarse map cell = 4 x 4 fine cells (256 units)
COARSE_CELL = MAP_CELL * COARSE
COARSE_WORLD = MAP_WORLD // COARSE
COARSE_VIEW = 32  # 32 x 256 = 8192 units across: most of a large real map
COARSE_CHANNELS = 4  # share of floor seen, wall seen, walked on, frontier (seen floor next to unseen ground)

MEMO_KINDS = ("key", "locked_door", "door")
MEMO_SIZES = (3, 3, 4)
MEMO_KIND = np.repeat(np.arange(len(MEMO_KINDS)), MEMO_SIZES)
NUM_MEMO = len(MEMO_KIND)
MEMO_MERGE = 160.0  # a sighting this close to a remembered one of the same kind is the same thing
MEMO_PICKUP = 256.0  # a key remembered this close when the key count rises was the one picked up
MEMO_CHECK = 512.0  # a remembered door this close is re-checked against the rays
KEY_VITALS = slice(8, 14)

CLOCK_FEATURES = 2
CLOCK_SCALE = 1050.0  # decisions in the longest official map (4200 ticks)
CLOCK_MAX = 5.0  # the longest practice cap on real maps, 21000 ticks (5250 decisions), so the input never stops changing

TELEPORT_FROM_SPEED = 2.5  # units per tic before the stop
TELEPORT_TO_SPEED = 0.3  # units per tic after it: a dead stop
TELEPORT_CLEAR = 64.0  # open space the rays showed in the direction of motion (a collision shows under 50)
TELEPORT_SPREAD = 1  # rays either side of the direction of motion (about 6 degrees)
TELEPORT_RAY_CHANGE = 64.0  # a ray "changed" when its distance moved by more than this
TELEPORT_CHANGED = 0.3  # share of changed rays that marks a new place
_STEPS = np.arange(16.0, RAY_RANGE, 32.0)
_RAY_COS = np.cos(np.arange(NUM_RAYS) * 2.0 * np.pi / NUM_RAYS)
_RAY_SIN = np.sin(np.arange(NUM_RAYS) * 2.0 * np.pi / NUM_RAYS)
_view = (np.arange(MAP_VIEW) - MAP_VIEW / 2 + 0.5) * MAP_CELL
_VIEW_FWD = np.repeat(_view[::-1], MAP_VIEW).reshape(MAP_VIEW, MAP_VIEW)
_VIEW_LEFT = np.tile(_view[::-1], MAP_VIEW).reshape(MAP_VIEW, MAP_VIEW)
_cview = (np.arange(COARSE_VIEW) - COARSE_VIEW / 2 + 0.5) * COARSE_CELL
_COARSE_FWD = np.repeat(_cview[::-1], COARSE_VIEW).reshape(COARSE_VIEW, COARSE_VIEW)
_COARSE_LEFT = np.tile(_cview[::-1], COARSE_VIEW).reshape(COARSE_VIEW, COARSE_VIEW)


class LevelMap:
    """A map of the level built as the agent goes, from its own rays and dead-reckoned position.

    Every decision each of the 64 rays marks the cells it passed through as open floor and the cell
    it stopped at as wall, door or locked door; the cell under the agent is marked as walked on. A
    door that later opens is cleared because rays now pass through it. view() returns a 32x32 crop
    (64 units per cell, about 1000 units each way) centred on the agent and turned to its heading,
    forward up, so the network can see which way is unexplored. Pure preprocessing of observation
    fields; what to do with it is learned."""

    def __init__(self, coarse: bool = False):
        self.grid = np.zeros((MAP_CHANNELS, MAP_WORLD, MAP_WORLD), np.uint8)
        # Coarse copy (256 units per cell) kept up to date for the cells each update touches.
        self.coarse = np.zeros((3, COARSE_WORLD, COARSE_WORLD), np.uint8) if coarse else None

    def reset(self) -> None:
        self.grid[:] = 0
        if self.coarse is not None:
            self.coarse[:] = 0

    def _refresh_coarse(self, i: np.ndarray, j: np.ndarray) -> None:
        """Recount the coarse cells holding fine cells (i, j): floor share, any wall, any walked."""
        if self.coarse is None or not len(i):
            return
        cells = np.unique((i // COARSE) * COARSE_WORLD + j // COARSE)
        ci, cj = cells // COARSE_WORLD, cells % COARSE_WORLD
        for ch, src in ((0, 0), (1, 1), (2, 3)):
            block = self.grid[src].reshape(COARSE_WORLD, COARSE, COARSE_WORLD, COARSE)[ci, :, cj, :] > 0
            if ch == 0:
                self.coarse[0, ci, cj] = np.minimum(255, block.sum((1, 2)) * 16).astype(np.uint8)
            else:
                self.coarse[ch, ci, cj] = np.where(block.any((1, 2)), 255, 0).astype(np.uint8)

    @staticmethod
    def _index(x, y):
        i = np.floor(np.asarray(x) / MAP_CELL).astype(np.int64) + MAP_WORLD // 2
        j = np.floor(np.asarray(y) / MAP_CELL).astype(np.int64) + MAP_WORLD // 2
        return np.clip(i, 0, MAP_WORLD - 1), np.clip(j, 0, MAP_WORLD - 1)

    def update(self, x: float, y: float, heading_deg: float, dist: np.ndarray, hit: np.ndarray) -> None:
        ang = math.radians(heading_deg) + np.arange(NUM_RAYS) * 2.0 * math.pi / NUM_RAYS
        c, s = np.cos(ang), np.sin(ang)
        d = np.clip(dist, 0.0, 1.0) * RAY_RANGE
        reach = _STEPS[None, :] < (d[:, None] - 24.0)
        px = x + c[:, None] * _STEPS[None, :]
        py = y + s[:, None] * _STEPS[None, :]
        fi, fj = self._index(px[reach], py[reach])
        self.grid[0, fi, fj] = 255
        self.grid[1, fi, fj] = 0
        self.grid[2, fi, fj] = 0
        solid = (hit >= RAY_WALL) & (hit <= RAY_HIT_LOCKED) & (dist < 0.999)
        if solid.any():
            hx, hy = x + c[solid] * (d[solid] + 8.0), y + s[solid] * (d[solid] + 8.0)
            wi, wj = self._index(hx, hy)
            kind = hit[solid]
            self.grid[1, wi[kind == RAY_WALL], wj[kind == RAY_WALL]] = 255
            self.grid[2, wi[kind == RAY_HIT_DOOR], wj[kind == RAY_HIT_DOOR]] = 128
            self.grid[2, wi[kind == RAY_HIT_LOCKED], wj[kind == RAY_HIT_LOCKED]] = 255
        ai, aj = self._index(x, y)
        self.grid[3, ai, aj] = 255
        if self.coarse is not None:
            ti = [fi, np.atleast_1d(ai)]
            tj = [fj, np.atleast_1d(aj)]
            if solid.any():
                ti.append(wi)
                tj.append(wj)
            self._refresh_coarse(np.concatenate(ti), np.concatenate(tj))

    def view(self, x: float, y: float, heading_deg: float) -> np.ndarray:
        h = math.radians(heading_deg)
        ch, sh = math.cos(h), math.sin(h)
        wx = x + _VIEW_FWD * ch - _VIEW_LEFT * sh
        wy = y + _VIEW_FWD * sh + _VIEW_LEFT * ch
        i, j = self._index(wx, wy)
        return self.grid[:, i, j]

    def coarse_view(self, x: float, y: float, heading_deg: float) -> np.ndarray:
        """(4, 32, 32) uint8 ego-centric crop of the coarse map (256 units per cell, about 4000 units
        each way), forward up: floor share, wall, walked on, and frontier, i.e. cells with seen floor
        beside a cell where nothing has been seen yet: the edge of the explored part of the level."""
        h = math.radians(heading_deg)
        ch, sh = math.cos(h), math.sin(h)
        wx = x + _COARSE_FWD * ch - _COARSE_LEFT * sh
        wy = y + _COARSE_FWD * sh + _COARSE_LEFT * ch
        i = np.clip(np.floor(wx / COARSE_CELL).astype(np.int64) + COARSE_WORLD // 2, 0, COARSE_WORLD - 1)
        j = np.clip(np.floor(wy / COARSE_CELL).astype(np.int64) + COARSE_WORLD // 2, 0, COARSE_WORLD - 1)
        out = np.zeros((COARSE_CHANNELS, COARSE_VIEW, COARSE_VIEW), np.uint8)
        out[:3] = self.coarse[:, i, j]
        seen = (self.coarse[0] > 0) | (self.coarse[1] > 0)
        unseen_next = np.zeros(i.shape, bool)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            unseen_next |= ~seen[np.clip(i + di, 0, COARSE_WORLD - 1), np.clip(j + dj, 0, COARSE_WORLD - 1)]
        out[3] = np.where((out[0] > 0) & unseen_next, 255, 0)
        return out


def ego_to_world(fwd: float, right: float, heading_deg: float) -> tuple[float, float]:
    h = math.radians(heading_deg)
    return fwd * math.cos(h) + right * math.sin(h), fwd * math.sin(h) - right * math.cos(h)


class Odometry:
    def __init__(self, blend: tuple[float, float] = BLEND):
        self.blend = blend
        self.reset()

    def reset(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.turnheld = 0
        self.tic = 0
        self.prev_vel = None
        self.origin = None  # true pose at the first observation, when set_pose is used

    def set_pose(self, pose) -> None:
        """Take the game's true (x, y, angle in degrees) instead of the estimate, turned into the start frame."""
        px, py, angle = (float(v) for v in pose)
        if self.origin is None:
            self.origin = (px, py, angle)
        ox, oy, start = self.origin
        a = math.radians(start)
        c, s = math.cos(a), math.sin(a)
        dx, dy = px - ox, py - oy
        self.x, self.y = dx * c + dy * s, dy * c - dx * s
        self.heading = (angle - start) % 360.0

    def turn(self, action) -> float:
        """Doom counts held turn tics from the first tic, but the player only rotates from tic 8 after reset."""
        direction = int(action[TURN_LEFT]) - int(action[TURN_RIGHT])
        delta = 0.0
        for _ in range(4):
            self.tic += 1
            if action[TURN_LEFT] or action[TURN_RIGHT]:
                self.turnheld += 1
                if self.tic >= FIRST_TURN_TIC:
                    delta += direction * (SLOW_DEG if self.turnheld < SLOW_TURN_TICS else FAST_DEG)
            else:
                self.turnheld = 0
        return delta

    def update(self, action, vitals) -> None:
        h0 = self.heading
        self.heading = (self.heading + self.turn(action)) % 360.0
        vel = (float(vitals[VEL_FWD]), float(vitals[VEL_RIGHT]))
        if self.prev_vel is not None:
            dx0, dy0 = ego_to_world(*self.prev_vel, h0)
            dx1, dy1 = ego_to_world(*vel, self.heading)
            a, b = self.blend
            self.x += a * dx0 + b * dx1
            self.y += a * dy0 + b * dy1
        self.prev_vel = vel


def finite(a: np.ndarray, nan: float = 0.0, posinf: float | None = 0.0, neginf: float | None = 0.0) -> np.ndarray:
    """np.nan_to_num, but a plain copy in the usual case that everything is finite already (several times faster)."""
    return a.copy() if np.isfinite(a).all() else np.nan_to_num(a, nan=nan, posinf=posinf, neginf=neginf)


class LandmarkTracker:
    """Call observe(obs, None) after reset and observe(obs, action) after every step."""

    def __init__(self, entity_range: float = 1.0, mapping: bool = False, coarse: bool = False, memo: bool = False,
                 clock: bool = False, ent_vel: bool = False, teleport: bool = False, true_pose: bool = False,
                 enemy_kind: bool = False, switches: bool = False):
        """entity_range caps entity distances (in RAY_RANGE units); the entity list reaches 4 (4096 units).
        mapping=True also builds a LevelMap (map_view()); coarse=True adds its 256-unit view (coarse_view()).
        memo keeps several keys, locked doors and doors (memo()); clock counts decisions (clock());
        ent_vel asks observe() for unclipped entity velocities; teleport starts a fresh memory when the
        rays show the player was moved (teleporter), since the dead-reckoned position is then wrong.
        true_pose uses obs["pose"] (ShapedDoomEnv adds it) instead of dead reckoning; nothing is cleared at a
        teleport then, because the position stays right. Observations without a pose fall back to dead reckoning.
        enemy_kind asks observe() for the exact kind of each visible enemy (ShapedDoomEnv adds the names);
        switches asks it for the switches in line of sight (ShapedDoomEnv adds them)."""
        self.entity_range = float(entity_range)
        self.mapping = bool(mapping or coarse)
        self.level_map = LevelMap(coarse=coarse) if self.mapping else None
        self.use_coarse, self.use_memo, self.use_clock = bool(coarse), bool(memo), bool(clock)
        self.ent_vel, self.teleport = bool(ent_vel), bool(teleport)
        self.true_pose = bool(true_pose)
        self.enemy_kind = bool(enemy_kind)
        self.switches = bool(switches)
        self.odo = Odometry()
        self.reset()

    @classmethod
    def from_config(cls, config: dict) -> "LandmarkTracker":
        """The tracker submission/weights/config.json (or a run's config.json) asks for."""
        return cls(float(config.get("entity_range", 1.0)), mapping=bool(config.get("map", False)),
                   coarse=bool(config.get("coarse_map", False)), memo=bool(config.get("memo", False)),
                   clock=bool(config.get("clock", False)), ent_vel=bool(config.get("ent_vel", False)),
                   teleport=bool(config.get("teleport", False)), true_pose=bool(config.get("true_pose", False)),
                   enemy_kind=bool(config.get("enemy_kind", False)), switches=bool(config.get("switches", False)))

    def reset(self) -> None:
        self.odo.reset()
        self.steps = 0
        self.teleports = 0
        self.prev_rays = None
        self.prev_speed = None
        self.keys_held = 0.0
        self._forget_places()
        self.valid[0] = True

    def _forget_places(self) -> None:
        """Clear everything stored by position (slots, memo, breadcrumbs, level map)."""
        self.pos = np.zeros((NUM_SLOTS, 2), np.float64)
        self.valid = np.zeros(NUM_SLOTS, bool)
        self.age = np.zeros(NUM_SLOTS, np.float64)
        self.seen_now = np.zeros(NUM_SLOTS, bool)
        self.memo_pos = np.zeros((NUM_MEMO, 2), np.float64)
        self.memo_valid = np.zeros(NUM_MEMO, bool)
        self.memo_age = np.zeros(NUM_MEMO, np.float64)
        # Not keys_held: a teleport keeps the keys, and zeroing the count would make the next memo update take
        # the keys still held for a pickup and forget the key just seen.
        self.visits: dict[tuple[int, int], int] = {}
        if getattr(self, "level_map", None) is not None:
            self.level_map.reset()

    def _teleported(self, dist: np.ndarray, vitals: np.ndarray, action, turned_deg: float) -> bool:
        """Was the player just teleported? Three things together:
        - a dead stop: friction keeps about two thirds of the speed over a decision, so stopping takes a
          collision, pushing the other way, or a teleporter;
        - the action did not push against the old motion, and the rays had shown open space in the
          direction of motion (so it was not pushing back or running into something);
        - the rays changed a lot: a teleport puts the player somewhere else facing another way, while a
          collision leaves the surroundings almost as they were."""
        prev = self.prev_rays
        if prev is None or self.prev_speed is None:
            return False
        fwd0, right0 = self.prev_speed
        speed0 = math.hypot(fwd0, right0)
        speed = math.hypot(float(vitals[VEL_FWD]), float(vitals[VEL_RIGHT]))
        if speed0 < TELEPORT_FROM_SPEED or speed > TELEPORT_TO_SPEED:
            return False
        a = np.asarray(action)
        push_fwd, push_right = float(a[0]) - float(a[1]), float(a[3]) - float(a[2])
        if push_fwd * fwd0 + push_right * right0 < 0:
            return False
        k = int(np.argmax((fwd0 * _RAY_COS - right0 * _RAY_SIN) / speed0))  # ray along the old motion
        near = np.take(prev[0], np.arange(k - TELEPORT_SPREAD, k + TELEPORT_SPREAD + 1), mode="wrap")
        if float(near.min()) * RAY_RANGE <= TELEPORT_CLEAR:
            return False
        shift = int(round(turned_deg / (360.0 / NUM_RAYS)))
        was = np.roll(prev[0], -shift)  # turning left by `shift` rays moves what ray k+shift saw onto ray k
        return float(np.mean(np.abs(dist - was) * RAY_RANGE > TELEPORT_RAY_CHANGE)) >= TELEPORT_CHANGED

    def _remember(self, kind: int, x: float, y: float) -> None:
        idx = np.flatnonzero(MEMO_KIND == kind)
        live = idx[self.memo_valid[idx]]
        if len(live):
            near = np.hypot(self.memo_pos[live, 0] - x, self.memo_pos[live, 1] - y)
            k = int(np.argmin(near))
            if near[k] < MEMO_MERGE:
                self.memo_pos[live[k]] = (x, y)
                self.memo_age[live[k]] = 0.0
                return
        free = idx[~self.memo_valid[idx]]
        slot = int(free[0]) if len(free) else int(idx[np.argmax(self.memo_age[idx])])
        self.memo_pos[slot] = (x, y)
        self.memo_valid[slot] = True
        self.memo_age[slot] = 0.0

    def _world(self, dist_norm: float, rel_sin: float, rel_cos: float) -> tuple[float, float]:
        """Start-frame point at distance dist_norm and ego direction (sin, cos): a rotation by the heading."""
        d = float(dist_norm) * RAY_RANGE
        norm = math.hypot(rel_sin, rel_cos) or 1.0
        rs, rc = rel_sin / norm, rel_cos / norm
        h = math.radians(self.odo.heading)
        hs, hc = math.sin(h), math.cos(h)
        return self.odo.x + d * (hc * rc - hs * rs), self.odo.y + d * (hs * rc + hc * rs)

    def _update_memo(self, dist: np.ndarray, hit: np.ndarray, vitals: np.ndarray, keys: list) -> None:
        self.memo_age += 1.0
        for kind, ray_kind in ((1, RAY_LOCKED), (2, RAY_DOOR)):
            for k in np.flatnonzero((hit == ray_kind) & (dist < 0.999)):
                ray = k * 2.0 * math.pi / NUM_RAYS
                self._remember(kind, *self._world(dist[k] + 8.0 / RAY_RANGE, math.sin(ray), math.cos(ray)))
        for d, rel_sin, rel_cos in keys:
            self._remember(0, *self._world(d, rel_sin, rel_cos))
        held = float(np.sum(vitals[KEY_VITALS] > 0.5))
        if held > self.keys_held:  # a key was picked up: forget the remembered key it was
            key = np.flatnonzero((MEMO_KIND == 0) & self.memo_valid)
            if len(key):
                near = np.hypot(self.memo_pos[key, 0] - self.odo.x, self.memo_pos[key, 1] - self.odo.y)
                if near.min() < MEMO_PICKUP:
                    self.memo_valid[key[int(np.argmin(near))]] = False
        self.keys_held = held
        # A remembered door the rays now pass straight through has opened: forget it.
        doors = np.flatnonzero((MEMO_KIND > 0) & self.memo_valid)
        h = math.radians(self.odo.heading)
        hc, hs = math.cos(h), math.sin(h)
        for m in doors:
            dx, dy = self.memo_pos[m, 0] - self.odo.x, self.memo_pos[m, 1] - self.odo.y
            d = math.hypot(dx, dy)
            if d > MEMO_CHECK or d < 1e-6:
                continue
            fwd, left = (dx * hc + dy * hs) / d, (-dx * hs + dy * hc) / d
            k = int(np.argmax(fwd * _RAY_COS + left * _RAY_SIN))  # the ray pointing at it
            if dist[k] * RAY_RANGE > d + 64.0 and hit[k] not in (RAY_DOOR, RAY_LOCKED):
                self.memo_valid[m] = False

    def _write(self, slot: int, dist_norm: float, rel_sin: float, rel_cos: float, cap: float = 1.0) -> None:
        """Store a sighting at distance dist_norm and relative direction (sin, cos) in the start frame."""
        d = float(np.clip(dist_norm, 0.0, cap)) * RAY_RANGE
        norm = math.hypot(rel_sin, rel_cos) or 1.0
        rs, rc = rel_sin / norm, rel_cos / norm
        h = math.radians(self.odo.heading)
        hs, hc = math.sin(h), math.cos(h)
        dir_cos, dir_sin = hc * rc - hs * rs, hs * rc + hc * rs
        self.pos[slot] = (self.odo.x + d * dir_cos, self.odo.y + d * dir_sin)
        self.valid[slot] = True
        self.age[slot] = 0.0
        self.seen_now[slot] = True

    def observe(self, obs: dict, action) -> np.ndarray:
        vitals = finite(np.asarray(obs["vitals"], np.float64))
        rays = obs["rays"]
        dist = finite(np.asarray(rays["distance"], np.float64), nan=1.0, posinf=1.0, neginf=1.0)
        hit = np.asarray(rays["hit_type"], np.int64)
        h0 = self.odo.heading
        if action is None:
            self.odo.prev_vel = (float(vitals[VEL_FWD]), float(vitals[VEL_RIGHT]))
        else:
            self.odo.update(np.asarray(action), vitals)
            self.steps += 1
        pose = obs.get("pose") if self.true_pose else None
        if pose is not None:
            self.odo.set_pose(pose)
        turned = (self.odo.heading - h0 + 180.0) % 360.0 - 180.0
        if self.teleport and pose is None and action is not None and self._teleported(dist, vitals, action, turned):
            self.teleports += 1
            self._forget_places()
        self.prev_rays = (dist.copy(), hit.copy())
        self.prev_speed = (float(vitals[VEL_FWD]), float(vitals[VEL_RIGHT]))
        self.age += 1.0
        self.seen_now[:] = False
        here = self._cell(self.odo.x, self.odo.y)
        self.visits[here] = self.visits.get(here, 0) + 1
        if self.level_map is not None:
            self.level_map.update(self.odo.x, self.odo.y, self.odo.heading, dist, hit)
        for slot, kind in ((2, RAY_LOCKED), (3, RAY_DOOR)):
            idx = np.flatnonzero(hit == kind)
            if len(idx):
                k = int(idx[np.argmin(dist[idx])])
                ray = k * 2.0 * math.pi / NUM_RAYS
                self._write(slot, dist[k], math.sin(ray), math.cos(ray))

        ents = obs["visible_entities"]
        mask = np.asarray(ents["mask"]) > 0
        etype = np.asarray(ents["entity_type"], np.int64)
        feats = finite(np.asarray(ents["features"], np.float64))
        best: dict[int, tuple[float, float]] = {}
        for i in np.flatnonzero(mask):
            slot = _ENTITY_SLOT.get(int(etype[i]))
            if slot is None:
                continue
            d = feats[i, 0]
            if slot not in best or d < best[slot][0]:
                best[slot] = (d, feats[i, 1], feats[i, 2])
        for slot, (d, rel_sin, rel_cos) in best.items():
            self._write(slot, d, rel_sin, rel_cos, self.entity_range)
        if self.use_memo:
            keys = [(feats[i, 0], feats[i, 1], feats[i, 2]) for i in np.flatnonzero(mask) if int(etype[i]) == ENT_KEY]
            self._update_memo(dist, hit, vitals, keys)
        return self.features()

    def memo(self) -> np.ndarray:
        """(NUM_MEMO, 7) like features(): up to 3 keys, 3 locked doors and 4 doors (kind is MEMO_KIND).
        A key is forgotten when one is picked up next to it, a door when the rays pass through it."""
        return self._relative(self.memo_pos, self.memo_valid, self.memo_age)

    def clock(self) -> np.ndarray:
        """Decisions since the map started, as a share of the longest official map and on a log scale."""
        return np.array([min(CLOCK_MAX, self.steps / CLOCK_SCALE), math.log1p(self.steps) / 7.0], np.float32)

    def coarse_view(self) -> np.ndarray:
        if self.level_map is None or self.level_map.coarse is None:
            return np.zeros((COARSE_CHANNELS, COARSE_VIEW, COARSE_VIEW), np.uint8)
        return self.level_map.coarse_view(self.odo.x, self.odo.y, self.odo.heading)

    @staticmethod
    def _cell(x: float, y: float) -> tuple[int, int]:
        return int(math.floor(x / CRUMB_CELL)), int(math.floor(y / CRUMB_CELL))

    def map_view(self) -> np.ndarray:
        """(4, 32, 32) uint8 ego-centric level map; zeros when mapping is off."""
        if self.level_map is None:
            return np.zeros((MAP_CHANNELS, MAP_VIEW, MAP_VIEW), np.uint8)
        return self.level_map.view(self.odo.x, self.odo.y, self.odo.heading)

    def crumbs(self) -> np.ndarray:
        """Breadcrumbs: how often the agent has already been here and at 1, 2 and 4 cells (128 units each)
        in 8 directions around its current heading, from its own dead-reckoned path. Lets the network
        tell ground it has covered from new ground on large maps."""
        out = np.zeros(CRUMB_FEATURES, np.float32)
        x, y = self.odo.x, self.odo.y
        out[0] = min(1.0, math.log1p(self.visits.get(self._cell(x, y), 0)) / 4.0)
        out[1] = min(4.0, len(self.visits) / 100.0)
        h = math.radians(self.odo.heading)
        k = 2
        for d in range(CRUMB_DIRECTIONS):
            a = h + d * 2.0 * math.pi / CRUMB_DIRECTIONS
            ca, sa = math.cos(a), math.sin(a)
            for r in CRUMB_RADII:
                n = self.visits.get(self._cell(x + r * CRUMB_CELL * ca, y + r * CRUMB_CELL * sa), 0)
                out[k] = min(1.0, math.log1p(n) / 4.0)
                k += 1
        return out

    def features(self) -> np.ndarray:
        """(NUM_SLOTS, 7): valid, forward and left offset, distance, sin and cos of bearing (ego), age."""
        return self._relative(self.pos, self.valid, self.age)

    def _relative(self, pos: np.ndarray, valid: np.ndarray, age: np.ndarray) -> np.ndarray:
        out = np.zeros((len(pos), SLOT_FEATURES), np.float32)
        h = math.radians(self.odo.heading)
        c, s = math.cos(h), math.sin(h)
        dx = pos[:, 0] - self.odo.x
        dy = pos[:, 1] - self.odo.y
        fwd = dx * c + dy * s
        left = -dx * s + dy * c
        dist = np.hypot(fwd, left)
        safe = np.where(dist > 1e-6, dist, 1.0)
        out[:, 0] = valid
        out[:, 1] = np.clip(fwd / RAY_RANGE, -4, 4)
        out[:, 2] = np.clip(left / RAY_RANGE, -4, 4)
        out[:, 3] = np.clip(dist / RAY_RANGE, 0, 4)
        out[:, 4] = np.where(dist > 1e-6, left / safe, 0.0)
        out[:, 5] = np.where(dist > 1e-6, fwd / safe, 1.0)
        out[:, 6] = np.clip(age / 256.0, 0, 4)
        out[~valid] = 0.0
        return out
