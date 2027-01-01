"""Training environment: the official DoomEnv plus our shaped reward (PRD section C5).

Observations are the official ones plus "pose", the player's true position, and "enemy_name", the names of the
visible enemies, and "switches", the switches in line of sight, which only trackers with true_pose, enemy_kind and switches read. Every reward term is computed from privileged_state(), sector_polygons() and engine game
variables. Per-term rewards are returned in info["reward_terms"] for logging.
"""

from __future__ import annotations


import struct

import numpy as np
import vizdoom as vd

from doom_env import spaces as S
from doom_env.wrapper import GAME_VARIABLES, DoomEnv

from doomai.envs.exithint import held_colours
from doomai.envs.switches import Switches, facing
from doomai.envs.thin import game_args

REWARD = {
    "exit": 25.0,
    "exit_health_bonus": 2.0,
    "exit_time_bonus": 5.0,
    "key": 3.0,
    "door": 1.0,
    "locked_door": 3.0,
    "new_sector": 0.2,
    "new_cell": 0.02,
    "new_cell_decay": 0.998,
    "new_seen": 0.0,  # --map-reward: each 64-unit square of floor seen for the first time, so a big room pays more than a small one
    "new_seen_decay": 0.999,  # bounds it: mapping a level of any size pays less than new_seen / (1 - this), 20 at 0.02, under the exit's 25
    "kill": 1.0,
    "damage_dealt": 0.005,
    "damage_taken": -0.03,  # was -0.01: losing all 100 health cost less than one kill paid
    # Flat: a penalty that shrank with the time left paid about +0.002 per decision for putting death off,
    # so on real maps the policy learned to hesitate (forward moves 76% -> 40%) and died just as often.
    "death": -12.0,
    "death_early": 0.0,  # extra penalty scaled by the share of time left; keep 0 so delay earns nothing
    "ammo_used": -0.02,
    # At most 0.009 per HP even at zero health (x3 need boost), below the 0.01 per HP that damage costs,
    # so taking damage and then healing never pays.
    "pickup_health": 0.003,
    "pickup_armor": 0.005,
    "pickup_ammo": 0.01,
    "pickup_weapon": 1.5,
    "need_boost": 4.0,  # ammo and health pickups are worth up to (1 + this) times more when running low
    "futile_use": -0.1,
    "dodge": 0.02,
    "cornered": -0.003,
    "idle_fire": -0.02,
    # Off unless asked for (--shot-hit, --shot-miss, --turn-flip). damage_dealt already pays about 0.05 for a bullet
    # that lands and ammo_used charges 0.02 for every one, so shot_miss and turn_flip are what these add.
    "shot_hit": 0.0,  # a decision whose shots hurt something
    "shot_miss": 0.0,  # a decision whose shots hurt nothing (guns that hit at once: not rockets or plasma)
    "turn_flip": 0.0,  # turning one way right after turning the other way
    "switch_face": 0.0,  # --switch-reward: standing at the exit switch and facing it (doomai.envs.switches.facing); only its change pays
    "switch_press": 0.0,  # --switch-reward: leaving the level by pressing its exit switch
    "living": -0.001,
    "timeout": 0.0,  # --timeout-penalty: the tick cap ending the game
    "subgoal": 0.0,
    "subgoal_exit_boost": 2.0,
    "exit_hint": 0.0,  # real maps: reward per 64 units closer to an exit along the map (doomai.envs.exithint)
    "new_cell_exit_boost": 3.0,
    "hint_switches": 0.0,  # 1: the exit hint leads to the switch of a closed barrier first (ExitHint switches)
}

NEAR_EXIT = (300.0, 4000.0)  # practice near-exit starts: walking distance to the exit, drawn uniformly
NEAR_EXIT_PICK = 5  # choose among this many spots closest to the drawn distance
DOOR_OPEN_GAP = 56.0
CELL = 64.0
GATE_OPEN = -1  # same pseudo lock number as doomai.envs.subgoals: a switch-opened gate is open
LOOKUP_CELL = 16.0
AMMO_SLICE = slice(S.VITALS_INDEX["ammo_bullets"], S.VITALS_INDEX["ammo_cells"] + 1)
ENEMY_TYPES = np.array([i for i, t in enumerate(S.ENTITY_TYPES) if t.startswith("enemy")])
SELECTED_AMMO = S.VITALS_INDEX["selected_weapon_ammo"]
SELECTED_WEAPON = S.VITALS_INDEX["selected_weapon"]
SLOW_WEAPONS = (5, 6, 7)  # rockets, plasma and the BFG land some decisions after the shot
POSE_VARS = [GAME_VARIABLES.index(v) for v in (vd.GameVariable.POSITION_X, vd.GameVariable.POSITION_Y, vd.GameVariable.ANGLE)]
HEALTH = S.VITALS_INDEX["health"]
AMMO_LOW = np.array([40.0, 8.0, 4.0, 40.0], np.float32)  # bullets, shells, rockets, cells: below this counts as running low
HEALTH_LOW = 60.0


# What true_state() returns, for the training-only critic (doomai.critic): the way to the next goal (generated levels;
# real maps with an exit hint give only the distance), then the state of the game. Directions are the player's own.
TRUTH = ("route", "want_key", "want_lock", "want_exit", "distance", "stages_left", "ahead_forward", "ahead_right", "goal_forward", "goal_right",
         "explored", "time_used", "health", "enemies_left")


def need(prev, low) -> np.ndarray:
    """0 when stocked, rising to 1 when empty: how much the agent needs what it just picked up."""
    return np.clip(1.0 - np.asarray(prev, np.float32) / low, 0.0, 1.0)
PROJECTILE = S.ENTITY_TYPES.index("projectile")
THREAT_RANGE = 0.5  # entity distance in 1024-unit steps
VEL_RIGHT = S.VITALS_INDEX["vel_right"]
STRAFE_SPEED = 8.0  # map units per tic at full sideways speed
CLOSE_RAY = 128.0 / 1024.0
BOXED_SHARE = 0.75
KEY_COLOUR = ("blue", "yellow", "red", "blue", "yellow", "red")  # vitals key_* order: cards then skulls
LOCK_COLOUR = {1: "red", 2: "blue", 3: "yellow", 4: "red", 5: "blue", 6: "yellow", 129: "red", 130: "blue", 131: "yellow"}
ARMOR = S.VITALS_INDEX["armor"]
KEY_SLICE = slice(S.VITALS_INDEX["key_blue_card"], S.VITALS_INDEX["key_red_skull"] + 1)


RAY_STEPS = np.arange(16.0, S.RAY_RANGE, 32.0)
RAY_CLEAR = 24.0  # floor counts as seen up to this far before what a ray hits


def floor_seen(pose, distance) -> set[tuple[int, int]]:
    """The 64-unit squares the rays cross from this true (x, y, angle): the floor the agent's own map marks as seen (landmarks.LevelMap)."""
    x, y, angle = (float(v) for v in pose)
    dist = np.nan_to_num(np.asarray(distance, np.float64), nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0) * S.RAY_RANGE
    turn = np.radians(angle) + np.arange(len(dist)) * 2.0 * np.pi / len(dist)
    ray, step = np.nonzero(RAY_STEPS[None, :] < dist[:, None] - RAY_CLEAR)
    i = np.floor((x + np.cos(turn[ray]) * RAY_STEPS[step]) / CELL).astype(np.int64)
    j = np.floor((y + np.sin(turn[ray]) * RAY_STEPS[step]) / CELL).astype(np.int64)
    return set(zip(i.tolist(), j.tolist())) | {(int(x // CELL), int(y // CELL))}


def _is_enemy(etype: np.ndarray) -> np.ndarray:
    return (etype >= ENEMY_TYPES[0]) & (etype <= ENEMY_TYPES[-1])


class SectorLocator:
    """Which sector contains a point, by even-odd crossing over sector_polygons(); memoised per 16 units."""

    def __init__(self, polygons):
        ids, segs = [], []
        for sid, lines in polygons:
            if len(lines):
                ids.append(np.full(len(lines), sid))
                segs.append(np.asarray(lines, np.float64))
        self.sector = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        seg = np.concatenate(segs) if segs else np.zeros((0, 4))
        self.x1, self.y1, self.x2, self.y2 = seg.T
        self.num = int(self.sector.max()) + 1 if len(self.sector) else 0
        self.cache: dict[tuple[int, int], int] = {}

    def locate(self, x: float, y: float) -> int:
        key = (int(x // LOOKUP_CELL), int(y // LOOKUP_CELL))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        px, py = (key[0] + 0.5) * LOOKUP_CELL, (key[1] + 0.5) * LOOKUP_CELL
        spans = (self.y1 > py) != (self.y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = self.x1 + (py - self.y1) * (self.x2 - self.x1) / (self.y2 - self.y1)
        crossing = spans & (xint > px)
        counts = np.bincount(self.sector[crossing], minlength=self.num)
        inside = np.flatnonzero(counts % 2 == 1)
        sid = int(inside[0]) if len(inside) else -1
        self.cache[key] = sid
        return sid


class ShapedDoomEnv(DoomEnv):
    def __init__(self, *args, reward: dict | None = None, subgoal_grid: str | None = None, auto_ticks: bool = False, engine_args: str = "", subgoal_heights: list | None = None, **kwargs):
        """auto_ticks (real maps): replace episode_ticks with a cap sized to the map's route to the exit
        (ExitHint.ticks, or TICKS_NO_ROUTE when the map has no hint); a practice start near the exit gets a
        cap sized to the walk left from there. Every real-map caller sets it; there is no fixed real-map cap.
        engine_args: extra arguments for the game itself, e.g. doomai.envs.thin's to leave monsters out (practice only).
        subgoal_heights: floor heights of the subgoal grid's cells, for levels with drops (doomai.maps.terrain)."""
        with game_args(engine_args):
            super().__init__(*args, **kwargs)
        self._monsters = 0
        self._switches = Switches(self.wad, self.map_name)
        self.reward_cfg = dict(REWARD, **(reward or {}))
        self._locator: SectorLocator | None = None
        self._subgoals = None
        if subgoal_grid and self.reward_cfg["subgoal"] > 0:
            from doomai.envs.subgoals import Subgoals

            self._subgoals = Subgoals(subgoal_grid, subgoal_heights)
        self._hint = None
        if not subgoal_grid and (self.reward_cfg["exit_hint"] > 0 or auto_ticks):
            from doomai.envs.exithint import ExitHint

            try:
                import doom_env.wrapper as wrapper

                self._hint = ExitHint(self.wad, self.map_name, skill=wrapper.SKILL, switches=self.reward_cfg["hint_switches"] > 0)
            except (ValueError, KeyError, IndexError, struct.error):
                self._hint = None
        self._hint_phi = None
        self.auto_ticks = bool(auto_ticks and self._hint is not None)
        if self.auto_ticks:
            self._set_ticks(self._hint.ticks())
        elif auto_ticks:  # no exit hint for this map (not Doom binary format): the cap for a map with no known route
            from doomai.envs.exithint import TICKS_NO_ROUTE

            self._set_ticks(TICKS_NO_ROUTE)
        self.map_ticks = self.episode_ticks
        self.near_exit_p = 0.0  # practice: chance a reset starts near the exit (needs the exit hint)
        self.near_exit_range = None  # practice: (low, high) distance of those starts, on any open floor; None = NEAR_EXIT, on pickups
        self.start_dist = -1.0
        self._warped = False
        self._moved = 0  # exit hint switches: bits of the barriers that have moved this game

    def _observe(self, state, first: bool = False) -> dict:
        """The official observation plus "pose", the true (x, y, angle), and "enemy_name", the class name of each visible
        enemy, and "switches", the switches in line of sight; only trackers with true_pose, enemy_kind and switches read them."""
        obs = super()._observe(state, first=first)
        obs["pose"] = np.array([self._last_vars[i] for i in POSE_VARS], np.float64)
        obs["enemy_name"] = self._enemy_names(state, obs)
        if first:
            self._switches.reset()
        obs["switches"] = self._switches.view(*obs["pose"], self._geometry)
        if first:
            self._monsters = sum(o.category == "Monster" for o in state.objects)
        return obs

    def _enemy_names(self, state, obs: dict) -> list[str]:
        """The class name of the monster behind each entity row, "" for other rows, matched by true position."""
        ents = obs["visible_entities"]
        names = [""] * len(ents["mask"])
        rows = np.flatnonzero((ents["mask"] > 0) & _is_enemy(ents["entity_type"]))
        if len(rows):
            px, py, angle = obs["pose"]
            dist, sin, cos = ents["features"][rows, :3].astype(np.float64).T
            heading = np.radians(angle) + np.arctan2(sin, cos)
            x, y = px + S.RAY_RANGE * dist * np.cos(heading), py + S.RAY_RANGE * dist * np.sin(heading)
            monsters = [(o.position_x, o.position_y, o.name) for o in state.objects if o.category == "Monster"]
            at = np.array([m[:2] for m in monsters])
            for row, k in zip(rows, np.argmin((at[:, 0, None] - x) ** 2 + (at[:, 1, None] - y) ** 2, axis=0)):
                names[row] = monsters[k][2]
        return names

    def _set_ticks(self, ticks: int) -> None:
        self.episode_ticks = int(ticks)
        self._game.set_episode_timeout(self.episode_ticks)

    def _hint_potential(self, st, keys) -> float | None:
        if self._hint is None:
            return None
        return self._hint.potential(self._locator.locate(st["x"], st["y"]), st["x"], st["y"], held_colours(keys) | self._barriers_moved(st))

    def exit_distance(self) -> float | None:
        """Walking distance left to the exit by the exit hint, None without one (generated levels, or the hint switched off)."""
        return None if self._hint_phi is None else -self._hint_phi

    def way_left(self) -> float | None:
        """How much of the way out is left: exit_distance on real maps; on generated levels the grid steps through the keys, doors and
        switches still needed, each goal counting as one longest walk. None where neither is known."""
        if self._subgoals is None or not self._subgoals.stages:
            return self.exit_distance()
        end = (len(self._subgoals.stages) - 1) * self._subgoals.d_max
        return float(end - self._potential(self.privileged_state(), self._last_obs["vitals"]))

    def _barriers_moved(self, st) -> int:
        """Bits of the hint's barriers whose floor or ceiling has moved at any time this game. They stay set when a lift goes
        back up, or riding it would cost the reward again and calling it over and over would pay."""
        for bit, sectors in self._hint.switch_sectors.items():
            if not self._moved & bit:
                now = st["sector_floor"][sectors], st["sector_ceiling"][sectors]
                if any(np.any(np.abs(h - h0[sectors]) > 1.0) for h, h0 in zip(now, self._heights)):
                    self._moved |= bit
        return self._moved

    def _opened_locks(self) -> set[int]:
        opened = {int(lock) for lock in self._door[self._opened] if lock > 0}
        if self._gate_sectors and any(self._opened[s] for s in self._gate_sectors):
            opened.add(GATE_OPEN)
        return opened

    def _potential(self, st, vitals) -> float:
        if self._subgoals is None:
            return 0.0
        return self._subgoals.potential(st["x"], st["y"], vitals, self._opened_locks())

    def true_state(self) -> np.ndarray:
        """The TRUTH numbers for the current state, each roughly between -1 and 1. Training only: the critic reads them,
        never the policy."""
        st, vitals = self.privileged_state(), self._last_obs["vitals"]
        t = dict.fromkeys(TRUTH, 0.0)
        way = None if self._subgoals is None else self._subgoals.way(st["x"], st["y"], vitals, self._opened_locks())
        if way is not None:
            goal = "want_exit" if way["goal"] == "exit" else "want_key" if way["goal"] in "rby" else "want_lock"  # a lock, gate or switch
            t.update({"route": 1.0, goal: 1.0, "distance": min(way["cells"], 200) / 50, "stages_left": (len(self._subgoals.stages) - 1 - way["stage"]) / 6})
            a = np.radians(st["angle"])
            for name, (x, y) in (("ahead", way["ahead"]), ("goal", way["at"])):
                dx, dy = x - st["x"], y - st["y"]
                far = max(1.0, float(np.hypot(dx, dy)))
                t[f"{name}_forward"] = (dx * np.cos(a) + dy * np.sin(a)) / far
                t[f"{name}_right"] = (dx * np.sin(a) - dy * np.cos(a)) / far
        elif self._hint_phi is not None:
            t.update(want_exit=1.0, distance=min(-self._hint_phi / CELL, 200) / 50)
        floor = 400 if self._subgoals is None else self._subgoals.floor_cells
        t.update(explored=min(1.0, len(self._cells_seen) / floor), time_used=min(1.0, st["tic"] / max(1, self.episode_ticks)),
                 health=max(0.0, st["health"]) / 100, enemies_left=min(3.0, max(0, self._monsters - st["kills"]) / 10))
        return np.array([t[k] for k in TRUTH], np.float32)

    def _near_exit_start(self) -> float:
        """Practice only (real maps): move the player to a pickup or start spot about NEAR_EXIT units of
        walking from the exit, first collecting a random subset of the map's keys by stepping onto them,
        so the start can lie past a locked door. Returns the walking distance left, or -1 if no start was chosen;
        `_warped` says whether the player was moved anyway (keys collected before no routed spot was found)."""
        self._warped = False
        hint = self._hint
        if hint is None or not hint.keys and not hint.things:
            return -1.0
        rng = self.np_random
        colours = sorted({c for c, _x, _y in hint.keys})
        want = sum(c for c in colours if rng.random() < 0.5)
        if self.near_exit_range is not None and not hint.near_spots(want, *self.near_exit_range, rng, count=1):
            want = sum(colours)  # the exit is behind a door these keys do not open
        g = self._game
        noop = self._to_buttons(np.zeros(9, np.int8))
        fwd, back = np.zeros(9, np.int8), np.zeros(9, np.int8)
        fwd[0], back[1] = 1, 1
        g.make_action(noop, 1)  # the first tic after a new episode does not pick things up
        taken = set()
        for c, kx, ky in hint.keys:
            if c & want and c not in taken:
                taken.add(c)
                self._warped = True
                g.send_game_command(f"warp {kx:.0f} {ky:.0f}")
                g.make_action(self._to_buttons(fwd), 2)  # touching happens when moving
                g.make_action(self._to_buttons(back), 2)
        if g.is_episode_finished():
            return -1.0
        # Some pickups fail (a key on a ledge or in a closed cage): plan with the keys actually held.
        held = held_colours(self._observe(g.get_state())["vitals"][KEY_SLICE])
        if self.near_exit_range is not None:
            low, high = self.near_exit_range
            spots = hint.near_spots(held, *self._near_draw(rng), rng) or hint.near_spots(held, low, high, rng) or hint.near_spots(held, high, 2 * high, rng)
            for x, y, d in spots:
                self._warped = True
                g.send_game_command(f"warp {x:.0f} {y:.0f}")
                g.make_action(noop, 2)
                if g.is_episode_finished():
                    return -1.0
                if np.hypot(g.get_game_variable(vd.GameVariable.POSITION_X) - x, g.get_game_variable(vd.GameVariable.POSITION_Y) - y) < 16:
                    return float(d)
            return -1.0  # no such spot on this map: a normal start
        pts = []
        for x, y in hint.things:
            phi = hint.potential(self._locator.locate(x, y), x, y, held)
            if phi is not None:
                pts.append((x, y, -phi))
        if not pts:
            return -1.0
        target = rng.uniform(*NEAR_EXIT)
        pts.sort(key=lambda p: abs(p[2] - target))
        x, y, d = pts[int(rng.integers(min(NEAR_EXIT_PICK, len(pts))))]
        g.send_game_command(f"warp {x:.0f} {y:.0f}")
        g.make_action(noop, 2)
        return float(d)

    def _near_draw(self, rng) -> tuple[float, float]:
        """A band of distances inside near_exit_range, so that far starts are as common as close ones."""
        low, high = self.near_exit_range
        width = max(200.0, (high - low) / 4)
        at = rng.uniform(low, max(low, high - width))
        return at, at + width

    def reset(self, *, seed=None, options=None):
        if self.auto_ticks and self.episode_ticks != self.map_ticks:
            self._set_ticks(self.map_ticks)  # undo a near-exit cap from the last game
        obs, info = super().reset(seed=seed, options=options)
        if self._locator is None:
            self._locator = SectorLocator(self.sector_polygons())
        self.start_dist = -1.0
        self._moved, self._heights = 0, (self._geometry.floor.copy(), self._geometry.ceil.copy())
        if self.near_exit_p > 0 and self.np_random.random() < self.near_exit_p:
            self.start_dist = self._near_exit_start()
            if self.start_dist >= 0 and self.auto_ticks:
                from doomai.envs.exithint import TICKS_NEAR_MIN

                self._set_ticks(min(self.map_ticks, self._hint.ticks(self.start_dist, low=TICKS_NEAR_MIN)))
            if self._game.is_episode_finished() or (self.start_dist < 0 and self._warped):
                # The warps ended the game (died on a key spot, or touching a key crossed an exit line): play this
                # game from the normal start instead, or the next step() would raise and restart the whole worker.
                # Likewise when keys were collected but no spot had a route: the player stands on a key spot
                # holding keys, which the first observation, the potentials and the tier would not describe.
                self.start_dist = -1.0
                if self.auto_ticks:
                    self._set_ticks(self.map_ticks)
                obs, info = super().reset(seed=None, options=options)
            elif self.start_dist >= 0:
                obs = self._observe(self._game.get_state())
                info = self._info()
        st = self.privileged_state()
        self._door = st["door_lock"].copy()
        self._opened = (self._door >= 0) & (st["sector_ceiling"] - st["sector_floor"] >= DOOR_OPEN_GAP)
        self._gate_sectors = []
        if self._subgoals is not None and self._subgoals.gates:
            rows = self._subgoals.rows
            self._gate_sectors = [s for s in (self._locator.locate((c + 0.5) * CELL, (rows - 1 - r + 0.5) * CELL) for r, c in self._subgoals.gates) if s >= 0]
        self._sectors_seen: set[int] = set()
        self._cells_seen: set[tuple[int, int]] = set()
        # Floor seen so far, for new_seen; what the start shows is not paid for.
        self._floor_seen = floor_seen(obs["pose"], obs["rays"]["distance"]) if self.reward_cfg["new_seen"] else set()
        self._prev = {
            "kills": st["kills"],
            "damage_taken": st["damage_taken"],
            "damage_dealt": self._game.get_game_variable(vd.GameVariable.DAMAGECOUNT),
            "keys": obs["vitals"][KEY_SLICE].copy(),
            "ammo": obs["vitals"][AMMO_SLICE].copy(),
            "health": float(obs["vitals"][HEALTH]),
            "armor": float(obs["vitals"][ARMOR]),
            "weapons": self._weapons_owned(),
            "slots": self._weapon_slots(),
            "in_hand": float(obs["vitals"][SELECTED_WEAPON]),
            "turn": 0,
        }
        self.pickups = 0
        self.futile_uses = 0
        self.dodges = 0
        self.boxed_fighting = 0
        # Diagnostics only (logged, never rewarded): why games end the way they do.
        self._diag = {"dry_steps": 0, "low_hp_steps": 0, "fist_fights": 0, "enemy_steps": 0, "min_health": float(obs["vitals"][HEALTH]),
                      "health_gained": 0.0, "ammo_gained": 0.0, "ammo_spent": 0.0, "dealt": 0.0, "taken": 0.0, "use_presses": 0,
                      "weapon_switches": 0, "weapon_pickups": 0, "better_pickups": 0, "max_stall": 0, "first_key_step": -1.0, "last_progress_step": 0,
                      "shots": 0, "shots_hit": 0, "turn_flips": 0}
        self._stall = 0
        self._threat = self._incoming(obs)
        self._visit(st)
        self._enemy_in_view = self._sees_enemy(obs)
        self._has_ammo = obs["vitals"][SELECTED_AMMO] > 0
        self._facing = facing(obs["switches"])
        self.episode_terms = {}
        self.episode_steps = 0
        self._phi = self._potential(st, obs["vitals"])
        self._hint_phi = self._hint_potential(st, obs["vitals"][KEY_SLICE])
        self._stage = (self._subgoals.stage(obs["vitals"], self._opened_locks()) if self._subgoals is not None and self._subgoals.stages else -1)
        return obs, info

    def _locked_ahead_without_key(self, st, keys) -> bool:
        """Training-only check: is the closed door right in front of the player locked to a key colour
        it does not hold? Used to discourage pressing USE on it over and over."""
        a = np.radians(st["angle"])
        held = {KEY_COLOUR[i] for i in range(len(KEY_COLOUR)) if keys[i] > 0.5}
        for d in (24.0, 48.0, 72.0, 96.0):
            sec = self._locator.locate(st["x"] + d * np.cos(a), st["y"] + d * np.sin(a))
            if sec < 0 or sec >= len(self._door):
                continue
            lock = int(self._door[sec])
            if lock > 0:
                closed = st["sector_ceiling"][sec] - st["sector_floor"][sec] < DOOR_OPEN_GAP
                return closed and LOCK_COLOUR.get(lock) is not None and LOCK_COLOUR[lock] not in held
        return False

    def _weapons_owned(self) -> int:
        return sum(self._game.get_game_variable(getattr(vd.GameVariable, f"WEAPON{i}")) > 0 for i in range(2, 8))

    def _weapon_slots(self) -> set[int]:
        return {i for i in range(2, 8) if self._game.get_game_variable(getattr(vd.GameVariable, f"WEAPON{i}")) > 0}

    @staticmethod
    def _incoming(obs) -> bool:
        """A projectile in view, within 512 units and heading toward the player."""
        ents = obs["visible_entities"]
        m = (np.asarray(ents["mask"]) > 0) & (np.asarray(ents["entity_type"]) == PROJECTILE)
        if not m.any():
            return False
        f = np.asarray(ents["features"], np.float64)[m]
        d, s, c, vf, vr = f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4]
        closing = (c * vf + s * -vr) < 0
        return bool(np.any((d < THREAT_RANGE) & closing))

    @staticmethod
    def _boxed(obs) -> bool:
        """Most of the 64 rays hit something within 128 units: a corridor or corner with little room."""
        dist = np.nan_to_num(np.asarray(obs["rays"]["distance"], np.float64), nan=1.0)
        return bool(np.mean(dist < CLOSE_RAY) >= BOXED_SHARE)

    @staticmethod
    def _sees_enemy(obs) -> bool:
        ents = obs["visible_entities"]
        mask = np.asarray(ents["mask"]) > 0
        return bool(_is_enemy(np.asarray(ents["entity_type"])[mask]).any())

    def _map(self, obs) -> float:
        """Reward for the floor squares seen for the first time, each worth a little less than the one before."""
        before = len(self._floor_seen)
        self._floor_seen |= floor_seen(obs["pose"], obs["rays"]["distance"])
        decay = self.reward_cfg["new_seen_decay"]
        return self.reward_cfg["new_seen"] * (decay**before - decay ** len(self._floor_seen)) / (1.0 - decay)

    def _visit(self, st) -> tuple[int, float]:
        sector = self._locator.locate(st["x"], st["y"])
        new_sector = int(sector >= 0 and sector not in self._sectors_seen)
        self._sectors_seen.add(sector)
        cell = (int(st["x"] // CELL), int(st["y"] // CELL))
        cell_reward = 0.0
        if cell not in self._cells_seen:
            cell_reward = self.reward_cfg["new_cell"] * self.reward_cfg["new_cell_decay"] ** len(self._cells_seen)
            self._cells_seen.add(cell)
        return new_sector, cell_reward

    def step(self, action):
        at_exit = self._switches.press(bool(np.asarray(action)[7]))
        obs, _, terminated, truncated, info = super().step(action)
        self.episode_steps += 1
        cfg = self.reward_cfg
        st = self.privileged_state()
        terms: dict[str, float] = {"living": cfg["living"]}

        kills = st["kills"] - self._prev["kills"]
        terms["kill"] = cfg["kill"] * kills
        taken = st["damage_taken"] - self._prev["damage_taken"]
        terms["damage_taken"] = cfg["damage_taken"] * taken
        dealt_now = self._game.get_game_variable(vd.GameVariable.DAMAGECOUNT)
        terms["damage_dealt"] = cfg["damage_dealt"] * max(0.0, dealt_now - self._prev["damage_dealt"])

        keys = obs["vitals"][KEY_SLICE]
        terms["key"] = cfg["key"] * float(np.sum((keys > 0.5) & (self._prev["keys"] < 0.5)))
        ammo = obs["vitals"][AMMO_SLICE]
        terms["ammo_used"] = cfg["ammo_used"] * float(np.sum(np.maximum(0.0, self._prev["ammo"] - ammo)))
        # At most one hit or miss per decision, judged by the ammo spent and the damage dealt in it.
        shot = bool(np.any(ammo < self._prev["ammo"]))
        landed = shot and dealt_now > self._prev["damage_dealt"]
        terms["shot_hit"] = cfg["shot_hit"] * landed
        terms["shot_miss"] = cfg["shot_miss"] * (shot and not landed and self._prev["in_hand"] not in SLOW_WEAPONS)
        turn = int(np.asarray(action)[5]) - int(np.asarray(action)[4])
        flipped = turn * self._prev["turn"] < 0
        terms["turn_flip"] = cfg["turn_flip"] * flipped
        alive = not st["dead"]
        health, armor = float(obs["vitals"][HEALTH]), float(obs["vitals"][ARMOR])
        weapons = self._weapons_owned()
        gains = {
            "pickup_health": max(0.0, health - self._prev["health"]) * (1.0 + 0.5 * cfg["need_boost"] * float(need(self._prev["health"], HEALTH_LOW))) if alive else 0.0,
            "pickup_armor": max(0.0, armor - self._prev["armor"]) if alive else 0.0,
            "pickup_ammo": float(np.sum(np.maximum(0.0, ammo - self._prev["ammo"]) * (1.0 + cfg["need_boost"] * need(self._prev["ammo"], AMMO_LOW)))) if alive else 0.0,
            "pickup_weapon": float(max(0, weapons - self._prev["weapons"])),
        }
        for k, g in gains.items():
            terms[k] = cfg[k] * g
        self.pickups += sum(g > 0 for g in gains.values())
        futile = bool(np.asarray(action)[7]) and not st["finished"] and self._locked_ahead_without_key(st, self._prev["keys"])
        terms["futile_use"] = cfg["futile_use"] * float(futile)
        self.futile_uses += int(futile)
        fired_blind = bool(np.asarray(action)[6]) and not self._enemy_in_view and self._has_ammo
        terms["idle_fire"] = cfg["idle_fire"] * float(fired_blind)
        sideways = min(1.0, abs(float(obs["vitals"][VEL_RIGHT])) / STRAFE_SPEED)
        dodge = sideways if (self._threat and not st["finished"]) else 0.0
        terms["dodge"] = cfg["dodge"] * dodge
        self.dodges += int(dodge > 0.5)
        boxed = self._enemy_in_view and not st["finished"] and self._boxed(obs)
        terms["cornered"] = cfg["cornered"] * float(boxed)
        self.boxed_fighting += int(boxed)
        self._threat = self._incoming(obs)
        self._enemy_in_view = self._sees_enemy(obs)
        self._has_ammo = obs["vitals"][SELECTED_AMMO] > 0

        gap = st["sector_ceiling"] - st["sector_floor"]
        newly_open = (self._door >= 0) & ~self._opened & (gap >= DOOR_OPEN_GAP)
        self._opened |= newly_open
        terms["door"] = cfg["door"] * float(np.sum(newly_open & (self._door == 0)))
        terms["locked_door"] = cfg["locked_door"] * float(np.sum(newly_open & (self._door > 0)))

        if not st["finished"]:
            walked = len(self._cells_seen)
            new_sector, cell_reward = self._visit(st)
            terms["new_sector"] = cfg["new_sector"] * new_sector
            if self._subgoals is not None and self._subgoals.stages and self._stage == len(self._subgoals.stages) - 1:
                # Final stretch: only the exit is left and no sensor shows it, so new ground is worth
                # more than walking rooms it has already seen.
                cell_reward *= cfg["new_cell_exit_boost"]
            terms["new_cell"] = cell_reward
            if cfg["new_seen"]:
                terms["new_seen"] = self._map(obs)
            self._stall = 0 if len(self._cells_seen) > walked else self._stall + 1
            self._diag["max_stall"] = max(self._diag["max_stall"], self._stall)
            if self._subgoals is not None:
                phi = self._potential(st, obs["vitals"])
                scale = cfg["subgoal"]
                stage = self._subgoals.stage(obs["vitals"], self._opened_locks()) if self._subgoals.stages else -1
                last = len(self._subgoals.stages) - 1
                if stage == last and self._stage == last:
                    # Final stretch (every key and lock done): pull harder toward the exit, which no
                    # sensor shows, so it learns to link the exit's look with walking to it.
                    scale *= cfg["subgoal_exit_boost"]
                terms["subgoal"] = scale * (phi - self._phi)
                self._phi = phi
                self._stage = stage

        if self._hint is not None and not st["finished"]:
            phi = self._hint_potential(st, keys)
            if phi is not None and self._hint_phi is not None:
                terms["exit_hint"] = float(np.clip(cfg["exit_hint"] * (phi - self._hint_phi) / CELL, -1.0, 1.0))
            self._hint_phi = phi
        if not st["finished"]:
            now = facing(obs["switches"])
            terms["switch_face"] = cfg["switch_face"] * (now - self._facing)
            self._facing = now
        left = max(0.0, 1.0 - st["tic"] / max(1, st["episode_ticks"]))
        if info["exit_reached"]:
            terms["exit"] = cfg["exit"] + cfg["exit_health_bonus"] * max(0.0, st["health"]) / 100.0 + cfg["exit_time_bonus"] * left
            terms["switch_press"] = cfg["switch_press"] * at_exit
        if st["dead"]:
            terms["death"] = cfg["death"] + cfg["death_early"] * left
        if truncated and not terminated:
            terms["timeout"] = cfg["timeout"]

        d = self._diag
        act = np.asarray(action)
        d["dry_steps"] += int(np.sum(ammo) <= 0)
        d["low_hp_steps"] += int(health < 30)
        d["min_health"] = min(d["min_health"], health)
        seen = self._sees_enemy(obs)
        d["health_gained"] += max(0.0, health - self._prev["health"]) if alive else 0.0
        d["ammo_gained"] += float(np.sum(np.maximum(0.0, ammo - self._prev["ammo"])))
        d["ammo_spent"] += float(np.sum(np.maximum(0.0, self._prev["ammo"] - ammo)))
        d["dealt"] += max(0.0, dealt_now - self._prev["damage_dealt"])
        d["taken"] += max(0.0, taken)
        d["enemy_steps"] += int(seen)
        d["shots"] += int(shot)
        d["shots_hit"] += int(landed)
        d["turn_flips"] += int(flipped)
        d["fist_fights"] += int(bool(act[6]) and obs["vitals"][SELECTED_WEAPON] <= 1 and seen)
        d["use_presses"] += int(bool(act[7]))
        d["weapon_switches"] += int(bool(act[8]))
        # Weapon pickups, and upgrades: a new weapon in a higher slot than the one in hand just before.
        slots = self._weapon_slots()
        new_slots = slots - self._prev["slots"]
        d["weapon_pickups"] += len(new_slots)
        d["better_pickups"] += int(bool(new_slots) and max(new_slots) > self._prev["in_hand"])
        if d["first_key_step"] < 0 and terms["key"] > 0:
            d["first_key_step"] = float(self.episode_steps)
        if terms["key"] > 0 or terms["door"] > 0 or terms["locked_door"] > 0 or terms.get("new_sector", 0) > 0:
            d["last_progress_step"] = self.episode_steps
        self._prev.update(kills=st["kills"], damage_taken=st["damage_taken"], damage_dealt=dealt_now, keys=keys.copy(), ammo=ammo.copy(),
                          health=health, armor=armor, weapons=weapons, slots=slots, in_hand=float(obs["vitals"][SELECTED_WEAPON]), turn=turn)
        for k, v in terms.items():
            self.episode_terms[k] = self.episode_terms.get(k, 0.0) + v
        info = dict(info, reward_terms=terms)
        if terminated or truncated:
            info["episode_terms"] = dict(self.episode_terms)
            info["episode_stats"] = {
                "exit": float(info["exit_reached"]),
                "dead": float(st["dead"]),
                "kills": float(st["kills"]),
                "sectors": float(len(self._sectors_seen - {-1})),
                "cells": float(len(self._cells_seen)),
                "keys": float(np.sum(keys > 0.5)),
                "doors_opened": float(np.sum(self._opened)),
                "steps": float(self.episode_steps),
                "pickups": float(self.pickups),
                "futile_uses": float(self.futile_uses),
                "dodges": float(self.dodges),
                "boxed_fighting": float(self.boxed_fighting),
                "locks": float(np.sum(self._door > 0)),
                "locks_opened": float(np.sum(self._opened & (self._door > 0))),
                "end_health": float(health),
                "end_ammo": float(np.sum(ammo)),
                "end_weapon": float(obs["vitals"][SELECTED_WEAPON]),
                "weapons_owned": float(weapons),
                "end_stall": float(self._stall),
                "since_progress": float(self.episode_steps - self._diag["last_progress_step"]),
                "start_dist": float(self.start_dist),
                **{k: float(v) for k, v in self._diag.items() if k != "last_progress_step"},
            }
        return obs, float(sum(terms.values())), terminated, truncated, info
