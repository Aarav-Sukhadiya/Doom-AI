"""Scripted walk that proves a pool map can be finished with the agent's buttons (training-only tool).

It plays the map in the official DoomEnv (Freedoom 2 IWAD, skill 3, 4 tics per decision) pressing only the
agent's buttons: forward, back, strafe, turn left/right, use and attack. It never jumps or crouches (the agent
has no such buttons) and turns at the agent's turning speed. It reads its true position from
privileged_state() and follows the shortest route from doomai.pool.route.Planner, re-planned every decision
with the keys it holds. Monsters are removed and the player made invulnerable (the console's "kill monsters"
and "god"), so the walk measures the map's layout; monsters, ammo and health are measured separately.

When it stops making progress it presses USE (doors, lifts), then looks for a closed barrier ahead whose tag a
switch or walk-over line elsewhere opens and goes to press or cross that line, then wiggles, and finally bans
the crossing it is stuck at and plans again. The tic count when it reaches the exit is the map's walk, from
which the pool's tick cap is sized (doomai.pool.manifest.tick_cap).
"""

from __future__ import annotations

import math

import numpy as np

from doomai.envs.exithint import held_colours
from doomai.pool.route import SWITCH_EXITS, Planner, _point_line_distance, walk_trigger

FWD, BACK, LEFT, RIGHT, TURN_L, TURN_R, ATTACK, USE = 0, 1, 2, 3, 4, 5, 6, 7
LOOK = 40.0  # steer at the first way point further than this
TURN_OK = 9.0  # degrees of heading error left alone
FORWARD_OK = 50.0  # walk forward while the error is below this
USE_COOLDOWN = 10  # decisions between USE presses (pressing a moving door reverses it)
DOOR_COOLDOWN = 60  # decisions before pressing the same door again: a door opening or waiting open closes if pressed
STALL_USE, STALL_TRIGGER, STALL_WIGGLE, STALL_BAN = 5, 14, 24, 40  # decisions without progress
MAX_BANS = 30
BARRIER_LOOKAHEAD = 384.0
HEADROOM = 56.0
NEAR_BARRIER = 48.0
USE_RANGE = 60.0  # the engine's use range is 64 units from the player's centre


def _seg_distance(x: float, y: float, segs: np.ndarray) -> float:
    a, b = segs[:, :2], segs[:, 2:]
    d = b - a
    t = np.clip(np.sum((np.array([x, y]) - a) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-9), 0.0, 1.0)
    return float(np.min(np.hypot(a[:, 0] + t * d[:, 0] - x, a[:, 1] + t * d[:, 1] - y)))
STEP = 24.0


def _err(angle: float, x: float, y: float, tx: float, ty: float) -> float:
    bearing = math.degrees(math.atan2(ty - y, tx - x))
    return ((bearing - angle + 180.0) % 360.0) - 180.0


class Walker:
    def __init__(self, env, planner: Planner):
        self.env, self.p = env, planner
        self.mode = "route"
        self.field = None  # trigger mode: field toward the trigger's front point
        self.trigger = -1
        self.tried: set[int] = set()
        self.closed: set[int] = set()
        self.cross_steps = 0
        self.best = np.inf
        self.stall = 0
        self.stall_total = 0
        self.last_use = -100
        self.door_pressed: dict[int, int] = {}  # door sector -> decision it was last pressed at
        self.step_no = 0
        self.held = 0
        self.use_toggle = False

    def _reset_progress(self):
        self.best, self.stall = np.inf, 0

    def _barrier_triggers(self, pts, st, here: int) -> list[int]:
        """Untried lines that act on a closed tagged sector just ahead on the path (the sectors go to
        self.closed, which the way to the trigger must avoid)."""
        floor, ceil = st["sector_floor"], st["sector_ceiling"]
        x, y = st["x"], st["y"]
        out = []
        self.closed = set()
        cur_floor = floor[here] if 0 <= here < len(floor) else st["z"]
        for px, py, s, _r, _u in pts:
            if math.hypot(px - x, py - y) > BARRIER_LOOKAHEAD:
                break
            tag = int(self.p.tag[s]) if 0 <= s < self.p.n else 0
            if tag <= 0 or tag not in self.p.triggers:
                continue
            closed = ceil[s] - floor[s] < HEADROOM or floor[s] - cur_floor > STEP or ceil[s] - cur_floor < HEADROOM
            if closed:
                self.closed.add(int(s))
                out += [i for i in self.p.triggers[tag] if i not in self.tried and i not in out]
        # Closed barriers right beside the player (bars with gaps too narrow to pass, which the route squeezes
        # through because the gaps are open floor).
        for s, segs in self.p.barriers.items():
            if s in self.closed or not len(segs):
                continue
            if _seg_distance(x, y, segs) <= NEAR_BARRIER and ceil[s] - floor[s] < HEADROOM:
                self.closed.add(int(s))
                out += [i for i in self.p.triggers[int(self.p.tag[s])] if i not in self.tried and i not in out]
        return out

    def _start_trigger(self, candidates: list[int]) -> bool:
        best, choice = np.inf, None
        x, y = self.st["x"], self.st["y"]
        for i in sorted(candidates, key=lambda i: math.hypot(*np.subtract(self.p.line_mid(i), (x, y))))[:6]:
            field = self.p.field_to([self.p.front_point(i, 24.0)], self.held, self.closed)
            pts = self.p.follow(x, y, field)
            if pts and pts[0][3] + math.hypot(pts[0][0] - x, pts[0][1] - y) < best:
                best, choice = pts[0][3] + math.hypot(pts[0][0] - x, pts[0][1] - y), (i, field)
        if choice is None:
            self.tried.update(candidates)
            return False
        self.mode, (self.trigger, self.field) = "trigger", choice
        self._reset_progress()
        return True

    def act(self) -> np.ndarray:
        st = self.st = self.env.privileged_state()
        x, y, ang = st["x"], st["y"], st["angle"]
        held = held_colours(st["keys"])
        if held != self.held:
            self.held = held
            self._reset_progress()
            if self.mode == "trigger":
                self.field = self.p.field_to([self.p.front_point(self.trigger, 24.0)], held, self.closed)
        a = np.zeros(9, np.int8)
        self.step_no += 1
        if self.p.closed and self.step_no % 10 == 0:  # reopen sectors that have opened since (a switch, a lift)
            still = {s for s in self.p.closed if self._shut(s)}
            if still != set(self.p.closed):
                self.p.set_closed(still)
                self._reset_progress()

        if self.mode == "cross":  # just pressed a trigger line: walk through it, then back to the route
            tx, ty = self.p.front_point(self.trigger, -32.0)
            self.cross_steps += 1
            if self.cross_steps > 12 or math.hypot(tx - x, ty - y) < 16:
                self.mode = "route"
                self._reset_progress()
            else:
                return self._steer(a, ang, x, y, tx, ty)

        if self.mode == "trigger":
            pts = self.p.follow(x, y, self.field)
        else:
            pts = self.p.path(x, y, held)
        if not pts and self.p.closed and self.mode == "route":
            self.p.set_closed(())  # everything shut leaves no way: try the shut sectors again
            pts = self.p.path(x, y, held)
        if not pts:
            self.stall += 1
            self.stall_total += 1
            return self._unstick(a, None)

        rem = pts[0][3] + math.hypot(pts[0][0] - x, pts[0][1] - y)
        if rem < self.best - 8.0:
            self.best, self.stall = rem, 0
        else:
            self.stall += 1
            self.stall_total += 1

        tx, ty = pts[-1][0], pts[-1][1]
        for px, py, *_r in pts:
            if math.hypot(px - x, py - y) > LOOK:
                tx, ty = px, py
                break

        if self.mode == "trigger":
            fx, fy = self.p.front_point(self.trigger, 24.0)
            line = self.p.lines[self.trigger]
            reach = float(_point_line_distance(np.array([[x, y]]), np.array([[*line[0], *line[1]]]))[0, 0])
            if math.hypot(fx - x, fy - y) < 28 or (len(pts) <= 2 and self.stall >= STALL_USE and reach < USE_RANGE):
                # Aim inside the angle the switch line spans from here: the use trace must hit it, not a wall beside it.
                e1, e2 = _err(ang, x, y, *line[0]), _err(ang, x, y, *line[1])
                err, half = (e1 + e2) / 2.0, abs(e1 - e2) / 2.0
                if abs(e1 - e2) > 180.0:  # the line spans behind the player: aim at its middle
                    err, half = _err(ang, x, y, *self.p.line_mid(self.trigger)), 15.0
                if abs(err) > max(half - 3.0, 2.0):
                    a[TURN_L if err > 0 else TURN_R] = 1
                    return a
                a[USE] = 1
                a[ATTACK] = 1  # gun-triggered lines; harmless otherwise
                self.tried.add(self.trigger)
                front, back = line[5], line[6]
                self.mode = "cross" if back >= 0 and front >= 0 and walk_trigger(int(line[3])) else "route"
                self.cross_steps = 0
                self._reset_progress()
                return a
        else:
            ex, ey = pts[-1][0], pts[-1][1]
            near_end = pts[-1][4] < 0 and math.hypot(ex - x, ey - y) < 96
            kind, line = self.p.target_kind(ex, ey) if near_end else ("way", -1)
            if kind == "exit" and line >= 0 and self.p.lines[line][3] in SWITCH_EXITS:
                err = _err(ang, x, y, ex, ey)
                if abs(err) > 12:
                    a[TURN_L if err > 0 else TURN_R] = 1
                else:
                    a[FWD] = 1
                    # Not every decision: a door in front of the exit switch closes again if pressed while moving.
                    if self.step_no - self.last_use >= USE_COOLDOWN // 2:
                        a[USE] = 1
                        self.last_use = self.step_no
                return a

        if self.stall >= STALL_TRIGGER and self.mode == "route" and self.stall % 5 == 4:
            here = self.p.locate(x, y)
            cands = self._barrier_triggers(pts, st, here)
            if cands and self._start_trigger(cands):
                return a
        if self.stall >= STALL_USE:
            return self._unstick(a, pts, ang, x, y, tx, ty)
        return self._steer(a, ang, x, y, tx, ty)

    def _steer(self, a, ang, x, y, tx, ty):
        err = _err(ang, x, y, tx, ty)
        if err > TURN_OK:
            a[TURN_L] = 1
        elif err < -TURN_OK:
            a[TURN_R] = 1
        if abs(err) < FORWARD_OK:
            a[FWD] = 1
        return a

    def _shut(self, s: int) -> bool:
        """Whether sector s is shut to the player now: too little headroom, or a floor too high to step onto."""
        st = self.st
        floor, ceil = st["sector_floor"], st["sector_ceiling"]
        here = self.p.locate(st["x"], st["y"])
        cur = floor[here] if 0 <= here < len(floor) else st["z"]
        return bool(ceil[s] - floor[s] < HEADROOM or floor[s] - cur > STEP or ceil[s] - cur < HEADROOM)

    def _unstick(self, a, pts, ang=0.0, x=0.0, y=0.0, tx=0.0, ty=0.0):
        if pts is not None:
            self._steer(a, ang, x, y, tx, ty)
        if self.stall >= STALL_BAN:
            if self.mode == "trigger":
                self.tried.add(self.trigger)
                self.mode = "route"
            elif pts is not None and self.p.bans < MAX_BANS:
                ahead = [(u, s) for _x, _y, s, _r, u in pts if u >= 0 and math.hypot(_x - x, _y - y) > 8]
                here = self.p.locate(x, y)
                shut = [s for _u, s in ahead[:4] if s != here and self.p.moving[s] and s not in self.p.manual and self._shut(s)]
                if shut:  # a moving sector that stays shut: plan around it until it opens
                    self.p.set_closed(self.p.closed | {shut[0]})
                    self.p.bans += 1
                elif ahead:
                    self.p.ban(ahead[0][0])
            self._reset_progress()
            return a
        if self.stall >= STALL_WIGGLE:
            phase = (self.stall - STALL_WIGGLE) % 8
            a[:] = 0
            if phase < 3:
                a[LEFT if (self.stall // 8) % 2 else RIGHT] = 1
                a[FWD] = 1
            elif phase < 5:
                a[BACK] = 1
            else:
                self._steer(a, ang, x, y, tx, ty)
            return a
        if pts is not None and self.step_no - self.last_use >= USE_COOLDOWN:
            # Face the crossing it is stuck at (a door or lift line) before pressing: USE reaches 64 units ahead.
            here = self.p.locate(x, y)
            doors = [(px, py, s) for px, py, s, _r, _u in pts[:16]
                     if s != here and (s in self.p.manual or self.p.moving[s]) and math.hypot(px - x, py - y) < 96 and self._shut(s)]
            if doors:
                cx, cy, door = doors[0]
                if (self.step_no - self.door_pressed.get(door, -DOOR_COOLDOWN) < DOOR_COOLDOWN
                        or math.hypot(cx - x, cy - y) > USE_RANGE + 16):
                    a[:] = 0  # pressed already (let it open: pressing again closes it), or not in reach yet
                    return self._steer(a, ang, x, y, cx, cy)
            else:
                near = [(px, py) for px, py, s, _r, _u in pts if s != here and math.hypot(px - x, py - y) > 12] or [(tx, ty)]
                (cx, cy), door = near[0], -1
            err = _err(ang, x, y, cx, cy)
            a[:] = 0
            if abs(err) > 15:
                a[TURN_L if err > 0 else TURN_R] = 1
            else:
                a[FWD] = 1
                a[USE] = 1
                self.last_use = self.step_no
                if door >= 0:
                    self.door_pressed[door] = self.step_no
        return a


def walk(wad: str, map_name: str = "MAP01", planner: Planner | None = None, max_tics: int = 6300, seed: int = 0) -> dict:
    """Walk a map to its exit; returns whether it got there, the tics it took and what it had to do."""
    from doom_env.wrapper import DoomEnv

    planner = planner or Planner(wad, map_name)
    env = DoomEnv(wad, map_name, episode_ticks=max_tics, render_buffers=False)
    try:
        env.reset(seed=seed)
        g = env._game
        g.send_game_command("god")
        g.send_game_command("kill monsters")
        w = Walker(env, planner)
        info, term, trunc = {}, False, False
        travelled, last, tics = 0.0, None, 0
        while True:
            _obs, _r, term, trunc, info = env.step(w.act())
            st = env.privileged_state()
            tics = int(st["tic"]) if not st["finished"] else tics + 4
            if last is not None:
                d = math.hypot(st["x"] - last[0], st["y"] - last[1])
                travelled += d if d < 96 else 0.0
            last = (st["x"], st["y"])
            if term or trunc:
                break
        st = env.privileged_state()
        return {"exit": bool(info.get("exit_reached")), "tics": tics, "dead": bool(st["dead"]),
                "keys": int(np.sum(np.asarray(st["keys"]) > 0.5)), "bans": planner.bans, "triggers": len(w.tried),
                "stall_decisions": w.stall_total, "travelled": round(travelled, 1)}
    finally:
        env.close()
