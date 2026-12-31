"""Training-only subgoal shaping: a potential that rises as the agent gets closer to its next goal.

The goals come from the generator's solver path, in order: each key, then the locked door it opens,
and finally the exit. The potential of a state is

    scale * (stage * D_max - distance_to_current_goal)

where distance is the walking distance in grid cells with still-closed locks treated as walls.
Reaching a goal moves to the next stage, which never lowers the potential. ShapedDoomEnv adds the
change in potential to the reward each step, so the agent is paid for moving toward the key, then
back to its door, then on to the exit, which the analysis showed it stopped doing (it learned to
avoid locked doors even after holding the key). None of this is visible to the policy.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from doomai.maps.generate import climbable, solve_path
from doomai.maps.grid import CELL

KEY_VITAL = {"b": 8, "y": 9, "r": 10}
LOCK_NUMBER = {"R": 129, "B": 130, "Y": 131}
GATE_OPEN = -1  # pseudo lock number ShapedDoomEnv reports once a switch-opened gate is open
GOAL_CHARS = "rbyRBYSG"
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


class Subgoals:
    def __init__(self, grid: str, heights: list | None = None):
        self.lines = grid.strip("\n").splitlines()
        width = max(len(line) for line in self.lines)
        self.lines = [line.ljust(width, "#") for line in self.lines]
        self.rows = len(self.lines)
        self.heights = heights
        self.floor_cells = sum(ch not in "#XS" for line in self.lines for ch in line)
        path = solve_path(self.lines, heights) or []
        cells = [(r, c) for r, line in enumerate(self.lines) for c, ch in enumerate(line)]
        self.dest = next((rc for rc in cells if self.lines[rc[0]][rc[1]] == "t"), None)
        self.pads = [rc for rc in cells if self.lines[rc[0]][rc[1]] == "T"]
        self.gates = [rc for rc in cells if self.lines[rc[0]][rc[1]] == "G"]
        seq, seen = [], set()
        for r, c in path:
            ch = self.lines[r][c]
            if ch in GOAL_CHARS and ch not in seen:
                seen.add(ch)
                seq.append((ch, (r, c)))
        if path:
            seq.append(("exit", path[-1]))
        self.stages = seq
        self.dist = []
        for k, (ch, target) in enumerate(seq):
            closed = {cell for (c2, cell) in seq[k:] if c2 in LOCK_NUMBER or c2 == "G"} - {target}
            if any(c2 == "G" for c2, _ in seq[k:]):
                closed |= set(self.gates) - {target}
            self.dist.append(self._bfs(target, closed))
        self.d_max = 1 + max((max(d.values()) for d in self.dist if d), default=0)

    def _bfs(self, target, closed) -> dict:
        """Walking distance to target, searched backwards: a teleporter pad leads only to its
        destination, so it is reached from the destination and never walked out of."""
        dist = {target: 0}
        queue = deque([target])
        while queue:
            r, c = queue.popleft()
            nexts = [(r + dr, c + dc) for dr, dc in DIRS]
            if (r, c) == self.dest:
                nexts += self.pads
            for n in nexts:
                if not (0 <= n[0] < self.rows and 0 <= n[1] < len(self.lines[0])) or n in dist:
                    continue
                ch = self.lines[n[0]][n[1]]
                if ch in "#XS" or n in closed or (ch == "T" and (r, c) != self.dest):
                    continue
                if self.lines[r][c] not in "#XS" and not climbable(self.heights, self.lines, n, (r, c)):
                    continue
                dist[n] = dist[(r, c)] + 1
                queue.append(n)
        return dist

    def stage(self, vitals: np.ndarray, opened_locks: set[int]) -> int:
        for k, (ch, _) in enumerate(self.stages):
            if ch in KEY_VITAL and vitals[KEY_VITAL[ch]] < 0.5:
                return k
            if ch in LOCK_NUMBER and LOCK_NUMBER[ch] not in opened_locks:
                return k
            if ch in "SG" and GATE_OPEN not in opened_locks:
                return k
            if ch == "exit":
                return k
        return len(self.stages) - 1

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return self.rows - 1 - int(y // CELL), int(x // CELL)

    def way(self, x: float, y: float, vitals: np.ndarray, opened_locks: set[int], ahead: int = 3) -> dict | None:
        """The current goal from a position: its stage and character, the walk to it in cells, and the points (x, y) `ahead`
        cells down that walk and at the goal. None where no walk is known."""
        if not self.stages:
            return None
        k = self.stage(vitals, opened_locks)
        dist, cell = self.dist[k], self.cell(x, y)
        if cell not in dist:
            return None
        ch, goal = self.stages[k]
        point = lambda rc: ((rc[1] + 0.5) * CELL, (self.rows - 1 - rc[0] + 0.5) * CELL)  # noqa: E731
        step = cell
        for _ in range(ahead):
            nexts = [(step[0] + dr, step[1] + dc) for dr, dc in DIRS] + ([self.dest] if step in self.pads else [])
            step = next((n for n in nexts if dist.get(n, self.d_max) < dist[step]), step)
        return {"stage": k, "goal": ch, "cells": dist[cell], "ahead": point(step), "at": point(goal)}

    def potential(self, x: float, y: float, vitals: np.ndarray, opened_locks: set[int]) -> float:
        if not self.stages:
            return 0.0
        k = self.stage(vitals, opened_locks)
        d = self.dist[k].get(self.cell(x, y), self.d_max)
        return float(k * self.d_max - d)
