"""Recurrent PPO for DoomNet, written for this project.

Game workers run in separate processes and step a few ShapedDoomEnv instances each; the learner
batches every environment's decision on the GPU, keeps the GRU state, and trains on sequence chunks.
Levels come from the procedural generator; each tier's difficulty rises on its own as the agent's
exit rate on that tier improves.

    python -m doomai.train --run v1 --tiers 1 2 3 --hours 2   (doomai.train keeps worker processes small)

Stop a run cleanly (checkpoint saved, every game closed) with: touch runs/<run>/STOP
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import deque
from multiprocessing.connection import wait
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "submission"))

from doomnet import USE_COOLDOWN, DoomNet, decode_action, log_prob_entropy, sample, stack, to_tensors  # noqa: E402
from doomnet import split_logits  # noqa: E402
from doomobs import HEADS, next_use_cooldown  # noqa: E402

from doomai.critic import PREFIX, TruthCriticNet, critic_part, playing_part  # noqa: E402
from doomai.worker import ARENA_TIER, FIGHT_TIER, FREEDOOM_TIER, NEAR_TIER, PACK_TIER, POOL_TIER_BASE, SCATTER_TIER, TIER_COUNT, worker_main  # noqa: E402

# Parameter-name prefixes of input branches that --init may add to an older checkpoint (zero-initialised).
NEW_BRANCH_PREFIXES = ("slot_", "crumb_", "map_", "weapon.", "space_", "clock_", "entv_", "kind_", "critic_")

# Stats tags: generated tiers 1-7, Freedoom 8, community packs 9, real maps started near the exit 10, and the
# curated pool 11-14 (POOL_TIER_BASE + the official category, 1-4, each pool map was labelled with), arenas 16,
# fight-to-exit gauntlets 17 and scattered-rooms levels 18.
POOL_CATEGORIES = 4
STAT_TIERS = list(range(1, NEAR_TIER + 1)) + [POOL_TIER_BASE + t for t in range(1, POOL_CATEGORIES + 1)] + [ARENA_TIER, FIGHT_TIER, SCATTER_TIER]
from doomai.tiers import OLD_TIER_COUNT  # noqa: E402  (checkpoints from before the 7-tier split: tiers 1-4)
from doomai.maps.generate import MAX_EPISODE_TICKS, TIER_MAX_TICKS  # noqa: E402


def widen_tiers(values, fill_new: float | None = None):
    """A checkpoint's per-tier curriculum list in today's numbering. Before the 7-tier split there were 4 tiers:
    old tier 4 is today's tier 5. New tiers 4, 6 and 7 get fill_new, or old tier 4's value when None."""
    if values is None or len(values) == TIER_COUNT:
        return values
    if len(values) != OLD_TIER_COUNT:
        raise ValueError(f"expected {OLD_TIER_COUNT} or {TIER_COUNT} tiers, got {len(values)}")
    t1, t2, t3, old4 = values
    new = old4 if fill_new is None else fill_new
    return [t1, t2, t3, new, old4, new, new]


def status_part(t: int, hist, difficulty, combat) -> str:
    """One tier's piece of the progress line."""
    mean = lambda k: np.mean([s[k] for s in hist])  # noqa: E731
    if t <= TIER_COUNT:
        return f"t{t}:exit={mean('exit'):.2f}/d={difficulty[t-1]:.1f}" + (f"/c={combat[t-1]:.1f}" if combat is not None else "")
    if t == FREEDOOM_TIER:
        return f"freedoom:exit={mean('exit'):.2f}/areas={mean('sectors'):.0f}"
    if t == PACK_TIER:
        return f"packs:exit={mean('exit'):.2f}/areas={mean('sectors'):.0f}/dead={mean('dead'):.2f}"
    if t == NEAR_TIER:
        return f"near:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"
    if t == FIGHT_TIER:
        return f"fight:exit={mean('exit'):.2f}/early={mean('left_early'):.2f}/dead={mean('dead'):.2f}/kills={mean('kills'):.1f}of{mean('level_enemies'):.1f}"
    if t == ARENA_TIER:
        return f"arena:clear={mean('exit'):.2f}/dead={mean('dead'):.2f}/l={mean('combat'):.1f}"
    if t == SCATTER_TIER:
        return f"scatter:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"
    return f"pool{t - POOL_TIER_BASE}:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"


def tier_label(t: int) -> str:
    named = {ARENA_TIER: "arena", FIGHT_TIER: "fight_exit", SCATTER_TIER: "scatter"}
    if t in named:
        return named[t]
    return f"pool_t{t - POOL_TIER_BASE}" if t > POOL_TIER_BASE else f"tier{t}"


def reward_options(args) -> dict:
    """The reward terms the flags change (doomai.envs.shaped.REWARD); the penalties are given as positive numbers."""
    out = {"subgoal": args.subgoal, "exit_hint": args.exit_hint}
    extra = {"shot_hit": args.shot_hit, "shot_miss": -args.shot_miss, "turn_flip": -args.turn_flip}
    return {**out, **{k: v for k, v in extra.items() if v}}


KL_BAND = (0.005, 0.03)

GUIDE = """
# How to read this dashboard

The x-axis of every chart is the **update number**: all games play 128 decisions each, then the
network learns once. Use the *Relative* horizontal axis for hours. Set smoothing to about 0.8.

Open the **CUSTOM SCALARS** tab. Panels, top to bottom:

1. **Is it winning?** *Validation score* is the most honest curve: every snapshot is scored on the same
   unseen full-difficulty levels (higher is better; the shipped agent is the bar to beat).
   *Exit rate* and *practice difficulty* are measured on the practice levels: when the curriculum
   makes a tier harder its exit rate dips, so read them together. Difficulty rising toward 1.0 is progress.
2. **How it plays:** deaths (lower is better), keys and doors (higher), areas explored (higher), and
   *time used*: the share of the time limit each episode takes. Near 1.0 means it runs out of time.
3. **Is learning healthy?** These should stay inside their bands rather than go up or down:
   entropy (how random the choices are) steady, about 0.5 to 0.8; KL (how much one update changes the
   policy) between the two dashed lines; explained variance (how well it predicts its own future
   reward) between 0.5 and 1.
4. **Where reward comes from:** the exit should be the largest source; if exploring or killing
   dominates while exits stay flat, the agent is farming side rewards.
5. **Speed and stability:** decisions per second; worker restarts and skipped updates should stay flat.
"""

LAYOUT = {
    "1 Is it winning?": {
        "Validation score on fixed unseen levels (higher is better)": ["Multiline", [r"eval/score", r"ref/shipped_score"]],
        "Validation exit rate per tier (unseen, full difficulty)": ["Multiline", [r"eval/tier\d_exit"]],
        "Practice exit rate per tier (higher is better)": ["Multiline", [r"tier\d/exit"]],
        "Practice difficulty per tier (rises as it improves, goal 1.0)": ["Multiline", [r"curriculum/difficulty_t\d"]],
    },
    "2 How it plays": {
        "Deaths per episode (lower is better)": ["Multiline", [r"tier\d/dead"]],
        "Keys picked up per episode (higher is better)": ["Multiline", [r"tier\d/keys"]],
        "Doors opened per episode (higher is better)": ["Multiline", [r"tier\d/doors_opened"]],
        "Areas explored per episode (higher is better)": ["Multiline", [r"tier\d/sectors"]],
        "Share of time limit used (near 1.0 = running out of time)": ["Multiline", [r"tier\d/time_used"]],
        "Enemies killed per episode": ["Multiline", [r"tier\d/kills"]],
    },
    "3 Is learning healthy? (stay inside the bands)": {
        "Randomness of choices (entropy)": ["Multiline", [r"ppo/ent$"]],
        "KL per update (between the dashed band)": ["Multiline", [r"ppo/kl$", r"ref/kl_(low|high)"]],
        "Explained variance (0.5 to 1 is healthy)": ["Multiline", [r"ppo/explained_variance", r"ref/ev_low"]],
        "Clip fraction (0.05 to 0.3)": ["Multiline", [r"ppo/clipfrac"]],
        "Value loss and gradient size": ["Multiline", [r"ppo/vf", r"ppo/grad"]],
        "Entropy coefficient (self-adjusting)": ["Multiline", [r"ppo/entropy_coef"]],
    },
    "4 Where reward comes from": {
        "Reward per episode by source": ["Multiline", [r"reward_terms/.*"]],
        "Total reward per episode by tier": ["Multiline", [r"tier\d/return"]],
    },
    "5 Speed and stability": {
        "Decisions per second": ["Multiline", [r"perf/decisions_per_s"]],
        "Share of time spent playing vs learning": ["Multiline", [r"perf/rollout_share"]],
        "Worker restarts and skipped updates (should stay flat)": ["Multiline", [r"health/.*"]],
    },
}



class NullWriter:
    """Stands in for SummaryWriter when TensorBoard is off."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


DIAG_EVERY = 10  # updates between rows of runs/<run>/diag.jsonl


def tier_summary(hist: list) -> dict:
    """Means of every per-game number for one tier, plus how games ended and the reward terms."""
    out = {"games": float(len(hist))}
    keys = {k for s in hist for k, v in s.items() if isinstance(v, (int, float)) and k != "tier"}
    for k in sorted(keys):
        vals = [s[k] for s in hist if k in s]
        out[k] = float(np.mean(vals))
    out_of_time = lambda s: not s["exit"] and not s["dead"] and not s.get("left_early")  # noqa: E731
    out["timeout"] = float(np.mean([out_of_time(s) for s in hist]))
    for end in ("dead", "exit"):
        sub = [s for s in hist if s[end]]
        if sub:
            out[f"{end}_at"] = float(np.mean([s["steps"] / max(1.0, s.get("cap", s["steps"])) for s in sub]))
    for kind, key, flag in (("switch", "switch_exit", 1.0), ("pad", "switch_exit", 0.0), ("mechanics", "mechanics", 1.0)):
        sub = [s for s in hist if s.get(key) == flag]
        if sub:
            out[f"{kind}_exit_rate"] = float(np.mean([s["exit"] for s in sub]))
    floor = [s for s in hist if s.get("level_weapons", 0) > 0]
    if floor:  # generated levels with a shotgun or chaingun on the floor: share where it took a better gun than in hand
        out["upgrade_rate"] = float(np.mean([s.get("better_pickups", 0) > 0 for s in floor]))
    dead = [s for s in hist if s["dead"]]
    if dead:
        out["dead_dry"] = float(np.mean([s.get("end_ammo", 1) <= 0 for s in dead]))
        out["dead_fist"] = float(np.mean([s.get("end_weapon", 2) <= 1 for s in dead]))
        out["dead_no_key"] = float(np.mean([s["keys"] < 0.5 for s in dead]))
    stuck = [s for s in hist if out_of_time(s)]
    if stuck:
        out["timeout_since_progress"] = float(np.mean([s.get("since_progress", 0) for s in stuck]))
        out["timeout_keys"] = float(np.mean([s["keys"] for s in stuck]))
    for group in ("pack", "skill"):
        values = sorted({s[group] for s in hist if group in s}, key=str)
        if values and any("pack" in s for s in hist):
            out[f"by_{group}"] = {
                str(v): {"games": len(sub), "exit": float(np.mean([s["exit"] for s in sub])), "dead": float(np.mean([s["dead"] for s in sub])),
                         "sectors": float(np.mean([s["sectors"] for s in sub])), "kills": float(np.mean([s["kills"] for s in sub])),
                         "steps": float(np.mean([s["steps"] for s in sub]))}
                for v in values for sub in [[s for s in hist if s.get(group) == v]]
            }
    terms = {k for s in hist for k in s.get("terms", {})}
    out["terms"] = {k: float(np.mean([s.get("terms", {}).get(k, 0.0) for s in hist])) for k in sorted(terms)}
    return out


def tier_scalars(summary: dict) -> dict:
    """The plain numbers of a tier_summary, for TensorBoard: not the reward terms (logged apart) nor the per-pack
    and per-skill breakdowns (nested dicts, kept for the status file and the dashboard)."""
    return {k: v for k, v in summary.items() if k != "terms" and not isinstance(v, dict)}


def settled_games(games, since: float, now: float, longest: float, window: int = 100) -> list:
    """The curriculum's sample for one tier: the latest `window` games (by start) that started at or after update
    `since` and before `now - longest` (that tier's longest game, see tier_wait). Every game started in that span has
    ended by `now`, so quick exits cannot
    crowd out timeouts, which only end at the tick cap. Judging the first games to finish instead read tier 1 as
    1.00 exits two updates after a resume while it sat at 0.86 (lstm2, update 335). Times are in updates."""
    done = sorted((s for s in games if since <= s["start"] <= now - longest), key=lambda s: s["start"])
    return done[-window:]


def tier_wait(tier: int, T: int, headroom: float = 1.25) -> float:
    """Updates a generated tier's longest game can last: its measured longest tick cap plus headroom, 4 tics per
    decision, T decisions per update. Tier 1 waits about 5 updates instead of the 21 the longest level of any tier
    needs; the trainer raises the figure if a longer game turns up."""
    return min(MAX_EPISODE_TICKS, headroom * TIER_MAX_TICKS.get(tier, MAX_EPISODE_TICKS)) / 4 / T


def explore_first_step(hist, i: int, difficulty, combat, explore_raise_at: float, combat_raise_at: float,
                       combat_step: float, combat_games: int) -> str | None:
    """Explore-first curriculum for tier i + 1: grow the layout with no enemies (30 games past explore_raise_at),
    then raise the combat level by combat_step (combat_games past combat_raise_at), or lower it by 0.05 below 15%
    exits. Changes difficulty/combat in place and returns what changed, or None. The combat rule counts only games
    played at the current combat level: games already running when it rose finish later at the old, easier level."""
    if difficulty[i] < 1.0:
        if len(hist) >= 30:
            rate = float(np.mean([s["exit"] for s in hist]))
            if rate > explore_raise_at:
                difficulty[i] = min(1.0, round(difficulty[i] + 0.1, 2))
                return f"layout -> {difficulty[i]:g} (exit {rate:.2f}, no enemies)"
        return None
    current = [s for s in hist if abs(s.get("combat", 1.0) - combat[i]) < 1e-6]
    if len(current) < combat_games:
        return None
    rate = float(np.mean([s["exit"] for s in current]))
    if rate > combat_raise_at and combat[i] < 1.0:
        combat[i] = min(1.0, round(combat[i] + combat_step, 2))
    elif rate < 0.15 and combat[i] > 0.0:
        combat[i] = max(0.0, round(combat[i] - 0.05, 2))
    else:
        return None
    return f"combat -> {combat[i]:g} (exit {rate:.2f})"


ARENA_GAMES = 100  # arena games at the current level needed before it changes


def arena_step(games: list, level: float) -> float:
    """The practice arenas' next level: up a tenth above 75% cleared, down half a tenth below 35%, judged on
    ARENA_GAMES games at the current level."""
    current = [s for s in games if abs(s["combat"] - level) < 1e-6]
    if len(current) < ARENA_GAMES:
        return level
    rate = float(np.mean([s["exit"] for s in current]))
    if rate > 0.75:
        return min(1.0, round(level + 0.1, 2))
    return max(0.0, round(level - 0.05, 2)) if rate < 0.35 else level


MASTERED_AT, FORGOTTEN_AT, MASTERED_SHARE = 0.90, 0.85, 0.25


def auto_mix(base: list, rates: dict, mastered: set) -> list:
    """Practice weights that keep a mastered tier at a quarter of its base weight. `rates` holds the exit rates of the
    tiers with enough games at full level; a tier joins `mastered` (changed in place) above MASTERED_AT and leaves
    it below FORGOTTEN_AT. explore1 spent 54% of its late practice on tiers it won 91-98% of the time."""
    mastered |= {t for t, r in rates.items() if r > MASTERED_AT}
    mastered -= {t for t, r in rates.items() if r < FORGOTTEN_AT}
    return [w * (MASTERED_SHARE if t in mastered else 1.0) for t, w in enumerate(base, 1)]


def carry_over(net, opt, checkpoint: dict, new_names: set) -> None:
    """--init from a full checkpoint: give every parameter that existed before its Adam moments back.
    A fresh Adam moves every weight by about the learning rate on its first steps, whatever the gradient,
    which shook a trained policy (KL 0.27 on the first update). New branches start with fresh state."""
    names = [n for n, _ in net.named_parameters()]
    old_names = [n for n in names if n not in new_names]
    saved = checkpoint["optimizer"]
    # Switching --priv-critic off: its parameters are the last ones (doomai.critic), and their moments are dropped.
    dropped = 0 if any(n.startswith(PREFIX) for n in names) else len(checkpoint.get("critic") or {})
    if len(saved["param_groups"][0]["params"]) - dropped != len(old_names):
        print("  optimizer state does not line up with the old parameters; starting Adam fresh", flush=True)
        return
    params = dict(net.named_parameters())
    old_state = {k: v for k, v in saved["state"].items() if int(k) < len(old_names)}
    for k, v in old_state.items():
        if "exp_avg" in v and tuple(v["exp_avg"].shape) != tuple(params[old_names[int(k)]].shape):
            print("  optimizer state shapes differ from the parameters; starting Adam fresh", flush=True)
            return
    index = {n: i for i, n in enumerate(names)}
    sd = opt.state_dict()  # keeps the learning rate given now
    sd["state"] = {index[old_names[int(k)]]: v for k, v in old_state.items()}
    load_optimizer(opt, sd)


def clip_gradients(net, limit: float) -> torch.Tensor:
    """Limit the gradient's norm and return it (not finite if any gradient is not). The training-only critic has its own limit:
    under a shared one, a large error of the critic would shrink the policy's step."""
    named = list(net.named_parameters())
    norm = torch.nn.utils.clip_grad_norm_([p for n, p in named if not n.startswith(PREFIX)], limit)
    critic = [p for n, p in named if n.startswith(PREFIX)]
    return norm + 0 * torch.nn.utils.clip_grad_norm_(critic, limit) if critic else norm


def group_norms(net, grads: bool = False) -> dict:
    """L2 norm of the weights (or gradients) of each top-level part of the network."""
    sq: dict = {}
    for name, p in net.named_parameters():
        t = p.grad if grads else p
        if t is None:
            continue
        g = name.split(".")[0]
        sq[g] = sq.get(g, 0.0) + t.detach().float().pow(2).sum()
    keys = list(sq)
    vals = torch.stack([sq[k] for k in keys]).sqrt().tolist() if keys else []
    return dict(zip(keys, vals))


def branch_scale(net, xt: dict, prev) -> dict:
    """Mean size of what each input branch adds to the trunk, on one minibatch: a memory whose
    output stays near zero next to the trunk is not being used."""
    sizes, hooks = {}, []
    for name in ("trunk", "crumb_out", "space_out", "map_out", "slot_out", "map_coarse_out", "slot_memo_out", "clock_out", "entv_out", "kind_out"):
        mod = getattr(net, name, None)
        if mod is not None:
            hooks.append(mod.register_forward_hook(lambda m, i, o, n=name: sizes.__setitem__(n, o.detach().abs().mean())))
    try:
        flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in xt.items()}
        net.encode(flat, prev.reshape(-1, prev.shape[-1]))
    finally:
        for h in hooks:
            h.remove()
    keys = list(sizes)
    return dict(zip(keys, torch.stack([sizes[k] for k in keys]).tolist())) if keys else {}


class Workers:
    def __init__(self, n: int, per: int, difficulty, weights, seed: int, map_dir: str, reward: dict | None = None, hard_share: float = 0.0, freedoom_share: float = 0.0, tracker_cfg: dict | None = None, practice: dict | None = None, combat=None, shm_obs: bool = True):
        self.n, self.per = n, per
        self.combat = combat
        self.practice = practice
        self.shm_obs, self.buffers = shm_obs, [None] * n  # doomai.shmobs: one shared observation block per worker
        self.tracker_cfg = tracker_cfg or {}
        self.reward, self.hard_share, self.freedoom_share = reward, hard_share, freedoom_share
        self.difficulty, self.weights, self.seed, self.map_dir = difficulty, weights, seed, map_dir
        self.ctx = mp.get_context("forkserver")
        self.ctx.set_forkserver_preload(["doomai.worker"])
        self.remotes, self.procs = [None] * n, [None] * n
        for i in range(n):
            self._start(i, seed + i)

    def _start(self, i: int, seed: int) -> None:
        parent, child = self.ctx.Pipe()
        p = self.ctx.Process(target=worker_main, args=(child, i, self.per, self.difficulty, self.weights, seed, self.map_dir, self.reward, self.hard_share, self.freedoom_share, self.tracker_cfg, self.practice, self.combat), daemon=True)
        p.start()
        child.close()
        self.remotes[i], self.procs[i] = parent, p

    def reset(self) -> list:
        for r in self.remotes:
            r.send(("reset", None))
        per_worker = [r.recv() for r in self.remotes]
        for i, obs in enumerate(per_worker):
            self._share(i, obs[0])
        return [o for obs in per_worker for o in obs]

    def _share(self, i: int, sample: dict) -> None:
        """From now on worker i writes its observations into a shared block (doomai.shmobs) shaped like sample."""
        if not self.shm_obs:
            return
        from doomai.shmobs import ObsBuffer, spec_of

        if self.buffers[i] is None:
            self.buffers[i] = ObsBuffer(spec_of(sample), self.per)
        self.remotes[i].send(("shm", (self.buffers[i].name, self.buffers[i].spec)))

    def step(self, actions: np.ndarray) -> tuple[list, int]:
        ids = list(range(self.n))
        self.send_step(ids, actions)
        return self.recv_step(ids)

    def send_step(self, ids: list[int], actions: np.ndarray) -> None:
        for k, i in enumerate(ids):
            self.remotes[i].send(("step", actions[k * self.per : (k + 1) * self.per]))

    def recv_step(self, ids: list[int]) -> tuple[list, int]:
        results, restarts = [], 0
        for i in ids:
            r = self.remotes[i]
            try:
                out = r.recv()
                if isinstance(out, tuple) and out and out[0] == "error":
                    raise RuntimeError(out[1])
                if isinstance(out, tuple) and out and out[0] == "shm":
                    _, slot, rows = out
                    out = [(self.buffers[i].read(slot, k) if row[0] is None else row[0],) + tuple(row[1:]) for k, row in enumerate(rows)]
            except (EOFError, RuntimeError, ConnectionError) as err:
                print(f"worker {i} died ({str(err).splitlines()[-1] if str(err) else 'EOF'}); restarting", flush=True)
                obs = self._restart(i)
                restarts += 1
                out = [(o, 0.0, True, None, None) for o in obs]
            results.extend(out)
        return results, restarts

    def _restart(self, i: int, attempts: int = 10) -> list:
        """Restart worker i until its reset returns one observation per env (a failed reset sends an error tuple)."""
        for attempt in range(attempts):
            self.procs[i].kill()
            self.remotes[i].close()
            self._start(i, self.seed + 1000 * (attempt + 1) + i + int(time.time()) % 1000)
            try:
                self.remotes[i].send(("reset", None))
                obs = self.remotes[i].recv()
            except (EOFError, ConnectionError, BrokenPipeError):
                obs = None
            if isinstance(obs, list) and len(obs) == self.per:
                self._share(i, obs[0])
                return obs
            print(f"worker {i} restart attempt {attempt + 1} failed; retrying in 5 s", flush=True)
            time.sleep(5)
        raise RuntimeError(f"worker {i} could not be restarted after {attempts} attempts")

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
        for b in self.buffers:
            if b is not None:
                b.close()


class RunningStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta**2 * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self) -> float:
        return math.sqrt(self.var) + 1e-8


class Decide:
    """One rollout decision for a batch of games: forward pass, sampled choice, its log-prob, value.

    At rollout batch sizes the eager forward is bound by kernel-launch overhead (about 4 ms for 28 games),
    so on CUDA each batch size is recorded once as a CUDA graph and replayed (about 0.5 ms). Replay runs
    the same kernels on the same weights (optimizer steps update them in place), so logits, values and
    GRU states match eager mode bit for bit; only the sampling noise comes from a different random draw.
    """

    def __init__(self, net: torch.nn.Module, graphs: bool):
        self.net, self.graphs, self.cache, self.pool = net, graphs, {}, None

    def _run(self, x, prev, h, allowed):
        logits, value, h_new = self.net(x, prev, h, allowed)
        choice = sample(logits)
        logp, _ = log_prob_entropy(logits, choice)
        return choice, logp, value, h_new

    def _capture(self, x, prev, h, allowed):
        static = ({k: v.clone() for k, v in x.items()}, prev.clone(), h.clone(), allowed.clone())
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up (also lets cudnn pick its kernels for this shape)
            for _ in range(3):
                self._run(*static)
        torch.cuda.current_stream().wait_stream(side)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self._run(*static)
        return static, out, graph

    def __call__(self, x, prev, h, allowed):
        """Returns (choice, logp, value, h_new); with graphs these are reused buffers, valid until the next call."""
        if not self.graphs:
            return self._run(x, prev, h, allowed)
        n = prev.shape[0]
        if n not in self.cache:
            try:
                self.cache[n] = self._capture(x, prev, h, allowed)
            except Exception as err:  # never let an optimisation stop a run
                print(f"CUDA graph capture failed ({type(err).__name__}: {err}); using eager mode", flush=True)
                self.graphs = False
                return self._run(x, prev, h, allowed)
        (sx, sprev, sh, sallowed), out, graph = self.cache[n]
        for k, v in x.items():
            sx[k].copy_(v)
        sprev.copy_(prev)
        sh.copy_(h)
        sallowed.copy_(allowed)
        graph.replay()
        return out


def load_optimizer(opt, state: dict) -> None:
    """opt.load_state_dict, keeping the optimizer's own fused setting and matching the state to it: the fused
    kernel needs each Adam moment laid out like its parameter (channels-last on the GPU) and the step counts on
    the GPU, and checkpoints may hold either."""
    fused = [g.get("fused") for g in opt.param_groups]
    opt.load_state_dict(state)
    for group, f in zip(opt.param_groups, fused):
        group["fused"] = f  # a checkpoint's settings would switch the fused kernel off (or on) again
        for p in group["params"]:
            st = opt.state.get(p, {})
            for k in ("exp_avg", "exp_avg_sq"):
                if k in st and st[k].stride() != p.stride():
                    st[k] = torch.empty_like(p).copy_(st[k])
            if f and "step" in st:
                st["step"] = st["step"].to(p.device, torch.float32)


def plain_state(net) -> dict:
    """The weights that play, in the usual (contiguous) memory layout, whatever layout training uses on the GPU."""
    return {k: v.contiguous() for k, v in playing_part(net.state_dict()).items()}


def save_atomic(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def gae(rewards, values, dones, last_value, gamma, lam):
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="dev")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--max-grad", type=float, default=0.5)
    p.add_argument("--tiers", type=int, nargs="+", default=[1, 2])
    p.add_argument("--tier-weights", type=float, nargs="+", default=None)
    p.add_argument("--start-difficulty", type=float, default=0.0)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--resume", default="")
    p.add_argument("--init", default="", help="start from these weights but fresh optimizer and counters")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--slots", action="store_true", help="enable the landmark slot memory read path")
    p.add_argument("--crumbs", action="store_true", help="breadcrumb memory input: how often the agent has been around here")
    p.add_argument("--map", action="store_true", help="level map memory input: 32x32 map built from rays and odometry")
    p.add_argument("--weapon", action="store_true", help="learned next-weapon action head")
    p.add_argument("--space", action="store_true", help="room-around-me input: nearest wall and mean distance in 8 directions")
    p.add_argument("--coarse-map", action="store_true", help="map-scale input: 32x32 coarse map at 256 units per cell with an explored-edge channel")
    p.add_argument("--memo", action="store_true", help="several remembered keys, locked doors and doors, forgotten once used")
    p.add_argument("--clock", action="store_true", help="decisions-since-start input")
    p.add_argument("--ent-vel", action="store_true", help="entity input with unclipped velocities (fast projectiles)")
    p.add_argument("--teleport", action="store_true", help="clear position memories when the rays show a teleport")
    p.add_argument("--true-pose", action="store_true", help="position memories use the game's true position instead of dead reckoning (not allowed in the competition)")
    p.add_argument("--enemy-kind", action="store_true", help="input with the exact kind of each visible enemy, from the game's true state (the normal input only says melee, hitscan or projectile)")
    p.add_argument("--entity-range", type=float, default=4.0, help="landmark distance cap for entities, in 1024-unit steps (1.0 before main10)")
    p.add_argument("--eval-every", type=int, default=200, help="score a snapshot on validation levels every N updates in the background (0 = off)")
    p.add_argument("--eval-procs", type=int, default=3)
    p.add_argument("--eval-per-tier", type=int, default=40, help="levels per tier in background validation (default 40)")
    p.add_argument("--shipped-score", type=float, default=0.0, help="validation score of the shipped agent, drawn as a reference line")
    p.add_argument("--subgoal", type=float, default=0.0, help="subgoal shaping scale per grid cell of progress (training only; 0 = off)")
    p.add_argument("--raise-at", type=float, default=0.6, help="raise a tier's difficulty when its rolling exit rate passes this")
    p.add_argument("--hard-share", type=float, default=0.0, help="share of practice levels generated at full difficulty")
    p.add_argument("--fire-mask", action="store_true", help="block ATTACK when no enemy is in view (action mask from observation fields)")
    p.add_argument("--freedoom-share", type=float, default=0.0, help="share of practice episodes on real Freedoom maps, Freedoom 2 MAP01-28 and Freedoom 1 (logged as tier 8)")
    p.add_argument("--freedoom-maps", default="", help="comma list of real maps practice may use (MAP01.. from Freedoom 2, E1M1.. from Freedoom 1); empty = all practice maps")
    p.add_argument("--mechanics-share", type=float, default=0.0, help="share of tier 2-4 practice levels with lifts, remote switches and gates, and teleporters")
    p.add_argument("--gauntlet-ammo", type=int, default=0, help="extra ammo pickups added to every tier 5-7 practice level (test levels unchanged)")
    p.add_argument("--weapon-mask", action="store_true", help="allow the next-weapon press only with the fist out and ammo in stock (action mask from vitals)")
    p.add_argument("--explore-first", action="store_true", help="curriculum: no enemies until a tier's layout is at full size with --explore-raise-at exits, then raise its combat level step by step")
    p.add_argument("--explore-raise-at", type=float, default=0.8, help="explore-first: raise a tier's layout difficulty (no enemies) when its exit rate passes this")
    p.add_argument("--combat-raise-at", type=float, default=0.75, help="explore-first: raise a tier's combat level when its exit rate passes this")
    p.add_argument("--combat-step", type=float, default=0.1, help="explore-first: combat level added per raise")
    p.add_argument("--combat-games", type=int, default=50, help="explore-first: games at a tier's current combat level needed before it changes")
    p.add_argument("--start-combat", type=float, nargs=TIER_COUNT, default=None, help="explore-first: per-tier combat levels to start from (also overrides a resumed checkpoint's)")
    p.add_argument("--arena-share", type=float, default=0.0, help="share of practice games in closed arenas won only by killing everything, with their own level that rises as they are cleared (logged as tier 16); 0 = off")
    p.add_argument("--fight-exit-share", type=float, default=0.0, help="share of gauntlet practice (tiers 5-7) where the exit pays in proportion to the enemies killed, in full from 75 percent of them (logged as tier 17); 0 = off")
    p.add_argument("--scatter-share", type=float, default=0.0, help="share of tier 2-7 practice levels in the second level style, scattered rooms with loops and varied looks (logged as tier 18, also played in background validation); 0 = off")
    p.add_argument("--auto-mix", action="store_true", help="cut a tier's practice weight to a quarter while its exit rate at full level is above 90 percent, until it falls below 85")
    p.add_argument("--exit-hint", type=float, default=0.0, help="real maps: reward per 64 units closer to an exit along the map (training only)")
    p.add_argument("--shot-hit", type=float, default=0.0, help="reward for a decision whose shots hurt an enemy (try 0.05; damage dealt already pays about as much)")
    p.add_argument("--shot-miss", type=float, default=0.0, help="penalty for a decision whose shots hurt nothing, as a positive number (try 0.02)")
    p.add_argument("--turn-flip", type=float, default=0.0, help="penalty for turning straight back the other way, as a positive number (try 0.02)")
    p.add_argument("--priv-critic", action="store_true", help="the value estimate also sees the true state (way to the next goal, enemies left, time used); training only, the policy never sees it and it is not saved with the playing weights (needs --subgoal)")
    p.add_argument("--near-exit", type=float, default=0.0, help="share of real-map practice games started near the exit (needs --exit-hint; logged as tier 10)")
    p.add_argument("--packs", action="store_true", help="also practise on the community map packs in doomai.realmaps (counts toward --freedoom-share, logged as tier 9)")
    p.add_argument("--real-skill-p", type=float, nargs=3, default=None, help="chance of skill 1, 2 and 3 on real maps in practice (default 0.1 0.2 0.7)")
    p.add_argument("--aim-mask", action="store_true", help="fire only when an enemy is near the crosshair (needs --fire-mask)")
    p.add_argument("--use-release", action="store_true", help="long USE cooldown only after pressing at a door; elsewhere just one decision to release (needed for exit switches)")
    p.add_argument("--pool-share", type=float, default=0.0, help="share of practice episodes on curated pool maps (doomai.pool, train split; logged as tiers 11-14, i.e. pool_t1..pool_t4); 0 = off")
    p.add_argument("--pool-tiers", type=int, nargs="+", default=None, help="only pool maps labelled with these tiers (default all)")
    p.add_argument("--pool-exit-hint", type=float, default=0.05, help="exit-hint shaping on pool maps: reward per 64 units closer to the exit")
    p.add_argument("--pool-manifest", default=None, help="pool manifest (default training/doomai/pool/manifest.json)")
    p.add_argument("--eval-pool", type=int, default=0, help="background validation also plays this many maps of the pool's val split (reported separately)")
    p.add_argument("--eval-freedoom", action="store_true", help="background validation also plays held-out Freedoom 2 MAP29, MAP30 and MAP32")
    p.add_argument("--no-tensorboard", action="store_true", help="write no TensorBoard files (the dashboard uses diag.jsonl)")
    p.add_argument("--no-cuda-graphs", action="store_true", help="run rollout decisions in eager mode (same results, slower)")
    p.add_argument("--lstm", action="store_true", help="LSTM memory instead of the GRU (config key rnn; needs a fresh start or an LSTM checkpoint)")
    p.add_argument("--pipe-obs", action="store_true", help="send observations through the worker pipes (pickled) instead of shared memory (same data, slower)")
    args = p.parse_args(argv)
    if args.rollout % args.chunk:
        p.error(f"--rollout ({args.rollout}) must be a multiple of --chunk ({args.chunk})")
    if min(args.shot_hit, args.shot_miss, args.turn_flip) < 0:
        p.error("--shot-hit, --shot-miss and --turn-flip take positive numbers")
    if not 0 <= args.scatter_share < 1:
        p.error("--scatter-share must be at least 0 and below 1: the other games are what raises each tier's difficulty")
    if args.priv_critic and args.subgoal <= 0:
        p.error("--priv-critic needs --subgoal above 0: both read the way to the next goal")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    shuffle_rng = np.random.default_rng(args.seed)  # minibatch order, so --seed makes CPU runs repeatable
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run_dir = REPO / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    if args.no_tensorboard:
        writer = NullWriter()  # the dashboard reads diag.jsonl and the log instead
    else:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(run_dir / "tb"))
        writer.add_custom_scalars(LAYOUT)
        writer.add_text("guide", GUIDE, 0)

    config = {"slots": args.slots, "hidden": 256, "fire_mask": args.fire_mask, "entity_range": args.entity_range, "crumbs": args.crumbs, "map": args.map,
              "weapon": args.weapon, "space": args.space, "use_release": args.use_release, "aim_mask": args.aim_mask,
              "coarse_map": args.coarse_map, "memo": args.memo, "clock": args.clock, "ent_vel": args.ent_vel, "teleport": args.teleport,
              "true_pose": args.true_pose, "enemy_kind": args.enemy_kind, "weapon_mask": args.weapon_mask, "rnn": "lstm" if args.lstm else "gru"}
    net = (TruthCriticNet if args.priv_critic else DoomNet).from_config(config).to(device)
    if device.type == "cuda":
        # Channels-last convolutions: cuDNN's tensor-core kernels use this layout, so it stops converting the
        # screen and map activations back and forth (about 10% of each update). Same weights and results;
        # saved weights are written in the usual layout (plain_state).
        net = net.to(memory_format=torch.channels_last)
    (run_dir / "config.json").write_text(json.dumps(config))

    def batch(observations: list) -> dict:
        arrays = stack(observations)
        aim = arrays.pop("aim_ok", None)
        if args.aim_mask and aim is not None:
            arrays["attack_ok"] = aim
        if not args.fire_mask:
            arrays.pop("attack_ok", None)
        if not args.weapon_mask:
            arrays.pop("weapon_ok", None)
        return to_tensors(arrays, device)
    fused = device.type == "cuda"  # the same Adam step in one kernel instead of a few hundred small ones
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5, fused=fused)
    update, total_steps = 0, 0
    difficulty = mp.Array("d", [args.start_difficulty] * TIER_COUNT, lock=False)
    weights = mp.Array("d", [0.0] * TIER_COUNT, lock=False)
    # Explore-first: per-tier combat level (0 = no enemies, 1 = normal); None keeps normal enemies everywhere.
    combat = mp.Array("d", [0.0] * TIER_COUNT, lock=False) if args.explore_first else None
    arena = mp.Array("d", [0.0], lock=False) if args.arena_share > 0 else None  # the practice arenas' level
    tw = args.tier_weights or [1.0] * len(args.tiers)
    for t, w in zip(args.tiers, tw):
        weights[t - 1] = w
    ret_norm = RunningStd()
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        switched = bool(ck.get("critic")) != args.priv_critic
        missing, unexpected = net.load_state_dict({**ck["model"], **(ck.get("critic") or {} if args.priv_critic else {})}, strict=not switched)
        if switched:  # --priv-critic is new to this run, or no longer wanted: everything else carries on
            if unexpected or any(not k.startswith(PREFIX) for k in missing):
                raise RuntimeError(f"--resume mismatch: missing {missing}, unexpected {unexpected}")
            carry_over(net, opt, ck, set(missing))
        else:
            load_optimizer(opt, ck["optimizer"])
        for group in opt.param_groups:
            group["lr"] = args.lr  # a resumed run uses the --lr given now, not the one saved
        update, total_steps = ck["update"], ck["steps"]
        for i, d in enumerate(widen_tiers(ck["difficulty"])):
            difficulty[i] = d
        if combat is not None:
            # New tiers start with no enemies and ramp up like the others.
            for i, c in enumerate(widen_tiers(ck.get("combat"), 0.0) or [0.0] * TIER_COUNT):
                combat[i] = c
        if arena is not None:
            arena[0] = ck.get("arena") or 0.0
        ret_norm.mean, ret_norm.var, ret_norm.count = ck["ret_norm"]
        print(f"resumed {args.resume} at update {update}, {total_steps} steps", flush=True)
        if len(ck["difficulty"]) == OLD_TIER_COUNT:
            print(f"  checkpoint from before the 7-tier split: its tier 4 is now tier 5; layout {list(difficulty[:])}"
                  + ("" if combat is None else f", combat {list(combat[:])}"), flush=True)
    elif args.init:
        state = torch.load(args.init, map_location=device, weights_only=False)
        old = {**state["model"], **(state.get("critic", {}) if args.priv_critic else {})} if "model" in state else state
        missing, unexpected = net.load_state_dict(old, strict=False)
        if unexpected or any(not k.startswith(NEW_BRANCH_PREFIXES) for k in missing):
            raise RuntimeError(f"--init mismatch: missing {missing}, unexpected {unexpected}")
        print(f"initialised from {args.init}; new parameters: {missing}", flush=True)
        if isinstance(state, dict) and "optimizer" in state:
            carry_over(net, opt, state, set(missing))
            ret_norm.mean, ret_norm.var, ret_norm.count = state["ret_norm"]
            for i, d in enumerate(widen_tiers(state.get("difficulty")) or []):
                difficulty[i] = d
            print("  kept the checkpoint's Adam moments, return scale and difficulty", flush=True)
    if combat is not None and args.start_combat is not None:
        for i, c in enumerate(args.start_combat):
            combat[i] = c
        print(f"combat levels set to {list(combat[:])}", flush=True)

    map_dir = str(run_dir / "levels")
    Path(map_dir).mkdir(parents=True, exist_ok=True)
    for stale in Path(map_dir).glob("*.wad"):
        stale.unlink(missing_ok=True)
    workers = Workers(args.workers, args.envs_per_worker, difficulty, weights, args.seed * 1000, map_dir,
                      reward=reward_options(args), hard_share=args.hard_share, freedoom_share=args.freedoom_share,
                      tracker_cfg=config,
                      practice={"mechanics_share": args.mechanics_share, "gauntlet_ammo": args.gauntlet_ammo,
                                "packs": args.packs, "real_skill_p": args.real_skill_p, "near_exit": args.near_exit,
                                "freedoom_maps": [m.strip().upper() for m in args.freedoom_maps.split(",") if m.strip()],
                                "fight_exit_share": args.fight_exit_share, "scatter_share": args.scatter_share, "truth": args.priv_critic,
                                **({"arena_share": args.arena_share, "arena_level": arena} if arena is not None else {}),
                                **({"pool_share": args.pool_share, "pool_tiers": args.pool_tiers, "pool_exit_hint": args.pool_exit_hint,
                                    "pool_manifest": args.pool_manifest} if args.pool_share > 0 else {})}, combat=combat, shm_obs=not args.pipe_obs)
    W, P = args.workers, args.envs_per_worker
    B, T, L = W * P, args.rollout, args.chunk
    n_chunks = T // L
    obs_all = workers.reset()
    # Per-env state carried across decisions and updates; env e lives on worker e // P.
    cur_obs = [obs_all[w * P : (w + 1) * P] for w in range(W)]
    h_state = net.initial_state(B, device)
    prev = np.zeros((B, 9), np.float32)
    cd = np.zeros(B, np.int64)
    ret_acc = np.zeros(B, np.float64)
    disc_ret = np.zeros(B, np.float64)
    # Rollout storage (T, B, ...): GPU buffers made on the first decision and overwritten every update.
    rb: dict = {"obs": {}, "h": torch.zeros(n_chunks, B, net.state_size, device=device)}
    decide = Decide(net, graphs=device.type == "cuda" and not args.no_cuda_graphs)
    rew_np = np.zeros((T, B), np.float32)
    done_np = np.zeros((T, B), np.float32)
    boot_np = np.zeros((T, B), np.float32)  # gamma * V(last observation) where the tick cap cut an episode

    tier_hist = {t: deque(maxlen=100) for t in STAT_TIERS}
    # Curriculum samples (start update, exit, combat) per generated tier; see settled_games.
    judged = [*args.tiers, *([ARENA_TIER] if arena is not None else [])]
    curr_hist = {t: deque(maxlen=5000) for t in judged}
    curr_since = {t: float(update) for t in judged}
    longest = {t: tier_wait(t, T) for t in judged}  # updates a tier's longest game can last
    recent = deque(maxlen=200)
    skipped, restarts_total = 0, 0
    start = time.time()
    deadline = start + args.hours * 3600

    ent_coef = float(ck.get("ent_coef", args.ent)) if args.resume else args.ent
    if args.init and not args.resume and isinstance(state, dict) and "ent_coef" in state:
        ent_coef = float(state["ent_coef"])
    base_mix, mastered = list(weights[:]), set()  # --auto-mix: the weights asked for, and the tiers cut down from them
    mix_seen = None
    evaluator = None

    def checkpoint() -> dict:
        return {
            "model": plain_state(net),
            "critic": critic_part(net.state_dict()),
            "optimizer": opt.state_dict(),
            "update": update,
            "steps": total_steps,
            "difficulty": list(difficulty[:]),
            "combat": None if combat is None else list(combat[:]),
            "arena": None if arena is None else arena[0],
            "ret_norm": (ret_norm.mean, ret_norm.var, ret_norm.count),
            "ent_coef": ent_coef,
            "args": vars(args),
        }

    while time.time() < deadline and (not args.max_updates or update < args.max_updates):
        mix_file = run_dir / "tier_weights.json"
        if mix_file.exists() and mix_file.stat().st_mtime != mix_seen:
            mix_seen = mix_file.stat().st_mtime
            try:
                mix = json.loads(mix_file.read_text())
                if len(mix["weights"]) != TIER_COUNT:
                    raise ValueError(f"weights needs {TIER_COUNT} numbers, one per tier, got {len(mix['weights'])}")
                for t, w in zip(range(1, TIER_COUNT + 1), mix["weights"]):
                    weights[t - 1] = float(w)
                base_mix = list(weights[:])
                if args.auto_mix:
                    weights[:] = auto_mix(base_mix, {}, mastered)
                print(f"update {update}: practice mix now {list(weights[:])} ({mix.get('reason', '')})", flush=True)
            except (json.JSONDecodeError, KeyError, OSError, ValueError) as e:
                print(f"update {update}: ignored tier_weights.json ({e})", flush=True)
        if (run_dir / "STOP").exists():
            print("STOP file found: saving and shutting down", flush=True)
            break
        t0 = time.time()
        net.eval()
        step_of = [0] * W  # decisions worker w has taken this rollout
        sent: list = [None] * W  # the actions worker w is executing

        def store(name: str, t_t, e_t, v: torch.Tensor, into: dict | None = None) -> None:
            into = rb if into is None else into
            if name not in into:
                into[name] = torch.empty((T, B, *v.shape[1:]), dtype=v.dtype, device=device)
            into[name][t_t, e_t] = v

        def act(ws: list[int]) -> None:
            """One decision for every env of the workers in ws (each may be at a different step t)."""
            envs = np.concatenate([np.arange(w * P, (w + 1) * P) for w in ws])
            ts = np.repeat([step_of[w] for w in ws], P)
            e_t, t_t = torch.from_numpy(envs).to(device), torch.from_numpy(ts).to(device)
            starts = ts % L == 0
            if starts.any():  # first decision of a training chunk: keep the GRU state it starts from
                s_env = torch.from_numpy(envs[starts]).to(device)
                rb["h"][torch.from_numpy(ts[starts] // L).to(device), s_env] = h_state[s_env]
            x = batch([o for w in ws for o in cur_obs[w]])
            prev_t = torch.from_numpy(prev[envs]).to(device)
            allowed = torch.from_numpy((cd[envs] == 0).astype(np.float32)).to(device)
            choice, logp, value, h_new = decide(x, prev_t, h_state[e_t], allowed)
            h_state[e_t] = h_new
            actions = decode_action(choice.cpu().numpy())
            workers.send_step(ws, actions)
            for k, w in enumerate(ws):
                sent[w] = actions[k * P : (k + 1) * P]
            for key, v in x.items():
                store(key, t_t, e_t, v, rb["obs"])
            for name, v in (("prev", prev_t), ("allowed", allowed), ("choice", choice), ("logp", logp), ("value", value)):
                store(name, t_t, e_t, v)

        def collect(w: int) -> int:
            results, restarts = workers.recv_step([w])
            lo, hi, t = w * P, (w + 1) * P, step_of[w]
            rewards = np.array([r[1] for r in results], np.float32)
            dones = np.array([r[2] for r in results], np.float32)
            for i, r in enumerate(results):
                if r[3] is not None:
                    st = r[3]
                    st["return"] = ret_acc[lo + i] + rewards[i]
                    tier_hist[st["tier"]].append(st)
                    recent.append(st)
                    if st["tier"] in curr_hist:  # ended after t + 1 of this rollout's T decisions
                        if 1.25 * st.get("cap", 0) / T > longest[st["tier"]]:  # cap is in decisions
                            longest[st["tier"]] = 1.25 * st["cap"] / T
                            print(f"tier {st['tier']}: a {st['cap']:.0f}-decision game; settled wait now {longest[st['tier']]:.1f} updates", flush=True)
                        curr_hist[st["tier"]].append({"start": update + (t + 1 - st["steps"]) / T, "exit": st["exit"],
                                                      "combat": st.get("combat", 1.0)})
            ret_acc[lo:hi] = (ret_acc[lo:hi] + rewards) * (1.0 - dones)
            disc_ret[lo:hi] = disc_ret[lo:hi] * args.gamma + rewards
            ret_norm.update(disc_ret[lo:hi])
            disc_ret[lo:hi] *= 1.0 - dones
            rew_np[t, lo:hi] = rewards
            done_np[t, lo:hi] = dones
            actions = sent[w]
            rays = np.stack([o["rays"] for o in cur_obs[w]]) if args.use_release else None
            cd_next = next_use_cooldown(cd[lo:hi], actions[:, 7] == 1, rays, args.use_release)
            # A tick-cap cut is not a real end: bootstrap from the value of the observation it cut off,
            # using the GRU state, previous action and USE mask that observation would have been decided with.
            boot_np[t, lo:hi] = 0.0
            cut = np.array([i for i, r in enumerate(results) if r[4] is not None], np.int64)
            if cut.size:
                e = torch.from_numpy(lo + cut).to(device)
                _, v_fin, _ = net(batch([results[i][4] for i in cut]), torch.from_numpy(actions[cut].astype(np.float32)).to(device),
                                  h_state[e], torch.from_numpy((cd_next[cut] == 0).astype(np.float32)).to(device))
                boot_np[t, lo + cut] = args.gamma * v_fin.float().cpu().numpy()
            cd[lo:hi] = np.where(dones > 0, 0, cd_next)
            prev[lo:hi] = actions.astype(np.float32) * (1.0 - dones)[:, None]
            if dones.any():
                h_state[lo:hi] *= torch.from_numpy(1.0 - dones).to(device).unsqueeze(-1)
            cur_obs[w] = [r[0] for r in results]
            step_of[w] = t + 1
            return restarts

        # Asynchronous rollout: whenever any workers have replied, batch all of them into one forward pass
        # and send their next actions at once, so no worker waits for a slower one between decisions.
        # Every env still takes exactly T decisions with the same frozen policy, as in a lockstep rollout.
        with torch.no_grad():
            ready, flying = list(range(W)), {}
            while ready or flying:
                if ready:
                    act(ready)
                    for w in ready:
                        flying[workers.remotes[w]] = w
                    ready = []
                for conn in wait(list(flying)):
                    w = flying.pop(conn)
                    restarts_total += collect(w)
                    if step_of[w] < T:
                        ready.append(w)
            x = batch([o for w in range(W) for o in cur_obs[w]])
            allowed = torch.from_numpy((cd == 0).astype(np.float32)).to(device)
            _, last_value, _ = net(x, torch.from_numpy(prev).to(device), h_state, allowed)

        h_chunks = rb["h"]
        rewards = torch.from_numpy(rew_np).to(device) / ret_norm.std + torch.from_numpy(boot_np).to(device)
        values = rb["value"]
        dones = torch.from_numpy(done_np).to(device)
        adv, returns = gae(rewards, values, dones, last_value, args.gamma, args.lam)
        rollout_time = time.time() - t0

        obs_b = rb["obs"]
        prev_b, allowed_b = rb["prev"], rb["allowed"]
        choice_b, logp_b = rb["choice"], rb["logp"]
        net.train()
        seqs = [(c, b) for c in range(n_chunks) for b in range(B)]
        mb_size = max(1, len(seqs) // args.minibatches)
        stats = {k: [] for k in ("pg", "vf", "ent", "kl", "clipfrac", "grad")}
        bad_update = False
        before = {"model": copy.deepcopy(net.state_dict()), "optimizer": copy.deepcopy(opt.state_dict())}
        for _ in range(args.epochs):
            order = shuffle_rng.permutation(len(seqs))
            for m in range(0, len(seqs), mb_size):
                idx = order[m : m + mb_size]
                cs = torch.tensor([seqs[i][0] for i in idx], device=device)
                bs = torch.tensor([seqs[i][1] for i in idx], device=device)
                t_idx = (cs[None, :] * L + torch.arange(L, device=device)[:, None])
                b_idx = bs[None, :].expand(L, -1)
                xt = {key: v[t_idx, b_idx] for key, v in obs_b.items()}
                logits, val = net.forward_sequence(xt, prev_b[t_idx, b_idx], h_chunks[cs, bs], allowed_b[t_idx, b_idx], dones[t_idx, b_idx])
                flat_choice = choice_b[t_idx, b_idx].reshape(-1, choice_b.shape[-1])
                lp, ent = log_prob_entropy(logits, flat_choice)
                a = adv[t_idx, b_idx].reshape(-1)
                ret = returns[t_idx, b_idx].reshape(-1)
                old = logp_b[t_idx, b_idx].reshape(-1)
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = torch.exp(lp - old)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vf = 0.5 * (val - ret).pow(2).mean()
                if args.priv_critic:  # val trains only the critic; the network's own value learns as it always did
                    vf = vf + 0.5 * (net.own_value - ret).pow(2).mean()
                loss = pg + args.vf * vf - ent_coef * ent.mean()
                if not torch.isfinite(loss):
                    bad_update = True
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if m + mb_size >= len(seqs):
                    with torch.no_grad():
                        diag_grads = group_norms(net, grads=True)
                        diag_heads = [(-(torch.log_softmax(part, -1).exp() * torch.log_softmax(part, -1)).sum(-1)).mean() for part in split_logits(logits)]
                        diag_heads = torch.stack(diag_heads).tolist()
                        diag_batch = (xt, prev_b[t_idx, b_idx])
                grad = clip_gradients(net, args.max_grad)
                if not torch.isfinite(grad):
                    bad_update = True
                    opt.zero_grad(set_to_none=True)
                    break
                opt.step()
                with torch.no_grad():
                    stats["pg"].append(pg.item())
                    stats["vf"].append(vf.item())
                    stats["ent"].append(ent.mean().item())
                    stats["kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
                    stats["grad"].append(grad.item())
            if bad_update:
                break
        if bad_update:
            skipped += 1
            print(f"update {update}: non-finite loss or gradient, update skipped ({skipped} so far)", flush=True)
            net.load_state_dict(before["model"])
            load_optimizer(opt, before["optimizer"])
            writer.add_scalar("health/skipped_updates", skipped, update)
            continue

        update += 1
        total_steps += T * B
        if update % DIAG_EVERY == 0:
            with torch.no_grad():
                choice_np = choice_b.reshape(-1, choice_b.shape[-1]).cpu().numpy()
                diag = {
                    "update": update, "time": time.time(), "lr": opt.param_groups[0]["lr"], "ent_coef": ent_coef,
                    "ppo": {k: float(np.mean(v)) for k, v in stats.items() if v}, "ev": None,
                    "adv_raw_std": float(adv.std()), "ret_std": float(ret_norm.std),
                    "tick_cap_cuts": int(np.count_nonzero(boot_np)),
                    "head_entropy": dict(zip([n for n, _ in HEADS], diag_heads)),
                    "action_share": {n: np.bincount(choice_np[:, i], minlength=k).tolist() for i, (n, k) in enumerate(HEADS)},
                    "grad_norm": diag_grads, "weight_norm": group_norms(net),
                    "branch_scale": branch_scale(net, *diag_batch),
                    "difficulty": list(difficulty[:]), "combat": None if combat is None else list(combat[:]), "tier_weights": list(weights[:]),
                    "arena": None if arena is None else arena[0],
                    "tiers": {str(t): tier_summary(list(tier_hist[t])) for t in tier_hist if tier_hist[t]},
                }
                for n, c in diag["action_share"].items():
                    tot = max(1, sum(c))
                    diag["action_share"][n] = [round(x / tot, 4) for x in c]
        for tier in args.tiers:
            hist = tier_hist[tier]
            if combat is not None:
                # Explore-first: grow the layout with no enemies at the strict bar, then add combat.
                games = settled_games(curr_hist[tier], curr_since[tier], update, longest[tier])
                change = explore_first_step(games, tier - 1, difficulty, combat, args.explore_raise_at,
                                            args.combat_raise_at, args.combat_step, args.combat_games)
                if change:
                    hist.clear()
                    curr_hist[tier].clear()
                    curr_since[tier] = float(update)
                    print(f"update {update}: tier {tier} {change}", flush=True)
                continue
            if len(hist) >= 30:
                rate = float(np.mean([s["exit"] for s in hist]))
                if rate > args.raise_at and difficulty[tier - 1] < 1.0:
                    difficulty[tier - 1] = min(1.0, difficulty[tier - 1] + 0.1)
                    hist.clear()
                elif rate < 0.15 and difficulty[tier - 1] > 0.0:
                    difficulty[tier - 1] = max(0.0, difficulty[tier - 1] - 0.05)
                    hist.clear()

        settled = lambda t: settled_games(curr_hist[t], curr_since[t], update, longest[t])  # noqa: E731
        if arena is not None:
            level = arena_step(settled(ARENA_TIER), arena[0])
            if level != arena[0]:
                print(f"update {update}: arenas level {arena[0]:g} -> {level:g}", flush=True)
                arena[0] = level
                tier_hist[ARENA_TIER].clear()
                curr_hist[ARENA_TIER].clear()
                curr_since[ARENA_TIER] = float(update)
        if args.auto_mix:
            full = [t for t in args.tiers if difficulty[t - 1] >= 1.0 and (combat is None or combat[t - 1] >= 1.0)]
            rates = {t: float(np.mean([s["exit"] for s in g])) for t in full if len(g := settled(t)) >= 100}
            known = set(mastered)
            weights[:] = auto_mix(base_mix, rates, mastered)
            if mastered != known:
                print(f"update {update}: mastered tiers {sorted(mastered)}, practice mix now {[round(x, 3) for x in weights[:]]}", flush=True)

        elapsed = time.time() - start
        sps = T * B / (time.time() - t0)
        with torch.no_grad():
            var_ret = returns.var()
            ev = float(1 - (returns - values).var() / var_ret) if var_ret > 0 else 0.0
        w = writer
        w.add_scalar("perf/decisions_per_s", sps, update)
        w.add_scalar("perf/rollout_share", rollout_time / (time.time() - t0), update)
        w.add_scalar("perf/total_decisions", total_steps, update)
        for k, v in stats.items():
            if v:
                w.add_scalar(f"ppo/{k}", float(np.mean(v)), update)
        w.add_scalar("ppo/explained_variance", ev, update)
        if update % DIAG_EVERY == 0:
            diag["ev"] = ev
            with open(run_dir / "diag.jsonl", "a") as f:
                f.write(json.dumps(diag) + "\n")
            for n, v in diag["head_entropy"].items():
                w.add_scalar(f"heads/entropy_{n}", v, update)
            for n, c in diag["action_share"].items():
                for k, v in enumerate(c):
                    w.add_scalar(f"actions/{n}_{k}", v, update)
            for n, v in diag["grad_norm"].items():
                w.add_scalar(f"grad_norm/{n}", v, update)
            for n, v in diag["branch_scale"].items():
                w.add_scalar(f"branch_scale/{n}", v, update)
        w.add_scalar("ppo/entropy_coef", ent_coef, update)
        w.add_scalar("ref/kl_low", KL_BAND[0], update)
        w.add_scalar("ref/kl_high", KL_BAND[1], update)
        w.add_scalar("ref/ev_low", 0.5, update)
        w.add_scalar("ppo/return_std", ret_norm.std, update)
        w.add_scalar("health/worker_restarts", restarts_total, update)
        for tier in STAT_TIERS:
            hist = list(tier_hist[tier])
            if tier <= TIER_COUNT and weights[tier - 1] > 0:
                w.add_scalar(f"curriculum/difficulty_t{tier}", difficulty[tier - 1], update)
                if combat is not None:
                    w.add_scalar(f"curriculum/combat_t{tier}", combat[tier - 1], update)
            if hist and update % 5 == 0:
                summary = tier_summary(hist)
                label = tier_label(tier)
                for key, v in tier_scalars(summary).items():
                    w.add_scalar(f"{label}/{key}", v, update)
                for key, v in summary["terms"].items():
                    w.add_scalar(f"terms_t{tier}/{key}", v, update)
                w.add_scalar(f"{label}/time_used", float(np.mean([s["steps"] / max(1.0, s.get("cap", s["steps"])) for s in hist])), update)
        if recent:
            for key in recent[-1]["terms"]:
                w.add_scalar(f"reward_terms/{key}", float(np.mean([s["terms"].get(key, 0.0) for s in recent])), update)

        if update % 5 == 0 or update == 1:
            line = " ".join(status_part(t, tier_hist[t], difficulty, combat) for t in STAT_TIERS if tier_hist[t])
            print(
                f"[{elapsed/60:6.1f} min] update {update} steps {total_steps} {sps:5.0f}/s "
                f"kl {np.mean(stats['kl']):.4f} clip {np.mean(stats['clipfrac']):.2f} ent {np.mean(stats['ent']):.2f} ev {ev:.2f} | {line}",
                flush=True,
            )
        if update % args.save_every == 0:
            save_atomic(checkpoint(), run_dir / "latest.pt")
            if update % (args.save_every * 10) == 0:
                save_atomic(plain_state(net), run_dir / f"model_u{update}.pt")
        if args.eval_every and update % args.eval_every == 0 and evaluator is None:
            snap = run_dir / f"model_u{update}.pt"
            if not snap.exists():
                save_atomic(plain_state(net), snap)
            out = run_dir / f"eval_u{update}.json"
            evaluator = (update, out, subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "doomai.evaluate", "--weights", str(snap), "--split", "val",
                 "--per-tier", str(args.eval_per_tier), "--procs", str(args.eval_procs), "--out", str(out)]
                + (["--freedoom-maps", "29", "32"] if args.eval_freedoom else [])
                + (["--scatter", str(args.eval_per_tier)] if args.scatter_share else [])
                + (["--pool", str(args.eval_pool)] + (["--pool-manifest", args.pool_manifest] if args.pool_manifest else []) if args.eval_pool else []),
                cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO / "training")),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        if evaluator is not None and evaluator[2].poll() is not None:
            ev_update, ev_out, _ = evaluator
            evaluator = None
            if ev_out.exists():
                summary = json.loads(ev_out.read_text())["summary"]
                w.add_scalar("eval/score", summary["score"], ev_update)
                if args.shipped_score:
                    w.add_scalar("ref/shipped_score", args.shipped_score, ev_update)
                for tier in range(1, TIER_COUNT + 1):
                    if f"tier{tier}" in summary:
                        w.add_scalar(f"eval/tier{tier}_exit", summary[f"tier{tier}"]["exit"], ev_update)
                if "freedoom2" in summary:
                    for key in ("exit", "dead", "kills", "sectors", "doors_opened"):
                        w.add_scalar(f"eval/freedoom_{key}", summary["freedoom2"][key], ev_update)
                for key in [k for k in summary if k.startswith("pool") or k == "scatter"]:
                    w.add_scalar(f"eval/{key}_exit", summary[key]["exit"], ev_update)
                print(f"validation score at update {ev_update}: {summary['score']} (+-{summary['score_noise']})", flush=True)

    save_atomic(checkpoint(), run_dir / "latest.pt")
    save_atomic(plain_state(net), run_dir / "model.pt")
    workers.close()
    writer.close()
    print(f"done: {update} updates, {total_steps} decisions in {(time.time()-start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
