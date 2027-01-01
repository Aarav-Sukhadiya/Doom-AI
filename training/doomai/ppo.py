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
from doomai.worker import FREEDOOM_TIER, NEAR_TIER, PACK_TIER, POOL_TIER_BASE, REAL_KINDS, SCATTER_TIER, TERRAIN_TIER, TIER_COUNT, worker_main  # noqa: E402

# Parameter-name prefixes of input branches that --init may add to an older checkpoint (zero-initialised).
NEW_BRANCH_PREFIXES = ("slot_", "crumb_", "map_", "weapon.", "space_", "clock_", "entv_", "kind_", "switch_", "critic_")

# Stats tags: generated tiers 1-7, Freedoom 8, community packs 9, real maps started near the exit 10, and the
# curated pool 11-14 (POOL_TIER_BASE + the official category, 1-4, each pool map was labelled with) and
# scattered-rooms levels 18, the same with stairs, ledges, lifts and gates 19.
POOL_CATEGORIES = 4
STAT_TIERS = list(range(1, NEAR_TIER + 1)) + [POOL_TIER_BASE + t for t in range(1, POOL_CATEGORIES + 1)] + [SCATTER_TIER, TERRAIN_TIER]
KIND_TIERS = {"maps": (FREEDOOM_TIER, PACK_TIER), "pool": tuple(POOL_TIER_BASE + t for t in range(1, POOL_CATEGORIES + 1)), "near": (NEAR_TIER,)}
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
    if t == TERRAIN_TIER:
        return f"terrain:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"
    if t == SCATTER_TIER:
        return f"scatter:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"
    return f"pool{t - POOL_TIER_BASE}:exit={mean('exit'):.2f}/dead={mean('dead'):.2f}"


def reward_options(args) -> dict:
    """The reward terms the flags change (doomai.envs.shaped.REWARD); the penalties are given as positive numbers."""
    out = {"subgoal": args.subgoal, "exit_hint": args.exit_hint}
    extra = {"shot_hit": args.shot_hit, "shot_miss": -args.shot_miss, "turn_flip": -args.turn_flip, "switch_face": args.switch_reward, "switch_press": args.switch_reward, "timeout": -args.timeout_penalty}
    if args.hint_switches:
        out["hint_switches"] = 1.0
    if args.map_reward:
        out.update(new_seen=args.map_reward, new_cell=0.0)
    return {**out, **{k: v for k, v in extra.items() if v}}


DIAG_EVERY = 10  # updates between rows of runs/<run>/diag.jsonl


def tier_summary(hist: list) -> dict:
    """Means of every per-game number for one tier, plus how games ended and the reward terms."""
    out = {"games": float(len(hist))}
    keys = {k for s in hist for k, v in s.items() if isinstance(v, (int, float)) and k != "tier"}
    for k in sorted(keys):
        vals = [s[k] for s in hist if k in s]
        out[k] = float(np.mean(vals))
    out_of_time = lambda s: not s["exit"] and not s["dead"]  # noqa: E731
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


def settled_games(games, since: float, now: float, longest: float, window: int = 100) -> list:
    """The curriculum's sample for one tier: the latest `window` games (by start) that started at or after update
    `since` and before `now - longest` (that tier's longest game, see tier_wait). Every game started in that span has
    ended by `now`, so quick exits cannot
    crowd out timeouts, which only end at the tick cap. Judging the first games to finish instead read tier 1 as
    1.00 exits two updates after a resume while it sat at 0.86 (2026-12-17-lstm-lr5e-4-short, update 335). Times are in updates."""
    done = sorted((s for s in games if since <= s["start"] <= now - longest), key=lambda s: s["start"])
    return done[-window:]


def tier_wait(tier: int, T: int, headroom: float = 1.25) -> float:
    """Updates a generated tier's longest game can last: its measured longest tick cap plus headroom, 4 tics per
    decision, T decisions per update. Tier 1 waits about 5 updates instead of the 21 the longest level of any tier
    needs; the trainer raises the figure if a longer game turns up."""
    return min(MAX_EPISODE_TICKS, headroom * TIER_MAX_TICKS.get(tier, MAX_EPISODE_TICKS)) / 4 / T


def sync_step(hist, i: int, difficulty, combat, raise_at: float, step: float, games: int) -> str | None:
    """--real-ramp: a kind of real map has one level (pass the same array twice). Up by `step` past
    raise_at exits, down by 0.05 below 15%, judged on `games` games at the current level: games
    already running when it rose finish later at the old, easier one. Changes both in place."""
    level = combat[i]
    current = [s for s in hist if abs(s.get("combat", 1.0) - level) < 1e-6]
    if len(current) < games:
        return None
    rate = float(np.mean([s["exit"] for s in current]))
    if rate > raise_at and level < 1.0:
        level = min(1.0, round(level + step, 2))
    elif rate < 0.15 and level > 0.0:
        level = max(0.0, round(level - 0.05, 2))
    else:
        return None
    difficulty[i] = combat[i] = level
    return f"layout and combat -> {level:g} (exit {rate:.2f})"


FEW = 0.2  # the enemy level a tier keeps while it grows


def on_ramp(size: float, enemies: float) -> tuple[float, float]:
    """The nearest place on a tier's way up, for levels from flags or an older checkpoint: below full size there are few enemies."""
    return (size, enemies) if size >= 1.0 else (size, min(FEW, size))


def ramp_step(hist, i: int, difficulty, combat, raise_at: float, step: float, games: int) -> str | None:
    """--ramp: tier i + 1 grows to full size with few enemies, and only then gets the rest of them. Up by `step` past raise_at exits,
    down by 0.05 the same way below 15%, judged on `games` games built at the current levels. Changes both levels in place."""
    size, enemies = difficulty[i], combat[i]
    current = [s for s in hist if abs(s["size"] - size) < 0.01 and abs(s["combat"] - enemies) < 0.01]  # the workers report two decimals
    if len(current) < games:
        return None
    rate = float(np.mean([s["exit"] for s in current]))
    if rate > raise_at and size < 1.0:
        size, enemies = on_ramp(min(1.0, round(size + step, 2)), FEW)
    elif rate > raise_at and enemies < 1.0:
        enemies = min(1.0, round(enemies + step, 2))
    elif rate < 0.15 and size >= 1.0 and enemies > FEW:
        enemies = max(FEW, round(enemies - 0.05, 2))
    elif rate < 0.15 and size > 0.0:
        size = max(0.0, round(size - 0.05, 2))
        enemies = min(enemies, FEW, size)  # never more than it had
    else:
        return None
    difficulty[i], combat[i] = size, enemies
    return f"size -> {size:g}, enemies -> {enemies:g} (exit {rate:.2f})"


def open_tiers(tiers: list, difficulty, unlock_at: float, first: int = 1, already=()) -> list:
    """--ramp: the tiers in practice. The `first` easiest are open from the start; another opens when every tier before it has reached
    size `unlock_at`. One that has grown, or is in `already`, stays open when an earlier tier slips back."""
    tiers = sorted(tiers)
    return [t for n, t in enumerate(tiers) if n < first or t in already or difficulty[t - 1] > 0.0
            or all(difficulty[b - 1] >= unlock_at for b in tiers[:n])]


# --ramp: practice weights of tiers 1-7 at the start and once every tier is at full level.
RAMP_FIRST = (0.35, 0.25, 0.15, 0.10, 0.06, 0.05, 0.04)
RAMP_LAST = (0.05, 0.07, 0.10, 0.14, 0.22, 0.22, 0.20)
RAMP_REAL = (0.2, 0.8)  # progress at which real maps first appear, and at which all of them are in at their full share


def ramp_progress(tiers: list, difficulty, combat) -> float:
    """How far practice has come, 0 to 1: the mean level of the practised tiers, half for size and half for enemies."""
    return float(np.mean([(difficulty[t - 1] + combat[t - 1]) / 2 for t in tiers]))


def ramp_mix(tiers: list, progress: float) -> list:
    """Practice weights that move from the easy tiers to the hard ones; tiers not practised get 0."""
    return [(1 - progress) * a + progress * b if t in tiers else 0.0 for t, (a, b) in enumerate(zip(RAMP_FIRST, RAMP_LAST), 1)]


def ramp_real(progress: float, opened=(), after: int = 0) -> float:
    """The share of the real maps' final share (and of the maps themselves) in practice at this progress; none before tier `after` is open."""
    if after and after not in opened:
        return 0.0
    return min(1.0, max(0.0, (progress - RAMP_REAL[0]) / (RAMP_REAL[1] - RAMP_REAL[0])))


MASTERED_AT, FORGOTTEN_AT, MASTERED_SHARE = 0.90, 0.85, 0.25


def auto_mix(base: list, rates: dict, mastered: set) -> list:
    """Practice weights that keep a mastered tier at a quarter of its base weight. `rates` holds the exit rates of the
    tiers with enough games at full level; a tier joins `mastered` (changed in place) above MASTERED_AT and leaves
    it below FORGOTTEN_AT. 2026-12-13-gru-size-then-enemies spent 54% of its late practice on tiers it won 91-98% of the time."""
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
    for name in ("trunk", "crumb_out", "space_out", "map_out", "slot_out", "map_coarse_out", "slot_memo_out", "clock_out", "entv_out", "kind_out", "switch_out"):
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
    def __init__(self, n: int, per: int, difficulty, weights, seed: int, map_dir: str, reward: dict | None = None, freedoom_share: float = 0.0, tracker_cfg: dict | None = None, practice: dict | None = None, combat=None):
        self.n, self.per = n, per
        self.combat = combat
        self.practice = practice
        self.buffers = [None] * n  # doomai.shmobs: one shared observation block per worker
        self.tracker_cfg = tracker_cfg or {}
        self.reward, self.freedoom_share = reward, freedoom_share
        self.difficulty, self.weights, self.seed, self.map_dir = difficulty, weights, seed, map_dir
        self.ctx = mp.get_context("forkserver")
        self.ctx.set_forkserver_preload(["doomai.worker"])
        self.remotes, self.procs = [None] * n, [None] * n
        for i in range(n):
            self._start(i, seed + i)

    def _start(self, i: int, seed: int) -> None:
        parent, child = self.ctx.Pipe()
        p = self.ctx.Process(target=worker_main, args=(child, i, self.per, self.difficulty, self.weights, seed, self.map_dir, self.reward, self.freedoom_share, self.tracker_cfg, self.practice, self.combat), daemon=True)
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
    p.add_argument("--true-pose", action="store_true", help="position memories use the game's true position instead of dead reckoning (not allowed in the competition)")
    p.add_argument("--enemy-kind", action="store_true", help="input with the exact kind of each visible enemy, from the game's true state (the normal input only says melee, hitscan or projectile)")
    p.add_argument("--switches", action="store_true", help="input with the switches in line of sight, from the map file: where they are, whether USE would work them now, whether they end the level (the normal input shows a switch as a wall)")
    p.add_argument("--entity-range", type=float, default=4.0, help="landmark distance cap for entities, in 1024-unit steps (1.0 before main10)")
    p.add_argument("--eval-every", type=int, default=200, help="score a snapshot on validation levels every N updates in the background (0 = off)")
    p.add_argument("--eval-procs", type=int, default=3)
    p.add_argument("--eval-per-tier", type=int, default=40, help="levels per tier in background validation (default 40)")
    p.add_argument("--subgoal", type=float, default=0.0, help="subgoal shaping scale per grid cell of progress (training only; 0 = off)")
    p.add_argument("--fire-mask", action="store_true", help="block ATTACK when no enemy is in view (action mask from observation fields)")
    p.add_argument("--freedoom-share", type=float, default=0.0, help="share of practice episodes on real Freedoom maps, Freedoom 2 MAP01-28 and Freedoom 1 (logged as tier 8)")
    p.add_argument("--freedoom-maps", default="", help="comma list of real maps practice may use (MAP01.. from Freedoom 2, E1M1.. from Freedoom 1); empty = all practice maps")
    p.add_argument("--gauntlet-ammo", type=int, default=0, help="extra ammo pickups added to every tier 5-7 practice level (test levels unchanged)")
    p.add_argument("--weapon-mask", action="store_true", help="allow the next-weapon press only with the fist out and ammo in stock (action mask from vitals)")
    p.add_argument("--combat-raise-at", type=float, default=0.75, help="--ramp: raise a tier's level when its exit rate passes this")
    p.add_argument("--combat-step", type=float, default=0.1, help="--ramp: added to a tier's size, then to its enemies, per raise")
    p.add_argument("--unlock-at", type=float, default=1.0, help="--ramp: a tier joins practice once every tier before it has reached this size (0 = all from the start)")
    p.add_argument("--open-first", type=int, default=1, help="--ramp: this many of the easiest tiers are in practice from the start")
    p.add_argument("--real-after-tier", type=int, default=0, help="--ramp: no real maps of any kind in practice before this tier is open (0 = only progress decides)")
    p.add_argument("--combat-games", type=int, default=50, help="--ramp: games at a tier's current level needed before it changes")
    p.add_argument("--start-combat", type=float, nargs=TIER_COUNT, default=None, help="--ramp: per-tier enemy levels to start from (also overrides a resumed checkpoint's); tiers below full size keep few enemies whatever is given")
    p.add_argument("--scatter-share", type=float, default=0.0, help="share of tier 2-7 practice levels in the second level style, scattered rooms with loops and varied looks (logged as tier 18, also played in background validation); 0 = off")
    p.add_argument("--ramp", action="store_true", help="the curriculum: each tier starts small and without enemies, grows to full size with few of them and then gets the rest, by --combat-step past --combat-raise-at exits, and opens once those before it are at full size (--unlock-at, --open-first). Practice moves from the easy tiers to the hard ones as those levels rise; real maps (--freedoom-share, --packs, --pool-share) join from progress 0.2 (and not before --real-after-tier), easiest first, and reach their full share at 0.8. Without it levels stay at --start-difficulty with normal enemies, all tiers equally often")
    p.add_argument("--auto-mix", action="store_true", help="cut a tier's practice weight to a quarter while its exit rate at full level is above 90 percent, until it falls below 85")
    p.add_argument("--exit-hint", type=float, default=0.0, help="real maps: reward per 64 units closer to an exit along the map (training only)")
    p.add_argument("--shot-hit", type=float, default=0.0, help="reward for a decision whose shots hurt an enemy (try 0.05; damage dealt already pays about as much)")
    p.add_argument("--shot-miss", type=float, default=0.0, help="penalty for a decision whose shots hurt nothing, as a positive number (try 0.02)")
    p.add_argument("--turn-flip", type=float, default=0.0, help="penalty for turning straight back the other way, as a positive number (try 0.02)")
    p.add_argument("--switch-reward", type=float, default=0.0, help="reward for walking up to the exit switch and facing it, taken back on turning away, and the same again for pressing it (try 1.0)")
    p.add_argument("--map-reward", type=float, default=0.0, help="reward for each 64-unit square of floor seen for the first time, in place of the one for each square stepped on (try 0.02): new rooms pay by their size, known ones nothing")
    p.add_argument("--timeout-penalty", type=float, default=0.0, help="cost of running out of time, which then counts as a real end of the game (try 6; dying costs 12). 0 = free: the learner adds the value it expected from there on")
    p.add_argument("--priv-critic", action="store_true", help="the value estimate also sees the true state (way to the next goal, enemies left, time used); training only, the policy never sees it and it is not saved with the playing weights (needs --subgoal)")
    p.add_argument("--near-exit", type=float, default=0.0, help="share of real-map practice games started near the exit (needs --exit-hint; logged as tier 10)")
    p.add_argument("--real-ramp", action="store_true", help="real maps start without monsters, and starts near the exit really near it; one level per kind (whole maps, pool, near the exit) brings back the monsters and moves those starts away, by --combat-step past --real-raise-at exits over --combat-games games (needs --ramp and --exit-hint)")
    p.add_argument("--real-raise-at", type=float, default=0.75, help="--real-ramp: raise a kind's level when its exit rate passes this")
    p.add_argument("--hint-switches", action="store_true", help="the exit hint leads to the switch of a closed barrier before the barrier itself (needs --exit-hint)")
    p.add_argument("--terrain-share", type=float, default=0.0, help="share of tier 2-7 practice levels with real-map features: stairs, ledges, lifts, gates with a remote switch, uneven rooms (logged as tier 19); --scatter-share applies to the rest")
    p.add_argument("--packs", action="store_true", help="also practise on the community map packs in doomai.realmaps (counts toward --freedoom-share, logged as tier 9)")
    p.add_argument("--real-skill-p", type=float, nargs=3, default=None, help="chance of skill 1, 2 and 3 on real maps in practice (default 0.1 0.2 0.7)")
    p.add_argument("--aim-mask", action="store_true", help="fire only when an enemy is near the crosshair (needs --fire-mask)")
    p.add_argument("--use-release", action="store_true", help="long USE cooldown only after pressing at a door; elsewhere just one decision to release (needed for exit switches)")
    p.add_argument("--pool-share", type=float, default=0.0, help="share of practice episodes on curated pool maps (doomai.pool, train split; logged as tiers 11-14, i.e. pool_t1..pool_t4); 0 = off")
    p.add_argument("--pool-tiers", type=int, nargs="+", default=None, help="only pool maps labelled with these tiers (default all)")
    p.add_argument("--pool-exit-hint", type=float, default=0.05, help="exit-hint shaping on pool maps: reward per 64 units closer to the exit")
    p.add_argument("--pool-manifest", default=None, help="pool manifest (default training/doomai/pool/manifest.json)")
    p.add_argument("--eval-pool", type=int, default=0, help="background validation also plays this many maps of the pool's val split (reported separately)")
    p.add_argument("--eval-freedoom", action=argparse.BooleanOptionalAction, default=True, help="background validation also plays the held-out Freedoom maps (realmaps.FREEDOOM_HELD_OUT)")
    p.add_argument("--eval-packs", type=int, default=28, help="background validation also plays this many community maps never practised on (realmaps.VALIDATION_MAPS, all 28 by default; those on disk); 0 = off")
    p.add_argument("--lstm", action="store_true", help="LSTM memory instead of the GRU (config key rnn; needs a fresh start or an LSTM checkpoint)")
    args = p.parse_args(argv)
    if args.rollout % args.chunk:
        p.error(f"--rollout ({args.rollout}) must be a multiple of --chunk ({args.chunk})")
    if min(args.shot_hit, args.shot_miss, args.turn_flip, args.switch_reward, args.timeout_penalty, args.map_reward) < 0:
        p.error("--shot-hit, --shot-miss, --turn-flip, --switch-reward, --timeout-penalty and --map-reward take positive numbers")
    if not 0 <= args.scatter_share < 1:
        p.error("--scatter-share must be at least 0 and below 1: the other games are what raises each tier's difficulty")
    if not 0 <= args.terrain_share < 1:
        p.error("--terrain-share must be at least 0 and below 1, like --scatter-share")
    if args.real_ramp and not (args.ramp and args.exit_hint > 0):
        p.error("--real-ramp needs --ramp and --exit-hint above 0")
    if args.open_first < 1:
        p.error("--open-first must be at least 1")
    if args.real_after_tier and args.real_after_tier not in args.tiers:
        p.error("--real-after-tier must be one of --tiers, or real maps would never join")
    if not args.ramp and (args.open_first != 1 or args.real_after_tier):
        p.error("--open-first and --real-after-tier need --ramp")
    if args.hint_switches and args.exit_hint <= 0:
        p.error("--hint-switches needs --exit-hint above 0")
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
    config = {"slots": args.slots, "hidden": 256, "fire_mask": args.fire_mask, "entity_range": args.entity_range, "crumbs": args.crumbs, "map": args.map,
              "weapon": args.weapon, "space": args.space, "use_release": args.use_release, "aim_mask": args.aim_mask,
              "coarse_map": args.coarse_map, "memo": args.memo, "clock": args.clock, "ent_vel": args.ent_vel,
              "true_pose": args.true_pose, "enemy_kind": args.enemy_kind, "switches": args.switches, "weapon_mask": args.weapon_mask, "rnn": "lstm" if args.lstm else "gru"}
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
    # --ramp: per-tier combat level (0 = no enemies, 1 = normal); None keeps normal enemies everywhere.
    combat = mp.Array("d", [0.0] * TIER_COUNT, lock=False) if args.ramp else None
    real_level = mp.Array("d", [0.0] * len(REAL_KINDS), lock=False) if args.real_ramp else None
    for t in args.tiers:
        weights[t - 1] = 1.0
    ret_norm = RunningStd()
    played, played_since = {}, 0  # games finished per kind of level, counted from this update on (0 = the whole run)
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
        played = dict(ck.get("games_played") or {})
        played_since = ck.get("games_since", ck["update"])  # checkpoints from before the count have none
        if real_level is not None and ck.get("real_level"):
            real_level[:] = ck["real_level"]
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
    if combat is not None:  # --start-difficulty, --start-combat or a checkpoint whose size and enemies rose together
        fitted = [on_ramp(d, c)[1] for d, c in zip(difficulty[:], combat[:])]
        if fitted != combat[:]:
            combat[:] = fitted
            print(f"enemy levels set to {fitted}: tiers below full size keep few enemies", flush=True)

    ramp = None
    if args.ramp:
        progress = ramp_progress(args.tiers, difficulty, combat)
        opened = open_tiers(args.tiers, difficulty, args.unlock_at, args.open_first)
        weights[:] = ramp_mix(opened, progress)
        print(f"tiers open for practice: {opened}", flush=True)
        ramp = mp.Array("d", [ramp_real(progress, opened, args.real_after_tier)], lock=False)
    else:
        print(f"no --ramp: tiers stay at layout {list(difficulty[:])} with normal enemies", flush=True)

    map_dir = str(run_dir / "levels")
    Path(map_dir).mkdir(parents=True, exist_ok=True)
    for stale in Path(map_dir).glob("*.wad"):
        stale.unlink(missing_ok=True)
    workers = Workers(args.workers, args.envs_per_worker, difficulty, weights, args.seed * 1000, map_dir,
                      reward=reward_options(args), freedoom_share=args.freedoom_share,
                      tracker_cfg=config,
                      practice={"gauntlet_ammo": args.gauntlet_ammo,
                                "packs": args.packs, "real_skill_p": args.real_skill_p, "near_exit": args.near_exit,
                                "freedoom_maps": [m.strip().upper() for m in args.freedoom_maps.split(",") if m.strip()],
                                "scatter_share": args.scatter_share, "terrain_share": args.terrain_share, "truth": args.priv_critic,
                                **({"real_level": real_level} if real_level is not None else {}),
                                **({"ramp": ramp} if ramp is not None else {}),
                                **({"pool_share": args.pool_share, "pool_tiers": args.pool_tiers, "pool_exit_hint": args.pool_exit_hint,
                                    "pool_manifest": args.pool_manifest} if args.pool_share > 0 else {})}, combat=combat)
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
    decide = Decide(net, graphs=device.type == "cuda")
    rew_np = np.zeros((T, B), np.float32)
    done_np = np.zeros((T, B), np.float32)
    boot_np = np.zeros((T, B), np.float32)  # gamma * V(last observation) where the tick cap cut an episode

    tier_hist = {t: deque(maxlen=100) for t in STAT_TIERS}
    # Curriculum samples (start update, exit, combat) per generated tier; see settled_games.
    judged = args.tiers
    curr_hist = {t: deque(maxlen=5000) for t in judged}
    curr_since = {t: float(update) for t in judged}
    longest = {t: tier_wait(t, T) for t in judged}  # updates a tier's longest game can last
    # --real-ramp: the same samples per kind of real-map game; the wait grows with the longest game seen.
    kinds = REAL_KINDS if real_level is not None else ()
    real_hist = {k: deque(maxlen=5000) for k in kinds}
    real_since = {k: float(update) for k in kinds}
    real_longest = dict.fromkeys(kinds, 5.0)
    skipped = 0
    start = time.time()
    deadline = start + args.hours * 3600

    ent_coef = float(ck.get("ent_coef", args.ent)) if args.resume else args.ent
    if args.init and not args.resume and isinstance(state, dict) and "ent_coef" in state:
        ent_coef = float(state["ent_coef"])
    base_mix, mastered = list(weights[:]), set()  # --auto-mix: the weights asked for, and the tiers cut down from them
    mix_seen = None
    ramp_shown = None if ramp is None else progress
    evaluator = None

    def checkpoint() -> dict:
        return {
            "model": plain_state(net),
            "critic": critic_part(net.state_dict()),
            "optimizer": opt.state_dict(),
            "update": update,
            "steps": total_steps,
            "games_played": dict(played),
            "games_since": played_since,
            "difficulty": list(difficulty[:]),
            "combat": None if combat is None else list(combat[:]),
            "real_level": None if real_level is None else list(real_level[:]),
            "ret_norm": (ret_norm.mean, ret_norm.var, ret_norm.count),
            "ent_coef": ent_coef,
            "args": vars(args),
        }

    while time.time() < deadline and (not args.max_updates or update < args.max_updates):
        mix_file = run_dir / "tier_weights.json"
        if ramp is None and mix_file.exists() and mix_file.stat().st_mtime != mix_seen:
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
        cuts = 0  # games the tick cap ended this rollout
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
            nonlocal cuts
            results, restarts = workers.recv_step([w])
            lo, hi, t = w * P, (w + 1) * P, step_of[w]
            rewards = np.array([r[1] for r in results], np.float32)
            dones = np.array([r[2] for r in results], np.float32)
            for i, r in enumerate(results):
                if r[3] is not None:
                    st = r[3]
                    st["return"] = ret_acc[lo + i] + rewards[i]
                    tier_hist[st["tier"]].append(st)
                    played[st["tier"]] = played.get(st["tier"], 0) + 1
                    if "real_level" in st:
                        kind = REAL_KINDS[int(st["real_kind"])]
                        real_longest[kind] = max(real_longest[kind], 1.25 * st["cap"] / T)
                        if st["tier"] in KIND_TIERS[kind]:  # not when a near-exit start failed and the game began at the normal start
                            real_hist[kind].append({"start": update + (t + 1 - st["steps"]) / T, "exit": st["exit"], "combat": st["real_level"]})
                    if st["tier"] in curr_hist:  # ended after t + 1 of this rollout's T decisions
                        if 1.25 * st.get("cap", 0) / T > longest[st["tier"]]:  # cap is in decisions
                            longest[st["tier"]] = 1.25 * st["cap"] / T
                            print(f"tier {st['tier']}: a {st['cap']:.0f}-decision game; settled wait now {longest[st['tier']]:.1f} updates", flush=True)
                        curr_hist[st["tier"]].append({"start": update + (t + 1 - st["steps"]) / T, "exit": st["exit"],
                                                      "combat": st.get("combat", 1.0), "size": st["size"]})
            ret_acc[lo:hi] = (ret_acc[lo:hi] + rewards) * (1.0 - dones)
            disc_ret[lo:hi] = disc_ret[lo:hi] * args.gamma + rewards
            ret_norm.update(disc_ret[lo:hi])
            disc_ret[lo:hi] *= 1.0 - dones
            rew_np[t, lo:hi] = rewards
            done_np[t, lo:hi] = dones
            actions = sent[w]
            rays = np.stack([o["rays"] for o in cur_obs[w]]) if args.use_release else None
            cd_next = next_use_cooldown(cd[lo:hi], actions[:, 7] == 1, rays, args.use_release)
            # A tick-cap cut is not a real end (unless --timeout-penalty makes it one): bootstrap from the value of the observation it cut off,
            # using the GRU state, previous action and USE mask that observation would have been decided with.
            boot_np[t, lo:hi] = 0.0
            cut = np.array([i for i, r in enumerate(results) if r[4] is not None], np.int64)
            cuts += cut.size
            if cut.size and not args.timeout_penalty:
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
                    collect(w)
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
                    "tick_cap_cuts": cuts,
                    "head_entropy": dict(zip([n for n, _ in HEADS], diag_heads)),
                    "action_share": {n: np.bincount(choice_np[:, i], minlength=k).tolist() for i, (n, k) in enumerate(HEADS)},
                    "grad_norm": diag_grads, "weight_norm": group_norms(net),
                    "branch_scale": branch_scale(net, *diag_batch),
                    "difficulty": list(difficulty[:]), "combat": None if combat is None else list(combat[:]), "real_level": None if real_level is None else list(real_level[:]), "tier_weights": list(weights[:]),
                    "games_played": {str(t): n for t, n in sorted(played.items())}, "games_since": played_since,
                    "tiers": {str(t): tier_summary(list(tier_hist[t])) for t in tier_hist if tier_hist[t]},
                }
                for n, c in diag["action_share"].items():
                    tot = max(1, sum(c))
                    diag["action_share"][n] = [round(x / tot, 4) for x in c]
        for tier in args.tiers if ramp is not None else ():
            games = settled_games(curr_hist[tier], curr_since[tier], update, longest[tier])
            change = ramp_step(games, tier - 1, difficulty, combat, args.combat_raise_at, args.combat_step, args.combat_games)
            if change:
                tier_hist[tier].clear()
                curr_hist[tier].clear()
                curr_since[tier] = float(update)
                print(f"update {update}: tier {tier} {change}", flush=True)

        for k, kind in enumerate(kinds):
            games = settled_games(real_hist[kind], real_since[kind], update, real_longest[kind])
            if sync_step(games, k, real_level, real_level, args.real_raise_at, args.combat_step, args.combat_games):
                for t in KIND_TIERS[kind]:
                    tier_hist[t].clear()
                real_hist[kind].clear()
                real_since[kind] = float(update)
                print(f"update {update}: real maps ({kind}) level -> {real_level[k]:g} (exit {np.mean([g['exit'] for g in games]):.2f})", flush=True)

        settled = lambda t: settled_games(curr_hist[t], curr_since[t], update, longest[t])  # noqa: E731
        if ramp is not None:
            progress = ramp_progress(args.tiers, difficulty, combat)
            now_open = open_tiers(args.tiers, difficulty, args.unlock_at, args.open_first, opened)
            base_mix = ramp_mix(now_open, progress)
            weights[:] = auto_mix(base_mix, {}, mastered)
            if now_open != opened:
                opened = now_open
                print(f"update {update}: tiers open for practice: {opened}", flush=True)
            joining = ramp[0] == 0.0
            ramp[0] = ramp_real(progress, opened, args.real_after_tier)
            if abs(progress - ramp_shown) >= 0.05 or (joining and ramp[0] > 0.0):
                ramp_shown = progress
                print(f"update {update}: progress {progress:.2f}, practice mix now {[round(x, 3) for x in weights[:]]}, real maps at {100 * ramp[0]:.0f}% of their share", flush=True)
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
        if update % DIAG_EVERY == 0:
            diag["ev"] = ev
            with open(run_dir / "diag.jsonl", "a") as f:
                f.write(json.dumps(diag) + "\n")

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
                + (["--freedoom-held-out"] if args.eval_freedoom else []) + ["--packs", str(args.eval_packs)]
                + (["--scatter", str(args.eval_per_tier)] if args.scatter_share else [])
                + (["--pool", str(args.eval_pool)] + (["--pool-manifest", args.pool_manifest] if args.pool_manifest else []) if args.eval_pool else []),
                cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(REPO / "training")),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        if evaluator is not None and evaluator[2].poll() is not None:
            ev_update, ev_out, _ = evaluator
            evaluator = None
            if ev_out.exists():
                summary = json.loads(ev_out.read_text())["summary"]
                print(f"validation score at update {ev_update}: {summary['score']} (+-{summary['score_noise']})", flush=True)

    save_atomic(checkpoint(), run_dir / "latest.pt")
    save_atomic(plain_state(net), run_dir / "model.pt")
    workers.close()
    print(f"done: {update} updates, {total_steps} decisions in {(time.time()-start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
