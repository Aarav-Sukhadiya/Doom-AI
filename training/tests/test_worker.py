"""The game worker as the learner sees it: reset and step replies, episode ends, the observation the learner
bootstraps from at the tick cap, level-file cleanup, real-map caps and skills, and errors sent back."""

from pathlib import Path

import numpy as np
import pytest

import doom_env.wrapper as wrapper
import doomai.envs.shaped as shaped
from doomai.envs.exithint import ExitHint
from doomai.worker import FREEDOOM_TIER, worker_main

ALL_ON = {"slots": True, "crumbs": True, "map": True, "weapon": True, "space": True, "entity_range": 4.0,
          "coarse_map": True, "memo": True, "clock": True, "ent_vel": True, "teleport": True}
OBS_KEYS = {"image", "rays", "ent_feat", "ent_type", "ent_mask", "vitals", "attack_ok", "aim_ok", "weapon_ok", "slots", "crumbs", "map",
            "space", "map_coarse", "memo", "clock", "ent_vel"}


class FakeRemote:
    """Stands in for the learner's end of the pipe: hands the worker a fixed script of commands."""

    def __init__(self, commands):
        self.commands, self.sent = list(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.pop(0)

    def send(self, msg):
        self.sent.append(msg)


def run_worker(tmp_path, commands, envs=2, freedoom_share=0.0, practice=None):
    remote = FakeRemote(commands)
    worker_main(remote, 0, envs, [0.0] * 7, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 7, str(tmp_path), {"subgoal": 0.05, "exit_hint": 0.25},
                0.0, freedoom_share, ALL_ON, practice or {})
    return remote.sent


@pytest.fixture
def built(monkeypatch):
    """Record every game the worker builds; cap them at 40 tics if `short` is set, so tick-cap cuts come quickly."""
    log = {"games": [], "short": False}

    class Recorded(shaped.ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            log["games"].append({"wad": self.wad, "map": self.map_name, "auto": kwargs.get("auto_ticks", False),
                                 "ticks": self.episode_ticks, "skill": wrapper.SKILL})
            if log["short"]:
                self.auto_ticks = False
                self._set_ticks(40)
                self.map_ticks = 40

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Recorded)
    return log


def test_worker_replies_and_episode_ends(tmp_path, built):
    built["short"] = True
    steps = 30
    sent = run_worker(tmp_path, [("reset", None)] + [("step", np.zeros((2, 9), np.int8))] * steps + [("close", None)])
    first, replies = sent[0], sent[1:]
    assert len(first) == 2 and all(set(o) == OBS_KEYS for o in first)
    assert len(replies) == steps and all(len(r) == 2 for r in replies)
    cuts = 0
    for reply in replies:
        for obs, reward, done, stats, fin in reply:
            assert set(obs) == OBS_KEYS and np.isfinite(reward)
            assert all(np.all(np.isfinite(v)) for v in obs.values())
            if not done:
                assert stats is None and fin is None
                continue
            assert stats["tier"] == 1 and stats["cap"] == 10.0 and isinstance(stats["terms"], dict)
            assert obs["clock"][0] == 0.0  # the reply after an end is the first observation of a new game
            if stats["exit"] or stats["dead"]:
                assert fin is None  # a real end: nothing to bootstrap from
            else:
                cuts += 1
                assert set(fin) == OBS_KEYS and fin["clock"][0] > 0  # the cut-off observation, from the old game
    assert cuts >= 2
    # Each slot plays a level twice, then its file is deleted; only the games still open (one per slot, plus the
    # one built ahead for it) may leave a file behind.
    assert len(built["games"]) > 4
    assert len(list(Path(tmp_path).glob("*.wad"))) <= 4


def test_real_maps_get_their_own_cap_and_the_skill_is_put_back(tmp_path, built):
    sent = run_worker(tmp_path, [("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 3 + [("close", None)],
                      envs=1, freedoom_share=1.0)
    assert len(sent) == 4 and not isinstance(sent[-1], tuple)
    assert built["games"] and wrapper.SKILL == 3
    for g in built["games"]:
        assert g["auto"], g
        assert g["skill"] in (1, 2, 3)
        assert g["ticks"] == ExitHint(g["wad"], g["map"], skill=g["skill"]).ticks(), g


def test_real_map_episode_is_tagged_with_its_tier(tmp_path, built):
    built["short"] = True
    sent = run_worker(tmp_path, [("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 12 + [("close", None)],
                      envs=1, freedoom_share=1.0)
    ends = [s for reply in sent[1:] for _o, _r, done, s, _f in reply if done]
    assert ends and all(s["tier"] == FREEDOOM_TIER and "skill" in s and "pack" in s for s in ends)


def test_a_failing_game_is_reported_to_the_learner(tmp_path, monkeypatch):
    """ppo.Workers restarts a worker when it replies ("error", traceback); a crash must not just go silent."""

    class Broken(shaped.ShapedDoomEnv):
        def step(self, action):
            raise RuntimeError("engine fell over")

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Broken)
    sent = run_worker(tmp_path, [("reset", None), ("step", np.zeros((1, 9), np.int8))], envs=1)
    assert sent[-1][0] == "error" and "engine fell over" in sent[-1][1]


@pytest.mark.parametrize("near", [0.0, 1.0])
def test_tracker_heading_is_exact_after_normal_and_near_exit_starts(near):
    """Near-exit starts warp the player first, so the game is already past the tics in which Doom ignores turning;
    start_tracker() lines the tracker's turn rule up with the game clock (a normal start is untouched)."""
    import vizdoom

    from doomai.worker import start_tracker
    from doomobs import observe
    from landmarks import LandmarkTracker

    env = shaped.ShapedDoomEnv(str(Path(vizdoom.__file__).parent / "freedoom2.wad"), "MAP05", reward={"exit_hint": 0.25}, auto_ticks=True)
    env.near_exit_p = near
    turn = np.zeros(9, np.int8)
    turn[4] = 1
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        tracker = LandmarkTracker()
        start_tracker(tracker, env)
        if not near:
            assert tracker.odo.tic == 0  # exactly what the submitted agent's tracker does
        observe(obs, tracker, None)
        start = env.privileged_state()["angle"]
        for _ in range(6):
            obs, *_ = env.step(turn)
            observe(obs, tracker, turn)
        true = (env.privileged_state()["angle"] - start) % 360
        assert abs((tracker.odo.heading - true + 180) % 360 - 180) < 0.01, seed
    env.close()


class ResolvingRemote(FakeRemote):
    """Like FakeRemote, but copies shared-memory observations out at once, as the learner reads them in time."""

    def __init__(self, commands, buffer):
        super().__init__(commands)
        self.buffer, self.via_shm, self.via_pipe = buffer, 0, 0

    def send(self, msg):
        if isinstance(msg, tuple) and msg and msg[0] == "shm":
            _, slot, rows = msg
            self.via_shm += sum(row[0] is None for row in rows)
            self.via_pipe += sum(row[0] is not None for row in rows)
            msg = [({k: np.array(v) for k, v in self.buffer.read(slot, i).items()} if row[0] is None else row[0],) + tuple(row[1:])
                   for i, row in enumerate(rows)]
        self.sent.append(msg)


def test_shared_memory_observations_match_the_pipe_exactly(tmp_path, built):
    """doomai.shmobs only changes how observations travel: the same seed gives byte-identical observations."""
    from doomai.shmobs import ObsBuffer, spec_of

    built["short"] = True  # episodes end within the test, so resets and tick-cap observations are covered
    rng = np.random.default_rng(3)
    actions = [("step", rng.integers(0, 2, (2, 9)).astype(np.int8)) for _ in range(40)]
    piped = run_worker(tmp_path / "a", [("reset", None)] + actions + [("close", None)])

    spec = spec_of(piped[0][0])
    buffer = ObsBuffer(spec, 2)
    try:
        remote = ResolvingRemote([("reset", None), ("shm", (buffer.name, spec))] + actions + [("close", None)], buffer)
        worker_main(remote, 0, 2, [0.0] * 7, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 7, str(tmp_path / "b"), {"subgoal": 0.05, "exit_hint": 0.25},
                    0.0, 0.0, ALL_ON, {})
        shared = remote.sent
        assert remote.via_shm == 80 and remote.via_pipe == 0  # every step observation of both games came through shared memory
    finally:
        buffer.close()
    assert len(shared) == len(piped) == 41
    ends = 0
    for a, b in zip(piped[1:], shared[1:]):
        for (obs_a, r_a, d_a, _, fin_a), (obs_b, r_b, d_b, _, fin_b) in zip(a, b):
            assert obs_a.keys() == obs_b.keys()
            for k in obs_a:
                va, vb = np.asarray(obs_a[k]), np.asarray(obs_b[k])
                assert va.dtype == vb.dtype and va.shape == vb.shape and np.array_equal(va, vb), k
            assert r_a == r_b and d_a == d_b and (fin_a is None) == (fin_b is None)
            ends += d_a
    assert ends > 0


def test_obs_buffer_slots_and_fallback():
    from doomai.shmobs import ObsBuffer, spec_of

    obs = {"image": np.arange(24, dtype=np.uint8).reshape(2, 3, 4), "flag": np.float32(1.0)}
    buf = ObsBuffer(spec_of(obs), 3)
    try:
        other = ObsBuffer(buf.spec, 3, buf.name)  # a worker attaching by name sees the same memory
        other.write(1, 2, obs)
        got = buf.read(1, 2)
        assert np.array_equal(got["image"], obs["image"]) and got["flag"] == 1.0
        other.write(0, 2, dict(obs, flag=np.float32(0.0)))
        assert buf.read(1, 2)["flag"] == 1.0  # writing the other slot leaves this one alone
        assert not buf.fits(dict(obs, flag=1.0))  # a Python float is float64: sent through the pipe instead
        assert not buf.fits({"image": obs["image"]})
        other.close()
    finally:
        buf.close()
