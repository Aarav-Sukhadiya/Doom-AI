"""Inputs and practice aids for large maps: coarse map, remembered keys and doors, clock, unclipped
entity velocities, teleport reset, the key-aware exit hint and near-exit practice starts."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import vizdoom

from doom_env import make_env
from doom_env import spaces as S
from doomai.maps.generate import generate
from doomai.maps.grid import write_grid_wad
from doomai.ppo import NEW_BRANCH_PREFIXES, REPO

import doomnet
from doomnet import USE_COOLDOWN, DoomNet, decode_action, observe, sample, stack, to_tensors
from landmarks import COARSE_CHANNELS, COARSE_VIEW, MEMO_KIND, NUM_MEMO, LandmarkTracker

ALL_ON = {"slots": True, "crumbs": True, "map": True, "weapon": True, "space": True, "entity_range": 4.0,
          "coarse_map": True, "memo": True, "clock": True, "ent_vel": True, "teleport": True}
OLD = {k: v for k, v in ALL_ON.items() if k not in ("coarse_map", "memo", "clock", "ent_vel", "teleport")}
FORWARD = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
FREEDOOM2 = str(Path(vizdoom.__file__).parent / "freedoom2.wad")


def test_new_branches_start_as_no_ops():
    torch.manual_seed(11)
    base = DoomNet.from_config(OLD).eval()
    new = DoomNet.from_config(ALL_ON).eval()
    missing, unexpected = new.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith(NEW_BRANCH_PREFIXES) for k in missing)
    tracker = LandmarkTracker.from_config(ALL_ON)
    obs = [observe(S.observation_space().sample(), tracker, None)]
    obs += [observe(S.observation_space().sample(), tracker, np.zeros(9)) for _ in range(7)]
    x = {k: torch.from_numpy(v) for k, v in stack(obs).items()}
    x["memo"] = torch.rand_like(x["memo"])
    prev, h, allowed = torch.zeros(8, 9), torch.randn(8, base.hidden), torch.ones(8)
    with torch.no_grad():
        a = base(x, prev, h, allowed)
        b = new(x, prev, h, allowed)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_trainer_and_agent_agree_with_every_new_input(tmp_path, monkeypatch):
    torch.manual_seed(5)
    net = DoomNet.from_config(ALL_ON).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    weights = tmp_path / "w"
    weights.mkdir()
    torch.save(net.state_dict(), weights / "model.pt")
    (weights / "config.json").write_text(json.dumps(dict(ALL_ON, greedy=True, fire_mask=True, weapon_mask=True)))

    import importlib.util

    spec = importlib.util.spec_from_file_location("submission_agent_bigmaps", REPO / "submission" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WEIGHTS_DIR", weights)
    agent = module.DoomAgent(S.observation_space(), S.action_space(), "cpu")

    level = generate(3, 321)
    env = make_env(str(write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle, looks=level.looks)), "MAP01", episode_ticks=level.episode_ticks)
    obs, _ = env.reset(seed=2)
    agent.reset()
    tracker = LandmarkTracker.from_config(ALL_ON)
    last, h = None, net.initial_state(1)
    prev, use_cd = np.zeros((1, 9), np.float32), np.zeros(1, np.int64)
    seen = {}
    orig = agent.net.forward
    agent.net.forward = lambda *a, **k: seen.__setitem__("out", orig(*a, **k)) or seen["out"]
    for _ in range(80):
        with torch.no_grad():
            logits, _, h = net(to_tensors(stack([observe(obs, tracker, last)]), "cpu"), torch.from_numpy(prev), h,
                               torch.from_numpy((use_cd == 0).astype(np.float32)))
        action = decode_action(sample(logits, greedy=True).numpy())
        agent_action = agent.act(obs)
        assert torch.allclose(seen["out"][0], logits, atol=1e-5)
        margins = [torch.topk(p, 2).values for p in torch.split(logits[0], doomnet.HEAD_SIZES)]
        if all(float(v[0] - v[1]) > 1e-4 for v in margins):
            assert np.array_equal(action[0], agent_action)
        last = action[0].copy()
        use_cd = np.where(action[:, 7] == 1, USE_COOLDOWN, np.maximum(use_cd - 1, 0))
        prev = action.astype(np.float32)
        agent.prev_action, agent.use_cooldown = prev[0].copy(), int(use_cd[0])
        obs, _, term, trunc, _ = env.step(action[0])
        if term or trunc:
            break
    env.close()


def test_coarse_map_marks_explored_edge(tmp_path):
    env = make_env(str(write_grid_wad("#" * 40 + "\n#P" + "." * 37 + "#\n" + "#" * 40, tmp_path / "m.wad")), "MAP01", episode_ticks=400)
    obs, _ = env.reset(seed=0)
    tracker = LandmarkTracker(coarse=True)
    observe(obs, tracker, None)
    view = tracker.coarse_view()
    assert view.shape == (COARSE_CHANNELS, COARSE_VIEW, COARSE_VIEW)
    centre = COARSE_VIEW // 2
    assert view[2, centre - 1 : centre + 1, centre - 1 : centre + 1].any()  # walked on, under the agent
    assert view[0].sum() > 0 and view[3].sum() > 0  # floor seen, with an edge onto unseen ground
    env.close()


def test_key_is_forgotten_once_picked_up(tmp_path):
    env = make_env(str(write_grid_wad("##########\n#P..b....#\n##########", tmp_path / "m.wad")), "MAP01", episode_ticks=400)
    obs, _ = env.reset(seed=0)
    tracker = LandmarkTracker(memo=True)
    observe(obs, tracker, None)
    keys = MEMO_KIND == 0
    assert tracker.memo_valid[keys].sum() == 1
    for _ in range(40):
        obs, *_ = env.step(FORWARD)
        observe(obs, tracker, FORWARD)
        if obs["vitals"][8] > 0.5:
            break
    assert obs["vitals"][8] > 0.5
    assert tracker.memo_valid[keys].sum() == 0
    assert tracker.memo().shape == (NUM_MEMO, 7)
    env.close()


def test_teleport_clears_memory_and_walking_does_not(tmp_path):
    # A corridor whose teleporter lands in a wide room (two identical corridors would look the same).
    grid = "##########\n#P.....T.#\n##########\n#........#\n#....t...#\n#........#\n#........#\n##########"
    env = make_env(str(write_grid_wad(grid, tmp_path / "m.wad")), "MAP01", episode_ticks=600)
    obs, _ = env.reset(seed=0)
    tracker = LandmarkTracker(mapping=True, teleport=True)
    observe(obs, tracker, None)
    moved_at = None
    last = env.privileged_state()
    for t in range(60):
        obs, *_ = env.step(FORWARD)
        before = tracker.teleports
        observe(obs, tracker, FORWARD)
        st = env.privileged_state()
        if moved_at is None and np.hypot(st["x"] - last["x"], st["y"] - last["y"]) > 96:  # teleported (walking covers about 30)
            moved_at = t
        last = st
        if tracker.teleports > before:
            assert moved_at is not None and t - moved_at <= 2
    assert moved_at is not None and tracker.teleports == 1
    env.close()


def test_clock_and_unclipped_velocity():
    tracker = LandmarkTracker(clock=True, ent_vel=True)
    obs = S.observation_space().sample()
    obs["visible_entities"]["features"][:] = 0
    obs["visible_entities"]["features"][0, 3] = 20.0  # a rocket
    out = observe(obs, tracker, None)
    for _ in range(525):
        out = observe(obs, tracker, np.zeros(9))
    assert out["clock"][0] == pytest.approx(0.5)
    assert out["ent_vel"][0, 0] == pytest.approx(20.0 / 16.0)
    assert out["ent_feat"][0, 3] == pytest.approx(4.0)  # the old input saturates


def test_exit_hint_routes_through_keys():
    from doomai.envs.exithint import BLUE, RED, YELLOW, ExitHint

    hint = ExitHint(FREEDOOM2, "MAP02")
    assert hint.keys and (hint.lock > 0).any()
    all_keys = RED | BLUE | YELLOW
    x, y = hint.things[0]
    s = int(np.argmin(np.hypot(hint.centre[:, 0] - x, hint.centre[:, 1] - y)))
    none, every = hint.potential(s, x, y, 0), hint.potential(s, x, y, all_keys)
    assert none is not None and every is not None and none < every - 500  # the keys are a detour
    for colour, kx, ky in hint.keys:  # picking a key up does not change the potential
        ks = hint._sector_of(kx, ky)
        before, after = hint.potential(ks, kx, ky, 0), hint.potential(ks, kx, ky, colour)
        if before is not None and after is not None and before > -1e8:
            assert before <= after + 1.0


def test_near_exit_start_matches_the_hint():
    from doomai.envs.shaped import ShapedDoomEnv

    env = ShapedDoomEnv(FREEDOOM2, "MAP05", episode_ticks=4200, reward={"exit_hint": 0.25})
    env.near_exit_p = 1.0
    for seed in range(3):
        env.reset(seed=seed)
        assert 0 <= env.start_dist < 6000
        assert env._hint_phi == pytest.approx(-env.start_dist, abs=64.0)
    env.near_exit_p = 0.0
    env.reset(seed=0)
    assert env.start_dist == -1.0
    env.close()


def test_exit_hint_barely_changes_across_a_line():
    """Way points on the lines keep phi smooth: walking over a line must not pay (or cost) a lump."""
    from doomai.envs.exithint import ExitHint

    hint = ExitHint(FREEDOOM2, "MAP02")
    jumps = []
    for x, y, s in zip(hint._px, hint._py, hint._psec):
        for dx, dy in ((6, 0), (-6, 0), (0, 6), (0, -6)):
            t = hint.locate(x + dx, y + dy)
            if t >= 0 and t != s:
                a, b = hint.potential(s, x, y), hint.potential(t, x + dx, y + dy)
                if a is not None and b is not None:
                    jumps.append(abs(a - b))
    jumps = np.array(jumps)
    assert len(jumps) > 500
    assert np.mean(jumps > 64) < 0.15  # routing via sector centres: 0.38
    assert np.median(jumps) < 12


def test_exit_hint_teleports_to_the_arrival_spot():
    """Stepping onto a teleport line is worth as much as standing where it lands."""
    from doomai.envs.exithint import ExitHint

    hint = ExitHint(FREEDOOM2, "MAP05")
    assert hint._tele_in
    for u, entries in hint._tele_in.items():
        arrive = hint.potential(int(hint._psec[u]), hint._px[u], hint._py[u])
        for f in entries:
            entry = hint.potential(int(hint._psec[f]), hint._px[f], hint._py[f])
            if arrive is not None and entry is not None:
                assert entry >= arrive - 1e-6


def test_near_exit_spots_are_reachable_from_the_real_start():
    """Gothic DM (gd) hides voodoo-doll player starts in a sealed room beside the exit line; warping
    there would hand out a free exit. Only spots connected to the last player 1 start may be used."""
    from doomai.envs.exithint import ExitHint
    from doomai.realmaps import WAD_ROOT

    wad = WAD_ROOT / "gd" / "gd.wad"
    if not wad.exists():
        pytest.skip("community map packs not on disk")
    hint = ExitHint(str(wad), "MAP01")
    assert hint.things and all(hint.connected[hint.locate(x, y)] for x, y in hint.things)
    assert not [t for t in hint.things if hint.potential(hint.locate(*t), *t) is not None]


def test_every_freedoom_practice_map_has_a_way_out_from_the_start():
    """From the last player 1 start (earlier ones are voodoo dolls) the hint must find an exit, using only
    teleports the player can take (125 and 126 move monsters only)."""
    from doomai.envs.exithint import TELEPORTS, ExitHint
    from doomai.worker import FREEDOOM1_MAPS, FREEDOOM_TRAIN_MAPS

    assert not {125, 126} & TELEPORTS
    freedoom1 = str(Path(vizdoom.__file__).parent / "freedoom1.wad")
    maps = [(FREEDOOM2, f"MAP{k:02d}") for k in range(1, FREEDOOM_TRAIN_MAPS + 1)]
    maps += [(freedoom1, m) for m in FREEDOOM1_MAPS] if Path(freedoom1).exists() else []
    for wad, m in maps:
        hint = ExitHint(wad, m)
        assert hint.route(*hint.start), m


def test_real_map_cap_fits_the_map():
    """auto_ticks: the cap grows with the walk to the exit; a near-exit start gets a shorter one, and the
    next normal start gets the map's cap back."""
    from doomai.envs.exithint import TICKS_MAX, TICKS_MIN, ExitHint
    from doomai.envs.shaped import ShapedDoomEnv

    small, big = ExitHint(FREEDOOM2, "MAP01"), ExitHint(FREEDOOM2, "MAP12")
    assert small.start_distance() < big.start_distance()
    assert TICKS_MIN <= small.ticks() <= big.ticks() <= TICKS_MAX
    env = ShapedDoomEnv(FREEDOOM2, "MAP12", episode_ticks=4200, auto_ticks=True)
    env.reset(seed=0)
    assert env.episode_ticks == big.ticks() == env.privileged_state()["episode_ticks"]
    env.near_exit_p = 1.0
    env.reset(seed=1)
    assert 0 <= env.start_dist and env.episode_ticks < env.map_ticks
    env.near_exit_p = 0.0
    env.reset(seed=1)
    assert env.episode_ticks == env.map_ticks
    env.close()


def test_real_map_cap_never_falls_back_to_a_fixed_cap(tmp_path):
    """Every real-map caller passes auto_ticks: the cap comes from the map, whatever episode_ticks says, and a
    map with no exit hint (not Doom binary format) gets the no-route cap rather than the caller's number."""
    from doomai.envs.exithint import TICKS_NO_ROUTE, ExitHint
    from doomai.envs.shaped import ShapedDoomEnv

    env = ShapedDoomEnv(FREEDOOM2, "MAP12", auto_ticks=True)
    assert env.episode_ticks == ExitHint(FREEDOOM2, "MAP12").ticks()
    env.close()
    udmf = str(write_grid_wad("#######\n#P...E#\n#######", tmp_path / "m.wad"))
    env = ShapedDoomEnv(udmf, "MAP01", episode_ticks=4200, auto_ticks=True)
    env.reset(seed=0)
    assert env._hint is None and env.episode_ticks == TICKS_NO_ROUTE == env.privileged_state()["episode_ticks"]
    env.close()


def test_clock_keeps_counting_to_the_longest_real_map_cap():
    from doomai.envs.exithint import TICKS_MAX
    from landmarks import CLOCK_MAX, CLOCK_SCALE

    assert CLOCK_MAX * CLOCK_SCALE >= TICKS_MAX / 4  # the clock input still changes on the last decision of any map
    tracker = LandmarkTracker.from_config({"clock": True})
    tracker.steps = TICKS_MAX // 4 - 1
    before = tracker.clock()[0]
    tracker.steps += 1
    assert tracker.clock()[0] > before


def test_near_exit_start_that_ends_the_game_falls_back_to_the_normal_start(monkeypatch):
    """If the warps end the game (killed on a key spot, an exit line crossed), reset() must still hand back a
    game in progress, or the worker's next step() raises and the whole worker restarts."""
    from doomai.envs.shaped import ShapedDoomEnv

    def deadly_start(self):
        self._game.send_game_command("kill")
        self._game.make_action([0] * 9, 2)
        return 1000.0

    monkeypatch.setattr(ShapedDoomEnv, "_near_exit_start", deadly_start)
    env = ShapedDoomEnv(FREEDOOM2, "MAP12", auto_ticks=True)
    env.near_exit_p = 1.0
    env.reset(seed=0)
    assert not env._game.is_episode_finished() and env.start_dist == -1.0 and env.episode_ticks == env.map_ticks
    _, _, term, _, _ = env.step(FORWARD)
    assert not term
    env.close()


def _agent_with(config: dict, tmp_path, monkeypatch, name: str):
    import importlib.util

    torch.manual_seed(1)
    weights = tmp_path / "w"
    weights.mkdir()
    torch.save(DoomNet.from_config(config).state_dict(), weights / "model.pt")
    (weights / "config.json").write_text(json.dumps(config))
    spec = importlib.util.spec_from_file_location(name, REPO / "submission" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WEIGHTS_DIR", weights)
    return module.DoomAgent(S.observation_space(), S.action_space(), "cpu")


def _garbage(good: dict) -> list:
    ents = good["visible_entities"]
    return [
        {},
        {"rgb": None},
        dict(good, vitals=np.full(17, np.nan, np.float32)),
        dict(good, vitals=np.full(17, np.inf, np.float32)),
        dict(good, rays={"distance": np.full(64, np.inf, np.float32), "hit_type": np.full(64, 99)}),
        dict(good, visible_entities=dict(ents, features=np.full_like(ents["features"], np.nan))),
        dict(good, visible_entities={}),
        dict(good, rgb=np.zeros((2, 2, 3), np.uint8)),
    ]


def test_agent_with_every_input_survives_garbage_observations(tmp_path, monkeypatch):
    """The scorer ends a map when act() raises or returns a bad action; every new input must fail safe."""
    agent = _agent_with(dict(ALL_ON, fire_mask=True, use_release=True, aim_mask=True), tmp_path, monkeypatch, "submission_agent_garbage")
    good = S.observation_space().sample()
    agent.reset()
    for obs in [good, *_garbage(good), good, good]:
        action = np.asarray(agent.act(obs))
        assert action.shape == (9,) and set(np.unique(action)) <= {0, 1}


def test_memory_stays_finite_after_bad_observations():
    """One bad frame (NaN velocity, infinite rays) must not poison the dead-reckoned position or any memory input
    for the rest of the map."""
    tracker = LandmarkTracker.from_config(ALL_ON)
    good = S.observation_space().sample()
    observe(good, tracker, None)
    for bad in _garbage(good)[2:6]:
        observe(bad, tracker, FORWARD)
    assert np.isfinite([tracker.odo.x, tracker.odo.y, tracker.odo.heading]).all()
    out = observe(good, tracker, FORWARD)
    assert set(out) >= {"slots", "crumbs", "map", "map_coarse", "memo", "clock", "ent_vel"}
    for k, v in out.items():
        assert np.all(np.isfinite(v.astype(np.float64))), k


def test_memory_views_hold_far_from_the_start():
    """Big maps: the dead-reckoned position can drift past the edge of the stored map; the views must clip, not fail."""
    tracker = LandmarkTracker.from_config(ALL_ON)
    good = S.observation_space().sample()
    observe(good, tracker, None)
    for x, y in ((1e6, -1e6), (-40000.0, 40000.0), (32767.0, 0.0)):
        tracker.odo.x, tracker.odo.y = x, y
        tracker.observe(good, FORWARD)  # straight to the tracker, so an exception is not hidden by observe()'s fallback
        assert tracker.map_view().shape == (4, 32, 32)
        assert tracker.coarse_view().shape == (COARSE_CHANNELS, COARSE_VIEW, COARSE_VIEW)
        assert np.isfinite(tracker.crumbs()).all() and np.isfinite(tracker.memo()).all() and np.isfinite(tracker.features()).all()


def test_near_exit_start_with_no_routed_spot_plays_from_the_normal_start(monkeypatch):
    """The keys are collected by warping onto them before the start spot is chosen. If no spot then has a
    route, the game must not go on from the last key spot with the keys held and a first observation, potential
    and tier that all describe the normal start: it has to restart from the normal start."""
    from doomai.envs.exithint import ExitHint
    from doomai.envs.shaped import KEY_SLICE, ShapedDoomEnv

    env = ShapedDoomEnv(FREEDOOM2, "MAP05", episode_ticks=4200, reward={"exit_hint": 0.25})
    assert env._hint.keys
    env.reset(seed=0)
    st = env.privileged_state()
    spawn = (st["x"], st["y"])
    monkeypatch.setattr(ExitHint, "potential", lambda self, *a, **k: None)  # no spot has a route
    env.near_exit_p = 1.0
    warped = 0
    for seed in range(6):
        obs, _ = env.reset(seed=seed)
        st = env.privileged_state()
        assert env.start_dist == -1.0
        assert (st["x"], st["y"]) == pytest.approx(spawn)
        assert not obs["vitals"][KEY_SLICE].any()
        assert np.array_equal(obs["vitals"], env._observe(env._game.get_state())["vitals"])
        warped += env._warped
    assert warped  # some resets did collect keys before giving up
    env.close()


def test_a_key_seen_right_after_a_teleport_is_remembered():
    """A teleport clears what is stored by position, but not the keys held: otherwise the same observe() takes
    the unchanged key count for a pickup and forgets the nearest remembered key, the one just seen."""
    from landmarks import ENT_KEY, KEY_VITALS, RAY_RANGE

    def frame(key_visible: bool) -> dict:
        obs = S.observation_space().sample()
        obs["vitals"][:] = 0.0
        obs["vitals"][KEY_VITALS.start] = 1.0  # one key held all along
        obs["rays"]["distance"][:] = 1.0
        obs["rays"]["hit_type"][:] = 0
        ents = obs["visible_entities"]
        ents["mask"][:] = 0
        if key_visible:
            ents["mask"][0], ents["entity_type"][0] = 1, ENT_KEY
            ents["features"][0, :3] = (128.0 / RAY_RANGE, 0.0, 1.0)  # 128 units straight ahead
        return obs

    tracker = LandmarkTracker(memo=True, teleport=True)
    tracker.reset()
    tracker.observe(frame(False), None)
    assert tracker.keys_held == 1.0
    tracker._teleported = lambda *a: True
    tracker.observe(frame(True), np.zeros(9))
    assert tracker.teleports == 1
    assert tracker.memo_valid[MEMO_KIND == 0].sum() == 1
    tracker.reset()
    assert tracker.keys_held == 0.0 and not tracker.memo_valid.any()
