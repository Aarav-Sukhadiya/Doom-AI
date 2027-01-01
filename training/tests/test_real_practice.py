"""Practice that leads up to real maps: monsters brought back step by step, starts near the exit that move away, levels with
stairs, ledges, lifts and gates, and an exit hint that knows about switches. All of it is off unless asked for."""

import re
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
import vizdoom as vd

import doomai.envs.shaped as shaped
from doom_env.wad import Lump, write_wad
from doomai.envs.exithint import SWITCH_BIT, ExitHint
from doomai.envs.shaped import ShapedDoomEnv
from doomai.envs.subgoals import Subgoals
from doomai.envs.thin import thin_args
from doomai.maps.generate import solve_path
from doomai.maps.grid import compile_grid, write_grid_wad
from doomai.maps.terrain import generate_terrain
from doomai.maps.walker import walk
from doomai.ppo import main
from doomai.worker import NEAR_TIER, REAL_KINDS, TERRAIN_TIER, worker_main

FREEDOOM2 = str(Path(vd.__file__).parent / "freedoom2.wad")
FREEDOOM1 = str(Path(vd.__file__).parent / "freedoom1.wad")


# ---- the exit hint and switches ----

def barrier_map(path, trigger_tag=5):
    """Start room | shut door only a switch opens | exit room, in a row from x = 0 to 1088. The switch is on the west wall."""
    xs, verts, lines, sides = (0, 512, 576, 1088), [], [], []
    for x in xs:
        verts += [(x, 0), (x, 256)]

    def line(a, b, front, back=-1, special=0, tag=0):
        refs = []
        for s in (front, back):
            refs.append(len(sides) if s >= 0 else 0xFFFF)
            if s >= 0:
                sides.append(struct.pack("<hh8s8s8sH", 0, 0, b"-", b"-", b"-", s))
        lines.append(struct.pack("<HHHHHHH", a, b, 1 if back < 0 else 4, special, tag, *refs))

    line(0, 1, 0, special=103, tag=trigger_tag)
    line(7, 6, 2, special=11)
    for s in range(3):
        line(2 * s + 1, 2 * s + 3, s)
        line(2 * s + 2, 2 * s, s)
    line(3, 2, 0, 1)
    line(5, 4, 1, 2)
    sector = lambda ceiling, tag: struct.pack("<hh8s8shHH", 0, ceiling, b"FLAT1", b"FLAT1", 160, 0, tag)  # noqa: E731
    things = [struct.pack("<hhhhh", x, 128, 0, kind, 7) for x, kind in ((400, 1), (450, 2007), (800, 2007))]
    write_wad(path, [Lump("MAP01", b""), Lump("THINGS", b"".join(things)), Lump("LINEDEFS", b"".join(lines)), Lump("SIDEDEFS", b"".join(sides)),
                     Lump("VERTEXES", b"".join(struct.pack("<hh", *v) for v in verts)), Lump("SECTORS", sector(128, 0) + sector(0, 5) + sector(128, 0))])
    return str(path)


def test_the_hint_leads_to_the_switch_before_the_barrier(tmp_path):
    wad = barrier_map(tmp_path / "m.wad")
    plain, hint = ExitHint(wad, "MAP01"), ExitHint(wad, "MAP01", switches=True)
    at = lambda h, x, held=0: h.potential(h.locate(x, 128), x, 128, held)  # noqa: E731
    assert plain.switch_sectors == {} and list(hint.switch_sectors) == [SWITCH_BIT] and list(hint.switch_sectors[SWITCH_BIT]) == [1]
    assert at(plain, 500) > at(plain, 100)  # the plain hint pulls towards the shut door
    assert at(hint, 100) > at(hint, 500)  # now the switch comes first
    assert at(hint, 500, SWITCH_BIT) > at(hint, 100, SWITCH_BIT) and at(hint, 500, SWITCH_BIT) == pytest.approx(at(plain, 500))
    assert at(hint, 0.5) == pytest.approx(at(hint, 0.5, SWITCH_BIT), abs=2)  # pressing it pays nothing by itself
    assert at(hint, 800) == at(plain, 800)
    assert hint.start_distance() == pytest.approx(400 + 1088, abs=20)


def test_a_barrier_without_a_switch_keeps_the_plain_hint(tmp_path):
    wad = barrier_map(tmp_path / "m.wad", trigger_tag=9)
    assert ExitHint(wad, "MAP01", switches=True).start_distance() == ExitHint(wad, "MAP01").start_distance()


def test_barriers_stay_open_for_the_hint_once_they_moved():
    env = ShapedDoomEnv(FREEDOOM1, "E1M3", reward={"exit_hint": 0.25, "hint_switches": 1.0}, auto_ticks=True, engine_args="-nomonsters")
    env.reset(seed=0)
    bits = env._hint.switch_sectors
    assert bits and env._moved == 0
    st = env.privileged_state()
    bit, sectors = next(iter(bits.items()))
    up = dict(st, sector_floor=st["sector_floor"].copy())
    up["sector_floor"][sectors] += 64
    assert env._barriers_moved(up) == bit and env._barriers_moved(st) == bit  # a lift that goes back up takes nothing away
    env.reset(seed=1)
    assert env._moved == 0
    env.close()


def test_every_real_reward_setting_is_off_by_default():
    assert shaped.REWARD["hint_switches"] == 0.0
    env = ShapedDoomEnv(FREEDOOM2, "MAP02", reward={"exit_hint": 0.25}, auto_ticks=True)
    assert env._hint.switch_sectors == {} and env.near_exit_range is None
    env.close()


# ---- real maps with fewer monsters, starts near the exit ----

def test_monsters_come_back_with_the_level(tmp_path):
    counts, items, sectors = [], [], []
    for share in (0.0, 0.5, 1.0):
        args = thin_args(FREEDOOM2, "MAP02", share, np.random.default_rng(3), str(tmp_path / "o.wad"))
        env = ShapedDoomEnv(FREEDOOM2, "MAP02", reward={"exit_hint": 0.25}, auto_ticks=True, engine_args=args)
        (tmp_path / "o.wad").unlink(missing_ok=True)  # as the worker does: every later game must still load
        for seed in range(2):
            env.reset(seed=seed)
        counts.append(env._monsters)
        items.append(sum(o.category != "Monster" for o in env._game.get_state().objects))
        sectors.append(len(env.privileged_state()["sector_floor"]))
        env.close()
    assert counts[0] == 0 and 0.25 * counts[2] < counts[1] < 0.75 * counts[2]
    assert len(set(items)) == 1 and len(set(sectors)) == 1  # nothing else of the map changes
    assert vd.DoomGame.__name__ == "DoomGame"


@pytest.mark.parametrize("wad, name", [(FREEDOOM2, "MAP01"), (FREEDOOM2, "MAP15"), (FREEDOOM1, "E4M6")])
def test_near_starts_are_near_and_free_to_move(wad, name):
    env = ShapedDoomEnv(wad, name, reward={"exit_hint": 0.25, "hint_switches": 1.0}, auto_ticks=True, engine_args="-nomonsters")
    env.near_exit_p, env.near_exit_range = 1.0, (100.0, 800.0)
    near = moved = 0
    for seed in range(8):
        env.reset(seed=seed)
        near += 100 <= env.start_dist <= 1600
        a = env.privileged_state()
        step = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
        for _ in range(4):
            if env.step(step)[2]:
                break
        b = env.privileged_state()
        moved += b["finished"] or np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 8
    env.close()
    assert near >= 6 and moved >= 6


# ---- levels with real-map features ----

def test_levels_are_the_same_every_time_and_grow_with_difficulty():
    assert generate_terrain(5, 3) == generate_terrain(5, 3)
    seen = {d: [set(generate_terrain(t, s, d).mechanics.split(",")) for t in range(2, 8) for s in range(20)] for d in (0.0, 1.0)}
    assert set().union(*seen[1.0]) >= {"stairs", "lift", "gate", "ledge", "platform", "notch"}
    assert sum("lift" in m for m in seen[1.0]) > 2 * sum("lift" in m for m in seen[0.0])


def test_the_way_out_never_climbs_a_ledge_and_the_guide_agrees():
    ledges = 0
    for tier in range(2, 8):
        for seed in range(30):
            level = generate_terrain(tier, seed)
            lines, high = level.grid.splitlines(), level.looks["heights"]
            path = solve_path(lines, high)
            for a, b in zip(path, path[1:]):
                if "S" in (lines[a[0]][a[1]], lines[b[0]][b[1]]) or lines[b[0]][b[1]] == "X":
                    continue
                assert high[b[0]][b[1]] - high[a[0]][a[1]] <= 24 or lines[b[0]][b[1]] == "L"
            guide = Subgoals(level.grid, high)
            assert guide.stages and all(path[0] in d for d in guide.dist[:1])
            for d in guide.dist:  # each step towards a goal is one the player can take
                for (r, c), far in d.items():
                    nexts = [n for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if d.get(n, 1e9) == far - 1]
                    if far and lines[r][c] != "S":
                        assert any(lines[y][x] in "XSL" or high[y][x] - high[r][c] <= 24 for y, x in nexts)
            ledges += "ledge" in level.mechanics
    assert ledges > 5


@pytest.mark.parametrize("tier", range(2, 8))
def test_a_scripted_walker_finishes_terrain_levels_in_the_engine(tier, tmp_path):
    for seed in (1, 2, 3):
        level = generate_terrain(tier, seed, combat=0.0)
        path = write_grid_wad(level.grid, tmp_path / f"m{seed}.wad", player_angle=level.player_angle, looks=level.looks)
        env = ShapedDoomEnv(str(path), "MAP01", episode_ticks=level.episode_ticks, reward={"subgoal": 0.05}, subgoal_grid=level.grid,
                            subgoal_heights=level.looks["heights"])
        env.reset(seed=0)
        result = walk(env, level.grid.splitlines(), solve_path(level.grid.splitlines(), level.looks["heights"]))
        assert result["exit_reached"] and env.episode_terms["subgoal"] > 0, (tier, seed)
        env.close()


def test_every_door_and_step_leaves_room_for_the_player():
    blocks = lambda text, kind: [dict(re.findall(r'(\w+) = "?([^;"]+)', line)) for line in text.splitlines() if line.startswith(kind + " ")]  # noqa: E731
    for tier in range(2, 8):
        for seed in range(15):
            level = generate_terrain(tier, seed)
            text = compile_grid(level.grid, looks=level.looks)
            sectors, sides = blocks(text, "sector"), blocks(text, "sidedef")
            for line in blocks(text, "linedef"):
                if "sideback" not in line:
                    continue
                a, b = (sectors[int(sides[int(line[k])]["sector"])] for k in ("sidefront", "sideback"))
                floors, ceilings = [int(s["heightfloor"]) for s in (a, b)], [int(s["heightceiling"]) for s in (a, b)]
                shut = [f == c for f, c in zip(floors, ceilings)]
                if any(shut):
                    assert max(ceilings) - 4 - max(floors) >= 56 and abs(floors[0] - floors[1]) <= 24
                else:
                    assert min(ceilings) - max(floors) >= 56


# ---- the worker and the trainer ----

class Pipe:
    def __init__(self, commands):
        self.commands, self.sent = list(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.pop(0)

    def send(self, msg):
        self.sent.append(msg)


def play(tmp_path, monkeypatch, practice, freedoom=0.0, steps=45):
    games = []

    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "auto_ticks": False, "episode_ticks": 60})
            games.append(self)

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * steps + [("close", None)])
    worker_main(pipe, 0, 1, [0.8] * 7, [0.0] * 4 + [1.0, 0.0, 0.0], 7, str(tmp_path), {"subgoal": 0.05, "exit_hint": 0.25}, freedoom, {}, practice)
    assert all(isinstance(r, list) for r in pipe.sent), pipe.sent[-1]
    return games, [s for reply in pipe.sent[1:] for _o, _r, done, s, _f in reply if done]


@pytest.mark.parametrize("near", [0.0, 1.0])
def test_worker_follows_the_level_of_each_kind(tmp_path, monkeypatch, near):
    maps = ["MAP01"]  # no keys: on others a key the warp cannot pick up may leave only the normal start
    practice = {"ramp": [1.0], "real_level": [0.0, 0.0, 0.5], "near_exit": near, "freedoom_maps": maps}
    games, ends = play(tmp_path, monkeypatch, practice, freedoom=1.0)
    assert ends and all(REAL_KINDS[int(s["real_kind"])] == ("near" if near else "maps") for s in ends)
    if near:
        assert any(s["tier"] == NEAR_TIER for s in ends) and all(s["real_level"] == 0.5 for s in ends)
        assert all(g.near_exit_range == (100.0, 2400.0) for g in games) and any(g._monsters for g in games)
    else:
        assert all(g._monsters == 0 and g.near_exit_p == 0.0 for g in games)
    assert not list(tmp_path.glob("*thin*"))


def test_worker_builds_terrain_levels(tmp_path, monkeypatch):
    _, ends = play(tmp_path, monkeypatch, {"terrain_share": 1.0, "scatter_share": 0.5})
    assert ends and all(s["tier"] == TERRAIN_TIER and s["scatter_tier"] == 5.0 for s in ends)


FLAGS = ["--device", "cpu", "--workers", "1", "--envs-per-worker", "2", "--rollout", "32", "--tiers", "2", "5", "--subgoal", "0.05", "--ramp",
         "--terrain-share", "0.5", "--freedoom-share", "0.5", "--pool-share", "0.3", "--exit-hint", "0.25", "--near-exit", "0.5", "--real-ramp",
         "--hint-switches", "--eval-every", "0", "--save-every", "1", "--epochs", "1"]


def test_the_trainer_raises_a_kind_when_it_wins_and_keeps_the_levels_on_resume(tmp_path, capsys, monkeypatch):
    import doomai.ppo as ppo

    run = tmp_path / "run"
    main(["--run", str(run), *FLAGS, "--max-updates", "1"])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["real_level"] == [0.0] * 3
    ck["difficulty"] = ck["combat"] = [1.0] * 7
    ck["real_level"] = [0.3, 0.1, 0.2]
    torch.save(ck, run / "latest.pt")
    won = [{"start": 1.0, "exit": 1.0, "combat": 0.2, "size": 1.0}] * 100
    settled = ppo.settled_games
    monkeypatch.setattr(ppo, "settled_games", lambda games, *a, **k: won if isinstance(games, ppo.deque) and k == {} and a[1] == 2 and games is not None else settled(games, *a, **k))
    main(["--run", str(run), *FLAGS, "--max-updates", "3", "--resume", str(run / "latest.pt")])
    ck = torch.load(run / "latest.pt", weights_only=False)
    assert ck["real_level"] == [0.3, 0.1, 0.3]  # only the kind whose games were at the level that won
    assert "real maps (near) level -> 0.3 (exit 1.00)" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [["--real-ramp"], ["--ramp", "--real-ramp"], ["--hint-switches"], ["--terrain-share", "1"]])
def test_flags_that_need_others_say_so(flags, tmp_path):
    with pytest.raises(SystemExit):
        main(["--run", str(tmp_path / "run"), *flags])
