"""The second level style: rooms scattered over the map, joined by corridors that also form loops, every room with its
own light, heights and textures. A policy trained on one generator's levels alone learns that generator's habits."""

import hashlib
import inspect
import json
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest

import doomai.envs.shaped as shaped
from doom_env import make_env
from doom_env.mapinfo import load_mapinfo
from doomai.envs.shaped import ShapedDoomEnv
from doomai.maps.generate import DIRS, KEYS, solve_path
from doomai.maps.generate import generate_classic as generate
from doomai.maps.grid import compile_grid, write_grid_wad
from doomai.maps.walker import walk
from doomai.worker import worker_main

ENEMIES = "zsidckl"
LOCK = {"R": 129, "B": 130, "Y": 131}
LOCKS = {2: (0,), 3: (1,), 4: (2,), 5: (2,), 6: (2,), 7: (2, 3)}


def scatter(*args, **kwargs):
    from doomai.maps.scatter import generate_scatter

    return generate_scatter(*args, **kwargs)


def room_of(level):
    return {(r, c): k for k, (r0, c0, h, w) in enumerate(level.looks["rooms"]) for r in range(r0, r0 + h) for c in range(c0, c0 + w)}


def corridors(level):
    """The rooms each corridor touches: connected floor outside every room (doors are part of their corridor)."""
    lines, room = level.grid.splitlines(), room_of(level)
    halls = {(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch not in "#X" and (r, c) not in room}
    out = []
    while halls:
        queue, ends = deque([halls.pop()]), []
        while queue:
            r, c = queue.popleft()
            for dy, dx in DIRS.values():
                n = (r + dy, c + dx)
                if n in halls:
                    halls.remove(n)
                    queue.append(n)
                elif n in room and lines[n[0]][n[1]] not in "#X":
                    ends.append(room[n])
        out.append(ends)
    return out


def reach(lines, closed):
    """Every cell the player can walk to with these lock colours shut."""
    start = next((r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "P")
    seen, queue = {start}, deque([start])
    while queue:
        r, c = queue.popleft()
        for dy, dx in DIRS.values():
            n = (r + dy, c + dx)
            if n not in seen and lines[n[0]][n[1]] not in "#" + closed:
                seen.add(n)
                if lines[n[0]][n[1]] != "X":
                    queue.append(n)
    return {lines[r][c] for r, c in seen}


# ---- levels made before this style stay as they were ----

COMPILED = {1: "743b3f8798ba", 2: "feb91577fea0", 3: "a47709dc2fa5", 4: "ec1be8a29f7d", 5: "91cd214ecea5", 6: "89d40c5bd399", 7: "8a6846ec19d1"}


def test_the_compiler_still_writes_every_older_level_byte_for_byte():
    digest = lambda texts: hashlib.sha1("".join(texts).encode()).hexdigest()[:12]  # noqa: E731
    for tier, want in COMPILED.items():
        assert digest(compile_grid(generate(tier, k, 1.0).grid, player_angle=45) for k in range(12)) == want
    mech = (compile_grid(generate(t, k, 1.0, mechanics=True).grid, style_seed=3) for t in range(2, 7) for k in range(12))
    assert digest(mech) == "be165033e8bf"


# ---- layout ----

@pytest.mark.parametrize("tier", range(2, 8))
def test_levels_can_be_finished_and_their_locks_cannot_be_walked_around(tier):
    exits = set()
    for seed in range(60):
        level = scatter(tier, seed, (seed % 5) / 4)
        lines = level.grid.splitlines()
        assert solve_path(lines) is not None and level.grid.count("P") == 1
        assert len(level.locks) in LOCKS[tier] and all(level.grid.count(k) == level.grid.count(KEYS[k]) == 1 for k in level.locks)
        exit_ch = "E" if level.exit_kind == "pad" else "X"
        exits.add(exit_ch)
        assert level.grid.count(exit_ch) == level.grid.count("E") + level.grid.count("X") == 1
        for lock in level.locks:
            behind = reach(lines, lock)
            assert exit_ch not in behind and KEYS[lock] in behind
        assert {ch for line in lines for ch in line} - set("#X") <= reach(lines, "")
        assert 3150 <= level.episode_ticks <= 10500 and level.episode_ticks >= min(10500, 28 * level.shortest_steps)  # as much time per step as normal tier 5 levels
    assert exits == {"E", "X"}


def test_tier_4_keys_are_both_in_the_open_and_the_second_tier_5_key_is_behind_the_first_lock():
    for seed in range(40):
        for tier in (4, 5):
            level = scatter(tier, seed)
            got = reach(level.grid.splitlines(), "RBY") & {KEYS[lock] for lock in level.locks}
            assert len(got) == (2 if tier == 4 else 1), (tier, seed)


def test_every_corridor_joins_two_different_rooms_and_most_levels_have_loops():
    loops = []
    for seed in range(60):
        level = scatter(5, seed)
        halls = corridors(level)
        assert all(len(ends) == 2 and ends[0] != ends[1] for ends in halls)
        loops.append(len(halls) - (len(level.looks["rooms"]) - 1))
    assert min(loops) >= 0 and np.mean([n > 0 for n in loops]) > 0.7


def test_levels_are_repeatable_and_grow_with_difficulty_and_tier():
    assert scatter(5, 3) == scatter(5, 3)
    assert scatter(5, 3).grid != scatter(5, 4).grid != scatter(5, 4, 0.0).grid
    rooms = lambda tier, d: np.mean([len(scatter(tier, s, d).looks["rooms"]) for s in range(40)])  # noqa: E731
    assert rooms(5, 0.0) < rooms(5, 1.0)
    assert [rooms(t, 1.0) for t in range(2, 8)] == sorted(rooms(t, 1.0) for t in range(2, 8))


def test_the_combat_level_changes_the_enemies_and_nothing_about_the_layout():
    count = lambda g, chars: sum(g.count(c) for c in chars)  # noqa: E731
    walls = lambda g: re.sub(r"[^#XEPDRBYrby\n]", ".", g)  # noqa: E731
    for seed in range(30):
        none, some, full = (scatter(5, seed, 1.0, combat=c) for c in (0.0, 0.5, None))
        assert walls(none.grid) == walls(some.grid) == walls(full.grid)
        assert none.player_angle == full.player_angle and none.looks == full.looks
        assert count(none.grid, ENEMIES + "gn") == 0 and count(some.grid, "ckl") == 0
        assert 0 < count(some.grid, ENEMIES) <= count(full.grid, ENEMIES)


def test_extra_ammo_is_added_on_top():
    a, b = scatter(5, 7), scatter(5, 7, extra_ammo=3)
    changed = [(x, y) for x, y in zip(a.grid, b.grid) if x != y]
    assert len(changed) == 3 and all(x == "." and y in "ae" for x, y in changed)


def test_tier_one_is_a_single_arena_and_has_no_scattered_form():
    with pytest.raises(ValueError):
        scatter(1, 0)


# The validation and locked test levels of the test row, compiled. If this changes, results recorded before no longer compare.
TEST_ROW = {"val": "28474bcc0db8", "test": "4eb1a62d25d6"}


@pytest.mark.parametrize("split", ["val", "test"])
def test_the_test_levels_never_change(split):
    from doomai.maps.generate import EVAL_SEED_START, seeds_for
    from doomai.tiers import SCATTER

    levels = [scatter(5, s) for s in seeds_for(split, 25, start=EVAL_SEED_START[SCATTER])]
    text = "".join(compile_grid(level.grid, player_angle=level.player_angle, looks=level.looks) + str(level.episode_ticks) for level in levels)
    assert hashlib.sha1(text.encode()).hexdigest()[:12] == TEST_ROW[split]


# ---- looks ----

def sectors_of(level):
    text = compile_grid(level.grid, looks=level.looks)
    field = lambda line, name: re.search(rf"{name} = \"?([^;\"]+)", line).group(1)  # noqa: E731
    return [{k: field(line, k) for k in ("texturefloor", "heightfloor", "heightceiling", "lightlevel")} for line in text.splitlines() if line.startswith("sector ")]


def test_rooms_differ_in_light_height_and_texture():
    for seed in range(10):
        level = scatter(5, seed)
        got = [s for s in sectors_of(level) if s["heightceiling"] != "0"]
        assert len(got) >= len(level.looks["rooms"]) + len(level.looks["rooms"]) - 1  # each room and corridor is its own area
        for name, least in (("texturefloor", 3), ("heightfloor", 2), ("heightceiling", 3), ("lightlevel", 3)):
            assert len({s[name] for s in got}) >= least, name
        assert all(0 <= int(s["heightfloor"]) <= 24 for s in got)  # a step of 24 units is the highest one can walk up


def test_every_height_difference_has_a_texture_to_show():
    """A step or a lower ceiling without one is drawn as garbage (the hall of mirrors)."""
    blocks = lambda text, kind: [dict(re.findall(r'(\w+) = "?([^;"]+)', line)) for line in text.splitlines() if line.startswith(kind + " ")]  # noqa: E731
    levels = [scatter(5, seed) for seed in range(12)]
    texts = [compile_grid(level.grid, looks=level.looks) for level in levels]
    door = {"rooms": [(1, 1, 1, 2), (1, 4, 1, 3)]}  # a door right between two rooms, which may lie a step higher
    texts += [compile_grid("########\n#P.R.E.#\n########", looks={**door, "seed": seed}) for seed in range(12)]
    steps = 0
    for text in texts:
        sectors, sides = blocks(text, "sector"), blocks(text, "sidedef")
        for line in blocks(text, "linedef"):
            if "sideback" not in line:
                continue
            pair = sides[int(line["sidefront"])], sides[int(line["sideback"])]
            for near, far in (pair, pair[::-1]):
                a, b = sectors[int(near["sector"])], sectors[int(far["sector"])]
                if int(b["heightfloor"]) > int(a["heightfloor"]):
                    steps += 1
                    assert near["texturebottom"] != "-", line
                if int(b["heightceiling"]) < int(a["heightceiling"]):
                    assert near["texturetop"] != "-", line
    assert steps > 20


def test_looks_do_not_cover_lifts_gates_and_teleporters():
    with pytest.raises(ValueError):
        compile_grid("#####\n#P=L#\n#####", looks={"seed": 1, "rooms": [(1, 1, 1, 3)]})


@pytest.mark.parametrize("tier", range(2, 8))
def test_a_scripted_walker_finishes_the_level_in_the_engine(tier, tmp_path):
    for seed in (1, 2):
        level = scatter(tier, seed)
        grid = re.sub("[zscidkl]", ".", level.grid)
        path = write_grid_wad(grid, tmp_path / f"m{seed}.wad", player_angle=level.player_angle, looks=level.looks)
        assert sorted(v for v in load_mapinfo(path, "MAP01").door_sectors.values() if v) == sorted(LOCK[c] for c in level.locks)
        env = make_env(str(path), "MAP01", episode_ticks=level.episode_ticks)
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        result = walk(env, grid.splitlines(), solve_path(grid.splitlines()))
        env.close()
        assert result["exit_reached"], (tier, seed)


def test_every_way_through_can_be_walked():
    """Doom lets a player (56 units tall) step up 24 units at most; an open door stops 4 units below the lowest ceiling beside it."""
    blocks = lambda text, kind: [dict(re.findall(r'(\w+) = "?([^;"]+)', line)) for line in text.splitlines() if line.startswith(kind + " ")]  # noqa: E731
    doors = 0
    for tier in range(2, 8):
        for seed in range(25):
            level = scatter(tier, seed)
            text = compile_grid(level.grid, looks=level.looks)
            sectors = [{k: v if k.startswith("tex") else int(v) for k, v in s.items()} for s in blocks(text, "sector")]
            sides, beside = blocks(text, "sidedef"), {}
            for line in blocks(text, "linedef"):
                if "sideback" not in line:
                    continue
                a, b = (int(sides[int(line[k])]["sector"]) for k in ("sidefront", "sideback"))
                assert abs(sectors[a]["heightfloor"] - sectors[b]["heightfloor"]) <= 24
                closed = [s for s in (a, b) if sectors[s]["heightceiling"] == 0]
                if closed:
                    beside.setdefault(closed[0], []).append(sectors[a + b - closed[0]])
                else:
                    assert min(sectors[s]["heightceiling"] for s in (a, b)) - max(sectors[s]["heightfloor"] for s in (a, b)) >= 56
            for around in beside.values():
                doors += 1
                assert len(around) == 2 and min(s["heightceiling"] for s in around) - 4 - max(s["heightfloor"] for s in around) >= 56
    assert doors > 200


def test_keys_locks_and_the_exit_pay_on_a_full_playthrough(tmp_path):
    """The walker plays the level in the training environment: every reward the layout holds is paid once, and the critic's
    route leads from goal to goal."""
    level = scatter(5, 2, combat=0.0)
    path = write_grid_wad(level.grid, tmp_path / "m.wad", player_angle=level.player_angle, looks=level.looks)
    env = ShapedDoomEnv(str(path), episode_ticks=level.episode_ticks, reward={"subgoal": 0.05}, subgoal_grid=level.grid)
    env.reset(seed=0)
    seen, last, step = [], {}, env.step

    def watched(action):
        out = step(action)
        if not (out[2] or out[3]):
            t = dict(zip(shaped.TRUTH, env.true_state().tolist()))
            assert all(-1.001 <= v <= 4 for v in t.values())
            goal = next((k for k in ("want_key", "want_lock", "want_exit") if t[k]), None)
            if goal and (not seen or seen[-1] != goal):
                seen.append(goal)
        last.update(out[4])
        return out

    env.step = watched
    result = walk(env, level.grid.splitlines(), solve_path(level.grid.splitlines()))
    env.close()
    stats, terms = last["episode_stats"], last["episode_terms"]
    assert result["exit_reached"] and stats["exit"] == 1 and stats["keys"] == 2 and stats["locks"] == stats["locks_opened"] == 2
    assert terms["key"] == pytest.approx(6) and terms["locked_door"] == pytest.approx(6) and terms["exit"] > 25 and terms["subgoal"] > 0
    assert seen == ["want_key", "want_lock", "want_key", "want_lock", "want_exit"]


# ---- practice ----

class Pipe:
    def __init__(self, commands):
        self.commands, self.sent = list(commands), []

    def recv(self):
        if not self.commands:
            raise EOFError
        return self.commands.pop(0)

    def send(self, msg):
        self.sent.append(msg)


def play_worker(tmp_path, monkeypatch, tier, practice):
    grids = []

    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            grids.append(kwargs["subgoal_grid"])
            super().__init__(*args, **dict(kwargs, episode_ticks=40))

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((1, 9), np.int8))] * 22 + [("close", None)])
    worker_main(pipe, 0, 1, [0.8] * 7, [float(t == tier) for t in range(1, 8)], 7, str(tmp_path), {"subgoal": 0.05}, 0.0, {}, practice)
    return grids, [s for reply in pipe.sent[1:] for _o, _r, done, s, _f in reply if done]


@pytest.mark.parametrize("tier, scattered", [(5, True), (1, False)])
def test_worker_builds_scattered_levels_of_the_drawn_tier(tmp_path, monkeypatch, tier, scattered):
    from doomai.tiers import SCATTER

    _, ends = play_worker(tmp_path, monkeypatch, tier, {"scatter_share": 1.0})
    assert ends and all(s["tier"] == (SCATTER if scattered else tier) for s in ends)
    if scattered:
        assert all(s["scatter_tier"] == 5.0 and s["level_enemies"] > 0 and s["sectors"] >= 1 for s in ends)


def test_worker_builds_the_normal_levels_when_it_is_off(tmp_path, monkeypatch):
    from doomai.maps.generate import generate as tiers

    asked = []
    monkeypatch.setattr("doomai.maps.generate.generate", lambda *a, **k: asked.append((a, k)) or tiers(*a, **k))
    off, _ = play_worker(tmp_path / "off", monkeypatch, 5, {"scatter_share": 0.0})
    assert len(asked) >= 3 and off[:3] == [tiers(*a, **k).grid for a, k in asked[:3]]
    absent, _ = play_worker(tmp_path / "absent", monkeypatch, 5, {})
    assert absent[:3] == off[:3]  # no random draw is spent on it


def test_practice_uses_training_seeds_and_the_tiers_own_settings(tmp_path, monkeypatch):
    import doomai.maps.scatter as module
    from doomai.maps.generate import split_of

    asked, real = [], module.generate_scatter

    def recorded(tier, seed, **kwargs):
        asked.append((tier, seed, kwargs))
        return real(tier, seed, **kwargs)

    monkeypatch.setattr(module, "generate_scatter", recorded)
    pipe = Pipe([("reset", None)] + [("step", np.zeros((4, 9), np.int8))] * 3 + [("close", None)])
    difficulty, combat = [0, 0, 0, 0, 0.5, 0, 0], [0, 0, 0, 0, 0.6, 0, 0]
    worker_main(pipe, 0, 4, difficulty, [0, 0, 0, 0, 1.0, 0, 0], 7, str(tmp_path), {"subgoal": 0.05}, 0.0, {}, {"scatter_share": 1.0, "gauntlet_ammo": 2}, combat)
    assert len(asked) >= 4 and all(t == 5 and split_of(s) == "train" for t, s, _ in asked)
    assert all(k["combat"] == 0.6 and k["extra_ammo"] == 2 and 0 <= k["difficulty"] <= 1 for *_, k in asked)
    assert np.mean([k["difficulty"] for *_, k in asked]) == pytest.approx(0.5, abs=0.2)


def test_about_the_asked_share_of_practice_is_scattered(tmp_path, monkeypatch):
    import doomai.maps.generate as g
    import doomai.maps.scatter as module

    tiny, built = g.generate(2, 0, 0.0, combat=0.0), []
    monkeypatch.setattr(module, "generate_scatter", lambda *a, **k: built.append("scatter") or tiny)
    monkeypatch.setattr(g, "generate", lambda *a, **k: built.append("tree") or tiny)
    monkeypatch.setattr(shaped, "ShapedDoomEnv", lambda *a, **k: type("Unplayed", (), {"close": lambda self: None})())
    worker_main(Pipe([("close", None)]), 0, 400, [1.0] * 7, [0, 0, 0, 0, 1.0, 0, 0], 7, str(tmp_path), {"subgoal": 0.05}, 0.0, {}, {"scatter_share": 0.3})
    assert len(built) == 400 and built.count("scatter") / 400 == pytest.approx(0.3, abs=0.08)


# ---- testing ----

def areas_in(wad):
    return Path(wad).read_bytes().count(b"sector {")


class InProcessPool:
    """Runs the pool's jobs here, one after the other, so that a test can shorten the games."""

    def __init__(self, procs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def map(self, f, jobs, chunksize=1):
        return [f(job) for job in jobs]


def fake_context(kind):
    return type("Context", (), {"Pool": InProcessPool})



def test_validation_and_the_spec_test_play_it_beside_the_score(monkeypatch):
    from doomai import evaluate, spec_test
    from doomai.maps.generate import EVAL_SEED_START
    from doomai.tiers import SCATTER

    assert not any(SCATTER in kinds for kinds in evaluate.SCORE_WEIGHT) and SCATTER not in spec_test.TIER_WEIGHT
    caps, areas = [], []

    class Short(ShapedDoomEnv):
        def __init__(self, *args, **kwargs):
            caps.append(kwargs["episode_ticks"])
            areas.append(areas_in(args[0]))
            super().__init__(*args, **dict(kwargs, episode_ticks=200))

    monkeypatch.setattr(shaped, "ShapedDoomEnv", Short)
    seed = EVAL_SEED_START[SCATTER]
    r = evaluate._run((SCATTER, seed, "", False, None))
    s = spec_test.play((SCATTER, seed, "", None))
    assert r["tier"] == s["tier"] == SCATTER and caps == [scatter(5, seed).episode_ticks] * 2
    assert min(areas) >= 2 * len(scatter(5, seed).looks["rooms"]) - 1  # drawn with its looks: each room and corridor is an area
    assert evaluate.row_name(SCATTER) == "scatter" and evaluate.row_name(12) == "pool_t2" and evaluate.row_name(8) == "freedoom2"
    assert spec_test.summarise([s])["tiers"][str(SCATTER)]["maps"] == 1


def test_validation_reports_scattered_levels_without_changing_the_score(monkeypatch):
    from doomai import evaluate
    from doomai.maps.generate import split_of

    played = []

    def game(job, temperature=None):
        played.append((job[0], job[1], temperature))
        return {"tier": job[0], "exit": float(job[0] != 18), "dead": 0.0, "kills": 1, "sectors": 3, "keys": 0, "doors_opened": 0, "steps": 9}

    monkeypatch.setattr(evaluate, "_run", game)
    monkeypatch.setattr(evaluate.mp, "get_context", fake_context)
    without, _ = evaluate.evaluate("w", per_tier=2, tiers=(1, 5))
    assert "scatter" not in without and {t for t, *_ in played} == {0, 1, 5}
    played.clear()
    summary, _ = evaluate.evaluate("w", per_tier=2, tiers=(1, 5), scatter=3, temperature=0.35)
    seeds = [s for t, s, _ in played if t == 18]
    assert summary["scatter"]["n"] == 3 and summary["scatter"]["exit"] == 0 and summary["score"] == without["score"]
    assert len(set(seeds)) == 3 and all(split_of(s) == "val" and s >= 70_000 for s in seeds)
    assert {temp for *_, temp in played} == {0.35}


def test_the_full_spec_test_adds_25_locked_levels_beside_the_total(tmp_path, monkeypatch):
    from doomai import realmaps, spec_test
    from doomai.maps.generate import split_of

    played = []

    def game(job, temperature=None):
        played.append((job[0], job[1], temperature))
        r = {"tier": job[0], "tics": 100, "ticks": 1000, "exit": job[0] == 18, "dead": False, "health": 100, "kills": 0, "keys": 0, "doors": 0,
             "locked": 0, "areas": 0, "stopped": False, "worst_act_ms": 1.0, "compute_s": 1.0, "budget_s": 10.0}
        return dict(r, points=spec_test.points(r))

    monkeypatch.setattr(spec_test, "play", game)
    monkeypatch.setattr(spec_test.mp, "get_context", fake_context)
    monkeypatch.setattr(realmaps, "test_maps", lambda n: [])
    full = json.loads(spec_test.run_one(Path("runs/r/model_u5.pt"), 1, 2, tmp_path, temperature=0.35).read_text())
    seeds = [s for t, s, _ in played if t == 18]
    assert len(set(seeds)) == 25 and all(split_of(s) == "test" for s in seeds)
    assert full["summary"]["tiers"]["18"]["exit_rate"] == 1 and full["summary"]["total"] == 0  # only scattered levels were won
    assert full["temperature"] == 0.35 and {temp for *_, temp in played} == {0.35}
    played.clear()
    quick = json.loads(spec_test.run_one(Path("runs/r/model_u5.pt"), 1, 2, tmp_path, quick=True).read_text())
    assert not [t for t, *_ in played if t == 18] and "temperature" not in quick


def test_the_background_validation_the_trainer_starts_is_one_evaluate_accepts(tmp_path, monkeypatch):
    """The trainer throws that process's output away, so a wrong flag would only show as validation scores that never come."""
    import doomai.ppo as ppo
    from doomai import evaluate

    commands, asked, names = [], [], list(inspect.signature(evaluate.evaluate).parameters)

    class Started:
        def __init__(self, command, **kwargs):
            commands.append(command)

        def poll(self):
            return None

    monkeypatch.setattr(ppo.subprocess, "Popen", Started)
    ppo.main(["--run", str(tmp_path / "run"), "--device", "cpu", "--workers", "1", "--envs-per-worker", "1", "--rollout", "32", "--tiers", "2", "--epochs", "1",
              "--max-updates", "1", "--eval-every", "1", "--eval-per-tier", "7", "--scatter-share", "0.5"])
    (command,) = commands
    monkeypatch.setattr(sys, "argv", command[command.index("doomai.evaluate") :])
    monkeypatch.setattr(evaluate, "evaluate", lambda *args: asked.append(args) or ({}, []))
    evaluate.main()
    given = dict(zip(names, asked[0]))
    assert given["scatter"] == given["per_tier"] == 7 and given["split"] == "val" and given["temperature"] is None


def test_the_watch_tool_shows_the_level_with_its_looks(tmp_path, monkeypatch):
    from doomai import watch

    shown = []

    def play(agent, wad, *args):
        shown.append(areas_in(wad))
        raise KeyboardInterrupt  # seen enough

    monkeypatch.setattr(watch, "OUT", tmp_path)
    monkeypatch.setattr(watch, "load_agent", lambda *args: None)
    monkeypatch.setattr(watch, "play", play)
    monkeypatch.setattr(sys, "argv", ["watch", "--tier", "18", "--seed", "0", "--no-window"])
    with pytest.raises(KeyboardInterrupt):
        watch.main()
    assert shown[0] >= 13  # at least 7 rooms and the 6 corridors that join them


def test_trainer_names_the_scattered_practice_row():
    from doomai.ppo import STAT_TIERS, status_part
    from doomai.tiers import SCATTER

    assert SCATTER in STAT_TIERS
    game = {"exit": 1.0, "dead": 0.0}
    assert status_part(SCATTER, [game], [1.0] * 7, None) == "scatter:exit=1.00/dead=0.00"


def refused(monkeypatch, capsys, tmp_path, *flags):
    """What the trainer says when it turns these flags down. Its game workers are replaced by an error, so if the check is ever
    missing the test fails at once instead of starting a real run."""
    import doomai.ppo as ppo

    def start(*args, **kwargs):
        raise AssertionError("the trainer went ahead and started")

    monkeypatch.setattr(ppo, "Workers", start)
    with pytest.raises(SystemExit):
        ppo.main(["--run", str(tmp_path / "run"), "--device", "cpu", "--max-updates", "1", *flags])
    return capsys.readouterr().err


@pytest.mark.parametrize("share", ["1", "40", "-0.1"])
def test_the_trainer_refuses_a_share_that_would_freeze_the_curriculum(monkeypatch, capsys, tmp_path, share):
    """Scattered games do not count toward their tier, so with nothing else to play its difficulty would never rise."""
    assert "--scatter-share must be at least 0 and below 1" in refused(monkeypatch, capsys, tmp_path, "--scatter-share", share)
