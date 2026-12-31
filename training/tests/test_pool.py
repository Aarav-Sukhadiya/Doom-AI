"""The curated practice pool (doomai.pool): the tick-cap rule, the manifest and its loader, the selection
rules, and a worker playing a pool map."""

import json

import numpy as np
import pytest

from doomai.envs import exithint
from doomai.maps.grid import write_grid_wad
from doomai.pool import manifest as M
from doomai.pool import select as S


# ---- tick caps --------------------------------------------------------------------------------------------
def test_tick_cap_floors_slack_and_ceiling():
    assert M.tick_cap(100, 1) == 2100  # a short walk gets its tier's floor
    assert M.tick_cap(100, 3) == 3150
    assert M.tick_cap(100, 4) == 4200
    assert M.tick_cap(1000, 2) == 4025  # 4 x 1000 rounded up to whole seconds (35 tics)
    assert M.tick_cap(1000, 2) % 35 == 0
    assert M.tick_cap(2100, 1) == M.CAP_MAX == 6300  # never more than 3x the evaluation's cap
    assert M.tick_cap(5000, 4) == M.CAP_MAX


def test_walk_fits_leaves_three_times_the_walk():
    assert M.walk_fits(M.MAX_WALK) and not M.walk_fits(M.MAX_WALK + 1)
    assert M.CAP_MAX / M.MAX_WALK == pytest.approx(M.MIN_SLACK)
    for walk in (50, 700, 1500, M.MAX_WALK):
        assert M.tick_cap(walk, 1) >= M.MIN_SLACK * walk


# ---- manifest loader --------------------------------------------------------------------------------------
def entry(cid, wad, decision="keep", split="train", tier=1, walk=300):
    return {"id": cid, "root": "pool", "file": str(wad), "map": "MAP01", "decision": decision, "reason": "" if decision == "keep" else "walk_failed",
            "split": split if decision == "keep" else None, "tier": tier if decision == "keep" else None,
            "walk_ticks": walk, "ticks": M.tick_cap(walk, tier) if decision == "keep" else None}


def test_pool_maps_filters_split_tier_decision_and_missing_files(tmp_path):
    wad = tmp_path / "a.wad"
    wad.write_bytes(b"PWAD")
    rows = [entry("a", wad), entry("b", wad, split="val", tier=3), entry("c", wad, decision="reject"),
            entry("d", tmp_path / "missing.wad"), entry("e", wad, tier=4)]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"candidates": rows}))
    assert len(M.load_manifest(path)) == 5
    assert [e["id"] for e in M.pool_maps("train", path)] == ["a", "e"]
    assert [e["id"] for e in M.pool_maps("train", path, require_files=False)] == ["a", "d", "e"]
    assert [e["id"] for e in M.pool_maps("train", path, tiers=[4])] == ["e"]
    assert [e["id"] for e in M.pool_maps("all", path)] == ["a", "b", "e"]
    assert M.pool_maps("val", path)[0]["wad"] == str(wad)
    with pytest.raises(ValueError):
        M.pool_maps("test", path)


def test_committed_manifest_is_consistent():
    rows = M.load_manifest()
    kept = [e for e in rows if e["decision"] == "keep"]
    assert 150 <= len(kept) <= 300
    assert len({e["id"] for e in rows}) == len(rows)
    for e in rows:
        assert e["decision"] in ("keep", "reject", "spare")
        if e["decision"] != "keep":
            assert e["reason"]  # every candidate not used says why
    for e in kept:
        assert e["tier"] in (1, 2, 3, 4) and e["split"] in M.SPLITS
        assert M.walk_fits(e["walk_ticks"])
        assert e["ticks"] == M.tick_cap(e["walk_ticks"], e["tier"])
    for split in M.SPLITS:
        assert {e["tier"] for e in kept if e["split"] == split} == {1, 2, 3, 4}
    assert len({e["fingerprint"] for e in kept}) == len(kept)  # no exact duplicates


def test_community_maps_keep_the_realmaps_split():
    """The spec test plays every map realmaps holds out (tier 10) as unseen, and --packs practises on the rest:
    a community map in the pool must be held out exactly when realmaps holds it out, and otherwise train."""
    from doomai.realmaps import held_out

    community = [e for e in M.load_manifest() if e["decision"] == "keep" and e["source"] != "obsidian"]
    assert community
    for e in community:
        assert e["split"] == ("heldout" if held_out(e["map"]) else "train"), e["id"]
    rows = [measured(id=f"pk_MAP{n:02d}", source="pk", map=f"MAP{n:02d}", tier=2) for n in range(1, 21)]
    rows += [measured(id=f"ob{n}", tier=2) for n in range(20)]
    S.split(rows)
    assert [r["split"] for r in rows[:20]] == ["heldout" if n % 5 == 0 else "train" for n in range(1, 21)]
    assert {r["split"] for r in rows[20:]} == {"train", "val", "heldout"}  # Obsidian maps keep the hash split


# ---- selection rules --------------------------------------------------------------------------------------
def measured(**kw):
    r = {"id": "x", "source": "obsidian", "error": None, "sectors": 300, "exits_normal": 1, "exits_secret": 0, "route_found": True,
         "route_length": 3000.0, "route_walk_estimate": 400.0, "walk": {"exit": True, "tics": 600}, "route_monsters": 10,
         "monsters": 20, "monster_hp": 2000, "bosses": 0, "ammo_ratio": 2.0, "keys_needed": [], "route_monster_hp": 1000,
         "route_ammo_damage": 4000, "route_doors": 2, "route_health": 50}
    r.update(kw)
    return r


def test_reject_reasons():
    assert S.reject_reason(measured()) is None
    assert S.reject_reason(measured(error="bad lump")) == "measure_error"
    assert S.reject_reason(measured(sectors=3000)) == "too_many_sectors"
    assert S.reject_reason(measured(exits_normal=0, exits_secret=1)) == "secret_exit_only"
    assert S.reject_reason(measured(route_found=False)) == "no_route"
    assert S.reject_reason(measured(route_walk_estimate=2500.0)) == "route_too_long"
    assert S.reject_reason(measured(walk={"exit": False, "tics": 2801})) == "walk_failed"
    assert S.reject_reason(measured(walk={"exit": True, "tics": 2200})) == "route_too_long"
    assert S.reject_reason(measured(monsters=90)) == "slaughter"
    assert S.reject_reason(measured(bosses=1)) == "slaughter"
    assert S.reject_reason(measured(ammo_ratio=0.3)) == "ammo_starved"
    assert S.reject_reason(measured(monsters=0, route_length=500.0)) == "trivial"


def test_tiers_from_measurements():
    assert S.tier_of(measured(keys_needed=["red", "blue"])) == 4
    assert S.tier_of(measured(keys_needed=["red"], route_monster_hp=3000, route_ammo_damage=4000)) == 4  # outgunned
    assert S.tier_of(measured(keys_needed=["red"], route_monsters=30)) == 4  # gauntlet
    assert S.tier_of(measured(keys_needed=["red"], route_health=0)) == 4  # no health on the way
    assert S.tier_of(measured(keys_needed=["red"], route_monster_hp=200)) == 3
    assert S.tier_of(measured(route_doors=0, route_monsters=20)) == 1
    assert S.tier_of(measured(route_doors=3, route_monsters=20)) == 2  # fights, but doors and rooms to find
    assert S.tier_of(measured()) == 2


# ---- exit hint (ported from real-maps, Boom ranges fixed) ------------------------------------------------
def test_boom_generalized_ranges():
    assert exithint.BOOM_STAIRS == (0x3000, 0x3400)
    assert exithint.BOOM_LOCKED == (0x3800, 0x3C00)
    assert 97 in exithint.STILL and 39 in exithint.STILL  # teleport tags mark landings, not moving sectors


# ---- worker smoke test ------------------------------------------------------------------------------------
class FakeRemote:
    def __init__(self, steps, action):
        self.cmds = [("reset", None)] + [("step", [action])] * steps + [("close", None)]
        self.sent = []

    def recv(self):
        return self.cmds.pop(0)

    def send(self, msg):
        assert not (isinstance(msg, tuple) and msg and msg[0] == "error"), msg
        self.sent.append(msg)


def test_worker_plays_pool_map(tmp_path):
    from doomai.worker import POOL_TIER_BASE, worker_main

    wad = write_grid_wad("##########\n#P......E#\n##########", tmp_path / "pool.wad")
    path = tmp_path / "manifest.json"
    e = entry("tiny", wad, tier=2, walk=60)
    e["ticks"] = 140  # 35 decisions: the episode ends inside the test
    path.write_text(json.dumps({"candidates": [e]}))
    forward = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
    remote = FakeRemote(60, forward)
    practice = {"pool_share": 1.0, "pool_manifest": str(path), "pool_exit_hint": 0.05}
    worker_main(remote, 0, 1, [0.0] * 7, [1, 0, 0, 0, 0, 0, 0], 7, str(tmp_path / "maps"), None, 0.0, practice=practice)
    stats = [out[0][3] for out in remote.sent[1:] if out[0][3] is not None]
    assert stats, "the pool episode never finished"
    assert stats[0]["tier"] == POOL_TIER_BASE + 2 and stats[0]["pool_id"] == "tiny"
    assert stats[0]["exit"] == 1.0  # walking forward reaches the exit in this corridor
    assert stats[0]["cap"] == 140 / 4  # the map's own tick cap


def test_worker_default_has_no_pool(tmp_path):
    from doomai.worker import worker_main

    remote = FakeRemote(3, np.zeros(9, np.int8))
    worker_main(remote, 0, 1, [0.0] * 7, [1, 0, 0, 0, 0, 0, 0], 7, str(tmp_path / "maps"), None, 0.0)
    assert len(remote.sent) == 4


def test_worker_plays_real_pool_map(tmp_path):
    from doomai.realmaps import kill_gated
    from doomai.worker import POOL_TIER_BASE, worker_main

    maps = [e for e in M.pool_maps("train") if not kill_gated(e["wad"], e["map"])]  # the worker leaves the others out
    if not maps:
        pytest.skip("pool WADs not on disk (rebuild with python -m doomai.pool.obsidian)")
    one = tmp_path / "manifest.json"
    first = dict(maps[0])
    first.pop("wad")
    first["ticks"] = 120
    one.write_text(json.dumps({"candidates": [first]}))
    remote = FakeRemote(40, np.array([1, 0, 0, 0, 0, 1, 1, 0, 0], np.int8))
    worker_main(remote, 0, 1, [0.0] * 7, [1, 0, 0, 0, 0, 0, 0], 7, str(tmp_path / "maps"), None, 0.0, practice={"pool_share": 1.0, "pool_manifest": str(one)})
    stats = [out[0][3] for out in remote.sent[1:] if out[0][3] is not None]
    assert stats and stats[0]["tier"] == POOL_TIER_BASE + first["tier"]
    assert "exit_hint" in stats[0]["terms"]  # Obsidian maps are Doom-format: the exit-hint shaping is on


def test_exit_hint_rewards_progress_on_pool_map():
    from doomai.envs.shaped import ShapedDoomEnv
    from doomai.pool.route import Planner
    from doomai.pool.walk import Walker

    maps = [e for e in M.pool_maps("all") if e["source"] == "obsidian" and e["walk_ticks"] < 700]
    if not maps:
        pytest.skip("pool WADs not on disk")
    e = maps[0]
    env = ShapedDoomEnv(e["wad"], e["map"], episode_ticks=e["ticks"], reward={"exit_hint": 0.05}, render_buffers=False)
    try:
        env.reset(seed=0)
        env._game.send_game_command("god")
        env._game.send_game_command("kill monsters")
        walker, hint = Walker(env, Planner(e["wad"], e["map"])), 0.0
        for _ in range(150):
            _obs, _r, term, trunc, info = env.step(walker.act())
            hint += info["reward_terms"].get("exit_hint", 0.0)
            if term or trunc:
                break
        assert hint > 0.5  # following the route toward the exit earns the hint
    finally:
        env.close()
