"""Observation preprocessing and action decoding (numpy only, no torch).

Shared by the submitted agent, the network and the training workers. Game workers import only this
module, so they do not load PyTorch.
"""

from __future__ import annotations

import numpy as np

from landmarks import (
    CLOCK_FEATURES,
    COARSE_CHANNELS,
    COARSE_VIEW,
    CRUMB_FEATURES,
    MAP_CHANNELS,
    MAP_VIEW,
    NUM_MEMO,
    NUM_SLOTS,
    SLOT_FEATURES,
    LandmarkTracker,
    finite,
)

NUM_RAYS = 64
NUM_HIT_TYPES = 6
MAX_ENTITIES = 32
NUM_ENTITY_FEATURES = 5
NUM_ENTITY_TYPES = 12
NUM_VITALS = 17
NUM_BUTTONS = 9
IMG_SHAPE = (4, 60, 80)

VITAL_SCALE = np.array(
    [100, 100, 7, 50, 200, 50, 50, 300, 1, 1, 1, 1, 1, 1, 16, 16, 16], np.float32
)

HEADS = (("move", 3), ("strafe", 3), ("turn", 3), ("attack", 2), ("use", 2), ("weapon", 2))
HEAD_SIZES = [n for _, n in HEADS]
USE_HEAD = 4
WEAPON_HEAD = 5
USE_COOLDOWN = 8
DOOR_NEAR = 0.2  # ray distance (x1024 units) within which a door counts as "in front"
DOOR_RAYS = np.r_[61:64, 0:4]  # straight ahead +-17 degrees


def door_ahead(rays: np.ndarray) -> np.ndarray:
    """From preprocessed rays (..., 7, 64): is a door or locked door close in front? Pressing USE there
    starts it moving, and a second press would reverse it, so only then is the long cooldown needed."""
    near = rays[..., 0, DOOR_RAYS] < DOOR_NEAR
    door = (rays[..., 1 + 2, DOOR_RAYS] > 0.5) | (rays[..., 1 + 3, DOOR_RAYS] > 0.5)
    return (near & door).any(-1)


def next_use_cooldown(cooldown, pressed, rays, release_only: bool):
    """USE mask state after a decision. USE fires only on a fresh press, so after any press it must be
    released for one decision. With release_only the long cooldown applies only to presses made at a
    door; elsewhere (a switch, a wall) the agent may press again after one decision."""
    cooldown, pressed = np.asarray(cooldown), np.asarray(pressed).astype(bool)
    long = np.full(pressed.shape, USE_COOLDOWN)
    if release_only:
        long = np.where(door_ahead(rays), USE_COOLDOWN, 1)
    return np.where(pressed, long, np.maximum(cooldown - 1, 0))
ATTACK_HEAD = 3
ENEMY_TYPE_IDS = (1, 2, 3)
# Exact monster kinds for the enemy_kind input: 1 + the index here, 0 for anything else. Only add at the end.
ENEMY_KINDS = ("Zombieman", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre", "Cacodemon", "LostSoul", "HellKnight", "BaronOfHell",
               "Revenant", "Fatso", "Arachnotron", "PainElemental", "Archvile", "Cyberdemon", "SpiderMastermind", "WolfensteinSS")
_KIND_ID = {name: i for i, name in enumerate(ENEMY_KINDS, 1)}
FIST_SLOT = 1  # vitals selected_weapon: 1 = fist (or chainsaw), 2 = pistol, ...


def weapon_ok(raw_vitals: np.ndarray) -> np.float32:
    """Weapon mask from vitals: pressing "next weapon" is allowed only with the fist out and ammo in stock,
    so the agent can get a gun back but never puts one away (each switch costs about 7 decisions)."""
    return np.float32(raw_vitals[2] == FIST_SLOT and raw_vitals[4:8].sum() > 0)


def is_enemy(etype: np.ndarray) -> np.ndarray:
    """np.isin(etype, ENEMY_TYPE_IDS), which are consecutive, without its overhead."""
    return (etype >= ENEMY_TYPE_IDS[0]) & (etype <= ENEMY_TYPE_IDS[-1])


def preprocess(obs: dict) -> dict[str, np.ndarray]:
    """One observation -> compact numpy arrays (uint8 image, float32 rest)."""
    rgb = obs["rgb"][::2, ::2]
    depth = obs["depth"][::2, ::2, None]
    image = np.ascontiguousarray(np.concatenate([rgb, depth], axis=2).transpose(2, 0, 1), dtype=np.uint8)
    rays = obs["rays"]
    hit = np.asarray(rays["hit_type"], np.int64).clip(0, NUM_HIT_TYPES - 1)
    ray = np.zeros((1 + NUM_HIT_TYPES, NUM_RAYS), np.float32)
    ray[0] = finite(np.asarray(rays["distance"], np.float32), nan=1.0, posinf=None, neginf=None).clip(0.0, 1.0)
    ray[1 + hit, np.arange(NUM_RAYS)] = 1.0
    ents = obs["visible_entities"]
    feats = finite(np.asarray(ents["features"], np.float32)).clip(-4.0, 4.0)
    etype = np.asarray(ents["entity_type"], np.int64).clip(0, NUM_ENTITY_TYPES - 1)
    emask = np.asarray(ents["mask"], np.float32).clip(0.0, 1.0)
    raw_vitals = finite(np.asarray(obs["vitals"], np.float32))
    vitals = raw_vitals / VITAL_SCALE
    return {
        "image": image,
        "rays": ray,
        "ent_feat": feats,
        "ent_type": etype,
        "ent_mask": emask,
        "vitals": vitals.clip(-10.0, 10.0),
        "attack_ok": np.float32(bool(is_enemy(etype[emask > 0.5]).any())),
        "aim_ok": aim_ok(feats, etype, emask),
        "weapon_ok": weapon_ok(raw_vitals),
    }


AIM_HALF_WIDTH = 32.0  # map units: a monster's radius (20-31) plus a little
AIM_MIN_SPREAD = 0.1  # sideways offset allowed per unit of distance at range (about 6 degrees: shotgun spread)


def aim_ok(feats: np.ndarray, etype: np.ndarray, emask: np.ndarray) -> np.float32:
    """Is some visible enemy on the line of fire? Doom aims up and down for the player but not
    sideways, so a shot at an enemy well off to the side is a wasted round. Uses the enemy's
    forward and sideways offset from the observation; it never turns the player."""
    enemy = (emask > 0.5) & is_enemy(etype)
    if not enemy.any():
        return np.float32(0.0)
    dist = feats[enemy, 0] * 1024.0
    ahead, side = dist * feats[enemy, 2], np.abs(dist * feats[enemy, 1])
    on_line = (ahead > 0) & (side <= np.maximum(AIM_HALF_WIDTH, AIM_MIN_SPREAD * ahead))
    return np.float32(bool(on_line.any()))


SPACE_SECTORS = 8
SPACE_FEATURES = 2 * SPACE_SECTORS + 1


def space(obs: dict) -> np.ndarray:
    """Room around the agent from its 64 rays: for 8 directions (ahead first, then turning left) the
    nearest hit and the mean distance in that 45-degree slice, plus the nearest hit straight ahead.
    The rays hold all of this already; spelled out it is easier to learn 'back away from that wall'."""
    d = finite(np.asarray(obs["rays"]["distance"], np.float32), nan=1.0, posinf=1.0, neginf=1.0).clip(0.0, 1.0)
    n = d.shape[0]
    shifted = np.roll(d, n // (2 * SPACE_SECTORS)).reshape(SPACE_SECTORS, -1)
    ahead = np.r_[d[-1:], d[:2]]
    return np.concatenate([shifted.min(1), shifted.mean(1), [ahead.min()]]).astype(np.float32)


def observe(obs: dict, tracker: LandmarkTracker, action) -> dict[str, np.ndarray]:
    """preprocess() plus landmark slot features; action is the one that led to obs (None after reset)."""
    out = preprocess(obs)
    try:
        out["slots"] = tracker.observe(obs, action)
    except Exception:
        out["slots"] = np.zeros((NUM_SLOTS, SLOT_FEATURES), np.float32)
    try:
        out["crumbs"] = tracker.crumbs()
    except Exception:
        out["crumbs"] = np.zeros(CRUMB_FEATURES, np.float32)
    try:
        out["space"] = space(obs)
    except Exception:
        out["space"] = np.ones(SPACE_FEATURES, np.float32)
    if tracker.level_map is not None:
        try:
            out["map"] = tracker.map_view()
        except Exception:
            out["map"] = np.zeros((MAP_CHANNELS, MAP_VIEW, MAP_VIEW), np.uint8)
    if tracker.use_coarse:
        try:
            out["map_coarse"] = tracker.coarse_view()
        except Exception:
            out["map_coarse"] = np.zeros((COARSE_CHANNELS, COARSE_VIEW, COARSE_VIEW), np.uint8)
    if tracker.use_memo:
        try:
            out["memo"] = tracker.memo()
        except Exception:
            out["memo"] = np.zeros((NUM_MEMO, SLOT_FEATURES), np.float32)
    if tracker.use_clock:
        out["clock"] = tracker.clock()
    if tracker.ent_vel:
        out["ent_vel"] = entity_velocity(obs)
    if tracker.enemy_kind:
        out["enemy_kind"] = enemy_kind(obs)
    if tracker.switches:
        out["switches"] = switches(obs)
    return out


def enemy_kind(obs: dict) -> np.ndarray:
    """(32,) exact kind of each visible enemy (1 + index in ENEMY_KINDS, 0 = not an enemy or unknown), from the names
    ShapedDoomEnv adds; all 0 in a plain game, where only the coarse melee / hitscan / projectile types are known."""
    names = obs.get("enemy_name")
    if names is None:
        return np.zeros(MAX_ENTITIES, np.int64)
    return np.array([_KIND_ID.get(name, 0) for name in names], np.int64)


# The switches in line of sight (config switches): present, distance (x1024 units), sine and cosine of the turn to it, USE would work it
# now, it ends the level, it was pressed before. ShapedDoomEnv adds them (doomai.envs.switches).
NUM_SWITCHES, SWITCH_FEATURES = 4, 7


def switches(obs: dict) -> np.ndarray:
    """(NUM_SWITCHES, SWITCH_FEATURES); all 0 in a plain game, where a switch is just a wall."""
    seen = obs.get("switches")
    return np.zeros((NUM_SWITCHES, SWITCH_FEATURES), np.float32) if seen is None else np.asarray(seen, np.float32)


ENT_VEL_SCALE = 16.0  # units per tic; fireballs fly at 10-20, a rocket at 20, so the clipped features saturate


def entity_velocity(obs: dict) -> np.ndarray:
    """(32, 2) relative forward and sideways velocity of each entity, scaled by 1/16 and clipped at 4."""
    feats = finite(np.asarray(obs["visible_entities"]["features"], np.float32))
    return (feats[:, 3:5] / ENT_VEL_SCALE).clip(-4.0, 4.0).astype(np.float32)


def stack(batch: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([b[k] for b in batch]) for k in batch[0]}


def decode_action(choice: np.ndarray) -> np.ndarray:
    """(B, 5) head choices -> (B, 9) MultiBinary buttons."""
    choice = np.asarray(choice)
    out = np.zeros((choice.shape[0], NUM_BUTTONS), np.int8)
    rows = np.arange(choice.shape[0])
    for head, (lo, hi) in enumerate(((0, 1), (2, 3), (4, 5))):
        c = choice[:, head]
        out[rows[c == 1], lo] = 1
        out[rows[c == 2], hi] = 1
    out[:, 6] = choice[:, 3] == 1
    out[:, 7] = choice[:, 4] == 1
    if choice.shape[1] > WEAPON_HEAD:
        out[:, 8] = choice[:, WEAPON_HEAD] == 1
    return out
