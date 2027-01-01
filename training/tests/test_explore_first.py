"""Explore-first curriculum (combat level in the generator) and the weapon-button mask."""

import numpy as np
import pytest
import torch

from doomai.maps.generate import HARD, WEAK
from doomai.maps.generate import generate_classic as generate
from doomnet import DoomNet, observe, sample, stack
from doomobs import WEAPON_HEAD, weapon_ok
from doom_env import spaces as S
from landmarks import LandmarkTracker

ENEMIES = "zsidckl"
WEAPON_PICKUPS = "gn"


def count(grid: str, chars: str) -> int:
    return sum(grid.count(c) for c in chars)


@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_combat_none_and_one_are_the_normal_level(tier):
    for seed in range(5):
        normal = generate(tier, seed, difficulty=1.0)
        assert generate(tier, seed, difficulty=1.0, combat=None).grid == normal.grid
        assert generate(tier, seed, difficulty=1.0, combat=1.0).grid == normal.grid


@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_combat_zero_has_no_enemies_and_no_weapon_pickups(tier):
    for seed in range(10):
        level = generate(tier, seed, difficulty=1.0, combat=0.0)
        assert count(level.grid, ENEMIES) == 0
        assert count(level.grid, WEAPON_PICKUPS) == 0


@pytest.mark.parametrize("tier", [1, 3, 4])
def test_low_combat_has_few_weak_enemies(tier):
    for seed in range(10):
        level = generate(tier, seed, difficulty=1.0, combat=0.1)
        kinds = {c for c in level.grid if c in ENEMIES}
        assert kinds <= set(WEAK)
        assert 1 <= count(level.grid, ENEMIES) <= count(generate(tier, seed, difficulty=1.0).grid, ENEMIES)


def test_hard_enemies_only_from_the_hard_combat_level():
    hard_low = sum(count(generate(4, s, difficulty=1.0, combat=0.6).grid, "".join(HARD)) for s in range(15))
    hard_high = sum(count(generate(4, s, difficulty=1.0, combat=0.8).grid, "".join(HARD)) for s in range(15))
    assert hard_low == 0 and hard_high > 0


def vitals(weapon: int, bullets: float, shells: float = 0.0) -> np.ndarray:
    v = np.zeros(17, np.float32)
    v[2], v[4], v[5] = weapon, bullets, shells
    return v


def test_weapon_ok_only_with_fist_and_ammo():
    assert weapon_ok(vitals(1, 50)) == 1.0
    assert weapon_ok(vitals(1, 0, 4)) == 1.0
    assert weapon_ok(vitals(1, 0)) == 0.0
    assert weapon_ok(vitals(2, 50)) == 0.0
    assert weapon_ok(vitals(3, 0, 8)) == 0.0


def test_weapon_mask_blocks_the_press_only_when_present_and_blocked():
    net = DoomNet(weapon=True).eval()
    x = {k: torch.from_numpy(v) for k, v in stack([observe(S.observation_space().sample(), LandmarkTracker(), None) for _ in range(8)]).items()}
    x["weapon_ok"] = torch.zeros(8)
    with torch.no_grad():
        net.weapon.bias.copy_(torch.tensor([-5.0, 5.0]))
        masked, _, _ = net(x, torch.zeros(8, 9), net.initial_state(8), torch.ones(8))
        x["weapon_ok"] = torch.ones(8)
        allowed, _, _ = net(x, torch.zeros(8, 9), net.initial_state(8), torch.ones(8))
        x.pop("weapon_ok")
        free, _, _ = net(x, torch.zeros(8, 9), net.initial_state(8), torch.ones(8))
    assert (sample(masked)[:, WEAPON_HEAD] == 0).all()
    assert (sample(allowed, greedy=True)[:, WEAPON_HEAD] == 1).all()
    assert (sample(free, greedy=True)[:, WEAPON_HEAD] == 1).all()
