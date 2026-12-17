"""The learner's maths: GAE, bootstrapping at the tick cap, return scaling, --init's Adam carry-over, and that
every input branch --init may add starts as a no-op."""

import copy
import numpy as np
import pytest
import torch

from doom_env import spaces as S
from doomai.ppo import NEW_BRANCH_PREFIXES, RunningStd, carry_over, gae

from doomnet import DoomNet, observe, stack
from landmarks import LandmarkTracker

OLD = {"slots": True, "crumbs": True, "map": True, "weapon": True, "space": True, "entity_range": 4.0}
ALL_ON = dict(OLD, coarse_map=True, memo=True, clock=True, ent_vel=True, teleport=True)


def _rollout(seed: int, T: int = 12, B: int = 3):
    g = torch.Generator().manual_seed(seed)
    rewards, values = torch.randn(T, B, generator=g), torch.randn(T, B, generator=g)
    dones = (torch.rand(T, B, generator=g) < 0.2).float()
    return rewards, values, dones, torch.randn(B, generator=g)


def test_gae_with_lambda_one_is_the_discounted_return_minus_the_value():
    rewards, values, dones, last = _rollout(0)
    gamma = 0.9
    adv, ret = gae(rewards, values, dones, last, gamma, 1.0)
    T, B = rewards.shape
    for b in range(B):
        for t in range(T):
            g, k, scale = 0.0, t, 1.0
            while True:
                g += scale * float(rewards[k, b])
                if dones[k, b]:
                    break
                scale *= gamma
                if k == T - 1:
                    g += scale * float(last[b])
                    break
                k += 1
            assert float(ret[t, b]) == pytest.approx(g, abs=1e-5)
            assert float(adv[t, b]) == pytest.approx(g - float(values[t, b]), abs=1e-5)


def test_gae_with_lambda_zero_is_the_one_step_td_error():
    rewards, values, dones, last = _rollout(1)
    gamma = 0.95
    adv, _ = gae(rewards, values, dones, last, gamma, 0.0)
    nxt = torch.cat([values[1:], last[None]])
    assert torch.allclose(adv, rewards + gamma * nxt * (1 - dones) - values, atol=1e-6)


def test_tick_cap_bootstrap_equals_carrying_on_with_the_cut_value():
    """ppo.py marks a tick-cap cut as done and adds gamma * V(last observation) to its reward; that must give the
    same advantages as if the episode had simply continued into a state worth V(last observation)."""
    rewards, values, _, _ = _rollout(2, T=8, B=1)
    gamma, lam, v_fin = 0.998, 0.95, torch.tensor([1.7])
    cut = torch.zeros(8, 1)
    cut[-1] = 1.0
    boot = torch.zeros(8, 1)
    boot[-1] = gamma * v_fin
    a_cut, r_cut = gae(rewards + boot, values, cut, torch.tensor([123.0]), gamma, lam)
    a_on, r_on = gae(rewards, values, torch.zeros(8, 1), v_fin, gamma, lam)
    assert torch.allclose(a_cut, a_on, atol=1e-5) and torch.allclose(r_cut, r_on, atol=1e-5)


def test_running_std_matches_the_pooled_variance():
    rng = np.random.default_rng(0)
    batches = [rng.normal(3.0, 2.0, size=n) for n in (56, 56, 7, 200, 1)]
    rs = RunningStd()
    for x in batches:
        rs.update(x)
    pooled = np.concatenate(batches)
    assert rs.mean == pytest.approx(pooled.mean(), rel=1e-4)
    assert rs.std == pytest.approx(pooled.std(), rel=1e-4)


def _stepped(net):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    return opt


def test_init_carries_adam_moments_over_to_the_old_parameters_only():
    torch.manual_seed(0)
    old = DoomNet.from_config(OLD)
    old_opt = _stepped(old)
    new = DoomNet.from_config(ALL_ON)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing
    opt = torch.optim.Adam(new.parameters(), lr=5e-5)
    carry_over(new, opt, {"optimizer": old_opt.state_dict()}, set(missing))
    old_params = dict(old.named_parameters())
    for name, p in new.named_parameters():
        if name in missing:
            assert p not in opt.state, name
        else:
            assert torch.equal(opt.state[p]["exp_avg"], old_opt.state[old_params[name]]["exp_avg"]), name
            assert torch.equal(opt.state[p]["exp_avg_sq"], old_opt.state[old_params[name]]["exp_avg_sq"]), name
    assert opt.param_groups[0]["lr"] == 5e-5  # the learning rate given now, not the saved one
    for p in new.parameters():
        p.grad = torch.randn_like(p)
    opt.step()  # every moment has the right shape


def test_init_starts_adam_fresh_when_the_saved_state_does_not_line_up():
    big = DoomNet.from_config(ALL_ON)
    big_opt = _stepped(big)
    small = DoomNet.from_config(OLD)
    opt = torch.optim.Adam(small.parameters(), lr=1e-4)
    carry_over(small, opt, {"optimizer": big_opt.state_dict()}, set())
    assert not opt.state


@pytest.mark.parametrize("flag", ["slots", "crumbs", "map", "space", "coarse_map", "memo", "clock", "ent_vel"])
def test_each_new_input_branch_starts_as_a_no_op(flag):
    """Adding any one branch to a trained network must not change its choices or values until it learns, and
    --init must accept every parameter it adds."""
    torch.manual_seed(3)
    base = DoomNet.from_config({}).eval()
    with torch.no_grad():
        for p in base.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    new = DoomNet.from_config({flag: True}).eval()
    missing, unexpected = new.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith(NEW_BRANCH_PREFIXES) for k in missing), missing
    tracker = LandmarkTracker.from_config({flag: True})
    space = S.observation_space()
    obs = [observe(space.sample(), tracker, None)] + [observe(space.sample(), tracker, np.ones(9, np.int8)) for _ in range(5)]
    x = {k: torch.from_numpy(v) for k, v in stack(obs).items()}
    if "memo" in x:
        x["memo"][..., 0] = 1.0  # valid remembered things, so the memo branch really runs
    prev, h, allowed = torch.zeros(6, 9), torch.randn(6, base.hidden), torch.ones(6)
    with torch.no_grad():
        a, b = base(x, prev, h, allowed), new(x, prev, h, allowed)
    for u, v in zip(a, b):
        assert torch.equal(u, v)


def test_pack_tier_summary_logs_to_tensorboard(tmp_path):
    """Community-pack games carry a pack (and skill): the summary then breaks results down per pack for the
    dashboard. Those breakdowns are not scalars; TensorBoard logging must skip them, not crash the run."""
    from torch.utils.tensorboard import SummaryWriter

    from doomai.ppo import tier_scalars, tier_summary

    game = {"exit": 0.0, "dead": 1.0, "steps": 300, "cap": 2100, "keys": 0.0, "sectors": 8.0, "kills": 2.0, "terms": {"exit_hint": 0.5}}
    hist = [dict(game, pack="scythe", skill=3), dict(game, pack="requiem", skill=4, exit=1.0, dead=0.0)]
    summary = tier_summary(hist)
    assert isinstance(summary["by_pack"], dict) and isinstance(summary["by_skill"], dict)
    scalars = tier_scalars(summary)
    assert "by_pack" not in scalars and "terms" not in scalars and scalars["games"] == 2.0
    w = SummaryWriter(str(tmp_path))
    for key, v in scalars.items():
        w.add_scalar(f"packs/{key}", v, 5)
    w.close()


def test_combat_raise_counts_only_games_at_the_current_level():
    """Games still running when a tier's combat level rises finish later at the old, easier level; they must not
    decide the next raise (scratch1 went 0.5 -> 0.6 -> 0.7 in two updates and tier 4 fell from 80% to 33% exits)."""
    from doomai.ppo import explore_first_step

    difficulty, combat = [1.0] * 4, [1.0, 1.0, 1.0, 0.6]
    old = [{"exit": 1.0, "combat": 0.5}] * 60
    assert explore_first_step(old + [{"exit": 1.0, "combat": 0.6}] * 10, 3, difficulty, combat, 0.8, 0.8, 0.1, 50) is None
    assert combat[3] == 0.6
    now = [{"exit": 1.0, "combat": 0.6}] * 45 + [{"exit": 0.0, "combat": 0.6}] * 5
    assert explore_first_step(old + now, 3, difficulty, combat, 0.8, 0.8, 0.1, 50) == "combat -> 0.7 (exit 0.90)"
    assert combat[3] == 0.7
    failing = [{"exit": 0.0, "combat": 0.7}] * 50
    assert explore_first_step(failing, 3, difficulty, combat, 0.8, 0.8, 0.1, 50) == "combat -> 0.65 (exit 0.00)"
    assert combat[3] == 0.65


def test_layout_raise_unchanged_by_the_combat_filter():
    from doomai.ppo import explore_first_step

    difficulty, combat = [0.3, 1.0, 1.0, 1.0], [0.0] * 4
    games = [{"exit": 1.0, "combat": 0.0}] * 30
    assert explore_first_step(games[:29], 0, difficulty, combat, 0.8, 0.8, 0.1, 50) is None
    assert explore_first_step(games, 0, difficulty, combat, 0.8, 0.8, 0.1, 50) == "layout -> 0.4 (exit 1.00, no enemies)"
    assert difficulty[0] == 0.4 and combat[0] == 0.0


def test_curriculum_ignores_quick_exits_until_timeouts_could_have_ended():
    """Right after a resume or a level change the first games to end are quick exits (tier 1 exits end at about a
    third of the tick cap, timeouts at the cap), so judging the first finishers read 86% exits as 100%."""
    from doomai.ppo import explore_first_step, settled_games

    longest = 4.0
    # 86% exit, games start every 0.02 updates from update 100; exits last 1 update, timeouts 4.
    games = [{"start": 100 + k * 0.02, "exit": float(k % 50 >= 7), "combat": 0.0} for k in range(1000)]
    end = lambda g: g["start"] + (1.0 if g["exit"] else 4.0)
    ended_by = lambda now: sorted((g for g in games if end(g) <= now), key=end)
    early = ended_by(103.5)  # what the old rule saw: the first finishers
    assert len(early) >= 50 and sum(g["exit"] for g in early[:50]) / 50 == 1.0
    assert settled_games(early, 100.0, 104.0, longest) == []  # nothing has had a full tick cap yet
    later = ended_by(112.0)
    sample = settled_games(later, 100.0, 112.0, longest)
    assert len(sample) == 100 and abs(sum(g["exit"] for g in sample) / 100 - 0.86) < 0.03
    difficulty, combat = [1.0] * 7, [0.0] * 7
    assert explore_first_step(sample, 0, difficulty, combat, 0.8, 0.9, 0.1, 100) is None and combat[0] == 0.0


def test_settled_games_window_rules():
    from doomai.ppo import settled_games

    games = [{"start": s, "exit": 1.0} for s in (9.5, 10.0, 11.0, 12.0, 15.5)]
    assert [g["start"] for g in settled_games(games, 10.0, 16.0, 4.0)] == [10.0, 11.0, 12.0]  # before since / too recent
    assert [g["start"] for g in settled_games(games[::-1], 10.0, 16.0, 4.0, window=2)] == [11.0, 12.0]  # latest by start


def test_tier_wait_is_short_for_small_tiers_and_covers_sampled_levels():
    from doomai.maps.generate import MAX_EPISODE_TICKS, generate
    from doomai.ppo import tier_wait

    assert 5 < tier_wait(1, 128) < 6 and tier_wait(7, 128) == MAX_EPISODE_TICKS / 4 / 128
    assert all(tier_wait(t, 128) <= tier_wait(t + 1, 128) for t in range(1, 7))
    for tier in range(1, 8):  # seeds outside the sample the table was measured on
        for seed in range(90000, 90020):
            ticks = generate(tier, seed, difficulty=1.0, mechanics=2 <= tier <= 6, combat=0.0).episode_ticks
            assert ticks / 4 / 128 <= tier_wait(tier, 128), (tier, seed, ticks)


def test_upgrade_rate_counts_only_games_with_a_weapon_on_the_floor():
    from doomai.ppo import tier_summary

    base = {"exit": 1.0, "dead": 0.0, "steps": 10.0, "keys": 0.0}
    hist = [dict(base, level_weapons=1.0, better_pickups=1.0), dict(base, level_weapons=2.0, better_pickups=0.0),
            dict(base, level_weapons=0.0, better_pickups=1.0)]  # a weapon an enemy dropped: an upgrade, but no floor weapon
    s = tier_summary(hist)
    assert s["upgrade_rate"] == 0.5
    assert s["better_pickups"] == pytest.approx(2 / 3)
    assert "upgrade_rate" not in tier_summary([dict(base, level_weapons=0.0, better_pickups=0.0)])


def test_old_four_tier_checkpoints_widen_to_seven_tiers():
    """Before the split, tier 4 was today's tier 5; new tiers 4, 6 and 7 start from the fill value."""
    from doomai.ppo import widen_tiers

    assert widen_tiers([0.1, 0.2, 0.3, 0.4], 0.0) == [0.1, 0.2, 0.3, 0.0, 0.4, 0.0, 0.0]
    assert widen_tiers([1.0, 1.0, 1.0, 0.9]) == [1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 0.9]
    assert widen_tiers([0.5] * 7, 0.0) == [0.5] * 7 and widen_tiers(None, 0.0) is None
    with pytest.raises(ValueError):
        widen_tiers([1.0] * 5)


def test_old_records_read_in_todays_tier_numbers():
    from doomai.tiers import practice_row_now, spec_record_now

    row = {"difficulty": [1.0, 1.0, 1.0, 0.8], "combat": [1.0, 1.0, 1.0, 0.7], "tiers": {"1": {"exit": 0.9}, "4": {"exit": 0.4}, "5": {"exit": 0.1}, "6": {"exit": 0.2}, "8": {"exit": 0.3}}}
    now = practice_row_now(row)
    assert now["tiers"] == {"1": {"exit": 0.9}, "5": {"exit": 0.4}, "8": {"exit": 0.1}, "7": {"exit": 0.2}, "10": {"exit": 0.3}}
    assert now["combat"] == [1.0, 1.0, 1.0, None, 0.7, None, None]
    new_row = dict(row, difficulty=[1.0] * 7)
    assert practice_row_now(new_row) is new_row

    old = {"summary": {"tiers": {"4": {"name": "Full gauntlet"}, "8": {"name": "Complex gauntlet (tier 4 variant)"}, "9": {}, "10": {}, "7": {}}},
           "maps": [{"tier": 4}, {"tier": 9}, {"tier": 1}]}
    now = spec_record_now(old)
    assert sorted(now["summary"]["tiers"], key=int) == ["5", "7", "8", "9", "15"]
    assert [m["tier"] for m in now["maps"]] == [5, 8, 1]
    current = {"summary": {"tiers": {"4": {"name": "Two locks, either order (between 3 and 5)"}}}, "maps": []}
    assert spec_record_now(current) is current


def test_scores_weigh_the_official_categories_on_tiers_1_2_3_and_5():
    from doomai import evaluate, spec_test

    assert spec_test.TIER_WEIGHT == {1: 1, 2: 2, 3: 3, 5: 4}
    assert {t: w for t, w in evaluate.TIER_WEIGHT.items() if 1 <= t <= 7} == {1: 1.0, 2: 2.0, 3: 3.0, 4: 0.0, 5: 4.0, 6: 0.0, 7: 0.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="channels-last and fused Adam are only used on the GPU")
def test_resume_old_adam_state_into_channels_last_fused():
    """A checkpoint from the plain layout and unfused Adam resumes into the GPU setup, and the step matches."""
    from doomai.ppo import load_optimizer, plain_state

    torch.manual_seed(0)
    old = torch.nn.Sequential(torch.nn.Conv2d(4, 8, 3), torch.nn.Flatten(), torch.nn.Linear(8 * 6 * 6, 2)).cuda()
    opt_old = torch.optim.Adam(old.parameters(), lr=1e-3, eps=1e-5)
    x = torch.randn(5, 4, 8, 8, device="cuda")
    old(x).square().mean().backward()
    opt_old.step()
    ck = {"model": copy.deepcopy(old.state_dict()), "optimizer": copy.deepcopy(opt_old.state_dict())}

    new = copy.deepcopy(old).to(memory_format=torch.channels_last)
    new.load_state_dict(ck["model"])
    opt_new = torch.optim.Adam(new.parameters(), lr=1e-3, eps=1e-5, fused=True)
    load_optimizer(opt_new, ck["optimizer"])
    assert all(g["fused"] for g in opt_new.param_groups)
    for m, opt in ((old, opt_old), (new, opt_new)):
        opt.zero_grad()
        m(x.contiguous(memory_format=torch.channels_last) if m is new else x).square().mean().backward()
        opt.step()
    for (k, a), b in zip(old.state_dict().items(), plain_state(new).values()):
        assert b.is_contiguous() and torch.allclose(a, b, rtol=1e-4, atol=1e-6), k
