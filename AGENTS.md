# AGENTS.md

Guide for AI coding agents working in this repository. Read `ARCHITECTURE.md` for how the system works.

## What this is

A DOOM-playing agent. It was built for DevForge Track 1; the competition is over (December 2026) and this is now a
hobby project whose goal is the strongest possible player. The competition's rules no longer apply: path-finding, aim
assist, scripted behaviour and the game's true state are all allowed. `docs/` and the compliance section of
`README.md` describe the competition and are kept as history.

`submission/agent.py` (`DoomAgent`) is the agent; everything under `training/` builds and tests it.

## Invariants

- `submission/` must not import from `training/`: the game workers import it and must stay small, without PyTorch
  (`doomobs` and `landmarks` are numpy only).
- `env/` is the game wrapper every result so far was measured with. Extend it in `ShapedDoomEnv` where possible; a
  change to `env/` itself can make new scores incomparable with old ones.
- Trainer and agent parity: both build inputs with `submission/doomobs.observe` and the same `LandmarkTracker`
  settings, and must choose the same actions (`training/tests/test_parity.py`). Change both sides together.
- New network inputs are residual branches with a zero-initialised output layer, named with a prefix that
  `ppo.py --init` accepts as missing (`NEW_BRANCH_PREFIXES`: `slot_`, `crumb_`, `map_`, `weapon.`, `space_`, `clock_`,
  `entv_`, `kind_`, `switch_`), and switched on by a config key read in `DoomNet.from_config` and `LandmarkTracker.from_config`.
- `submission/weights/config.json` decides which branches the agent builds; weights load with `strict=True`.
- Weights are stored with Git LFS (`git lfs ls-files` must list `submission/weights/model.pt`).
- `runs/` is not committed. Snapshots, logs, test results and videos live there.

## Commands

```bash
uv sync --group train
uv run pytest                                             # all tests (template + ours)
uv run python validate.py                                 # optional: the organisers' old checks (agent loads, plays a map, speed)
PYTHONPATH=training uv run python -m doomai.train --run NAME ...     # train (flags in training/README.md)
PYTHONPATH=training uv run python -m doomai.spec_test --weights runs/NAME/model_uN.pt
PYTHONPATH=training uv run python -m doomai.final_pick --per-tier 100 runs/NAME/model_uA.pt runs/NAME/model_uB.pt
PYTHONPATH=training uv run python -m doomai.package --run NAME --checkpoint model_uN.pt   # copy into submission/
```

Stop a training run with `touch runs/NAME/STOP`; resume with `--resume runs/NAME/latest.pt` (the `--lr` given then
applies). `runs/NAME/tier_weights.json` changes the tier mix while it runs (ignored with `--ramp`). `NOSHIP`, `NOSPEC`, `NOBEST` and
`NOFOCUS` in a run folder stop the matching watcher.

## Where things are set

| What | Where |
| --- | --- |
| Rewards | `training/doomai/envs/shaped.py`, `REWARD` |
| PPO and curriculum settings | `training/doomai/ppo.py` arguments |
| Level tiers (sizes, monsters, features) | `training/doomai/maps/ladder.py`, `TIERS` |
| Validation's real maps | `training/doomai/realmaps.py`, `VALIDATION_MAPS`, `FREEDOOM_HELD_OUT` |
| Classic tiers, seeds, tick caps | `training/doomai/maps/generate.py`; scattered rooms: `training/doomai/maps/scatter.py`; stairs, ledges, lifts and gates: `training/doomai/maps/terrain.py`; real maps: `training/doomai/envs/exithint.py`, `ExitHint.ticks` |
| Observation encoding, action heads, USE cooldown | `submission/doomobs.py` |
| Network | `submission/doomnet.py` |
| Odometry, landmarks, breadcrumbs, level map | `submission/landmarks.py` |
| Spec-test point values | `training/doomai/spec_test.py`, `points()` |
| Ship gates | `training/doomai/autoship.py` |
| Curated practice pool: selection rules, tiers, tick caps | `training/doomai/pool/select.py`, `training/doomai/pool/manifest.py` |

## Known traps

- The seven tiers changed on 2027-01-01 (`doomai.maps.ladder`: plain rooms up to levels like real maps). Validation scores, spec results and
  exit rates from before are not comparable; `generate_classic` still builds the old levels. Their floors differ in height: give
  `level.looks["heights"]` to `solve_path`, `Subgoals` and `ShapedDoomEnv`, and `looks` to `write_grid_wad`. `--mechanics-share` is gone: leave it out.
- Validation plays 28 community maps from packs used nowhere else and 7 Freedoom maps, 6/19 of the score (`evaluate.SCORE_WEIGHT`; 0 to 10 since 2027-01-01, so
  older scores and `autoship --shipped-score` values are on another scale). Never add those packs to
  `realmaps.PACKS`. E1M5, E2M5, E3M5 and E4M5 were practice maps for runs started before 2027-01-01. Get the packs with `python -m doomai.fetch_wads`.

- USE and SELECT_NEXT_WEAPON fire only on a fresh press; pressing USE on a moving door reverses it.
- Killing every enemy does not end a map; only the exit, death or the tick cap do.
- `pkill -f PATTERN` or `pgrep -f PATTERN` where PATTERN appears in your own command line matches your own shell and
  kills it. Select processes with `ps -eo pid,args | awk '/python -m doomai\.X/ && !/awk/'` instead.
- `torch.load` of a checkpoint dict needs `weights_only=False`; `submission/weights/model.pt` is a plain state dict.
- Validation (20 levels per tier) and the spec test (25) are noisy: one tier moves about 9 points between runs.
  Compare candidates on 100 levels per tier before replacing the submitted agent.
- Generated levels come in seven tiers (`training/doomai/tiers.py`); tiers 1, 2, 3 and 5 stand in for the official
  categories 1-4, and 4 and 6 are in-between steps. Tier 5 and tier 7 were "tier 4" and "complex tier 4" before
  the split and build the same levels from the same seeds. Older logs, checkpoints and spec results use the old
  numbers; read them through `tiers.practice_row_now` / `spec_record_now` (the trainer widens old checkpoints itself).
- Freedoom 2 MAP31 starts the player in a cage it cannot leave.
- `--true-pose` (config `true_pose`) reads `obs["pose"]`, which only `ShapedDoomEnv` adds. In a plain `make_env`
  game (`validate.py`) the tracker falls back to dead reckoning without a warning.
- `--enemy-kind` (config `enemy_kind`) reads `obs["enemy_name"]` the same way: in a plain `make_env` game the input is all
  zeros, without a warning.
- `--switches` (config `switches`) reads `obs["switches"]` the same way (`training/doomai/envs/switches.py`): without `ShapedDoomEnv` the input is
  all zeros and a switch is only a wall. Judge it by `switch_exit_rate` against `pad_exit_rate` in `diag.jsonl`.
- No practice level may require killing enemies to finish it (the user's rule, 2027-01-01): the arenas and fight-to-exit
  gauntlets that did (tiers 16 and 17 in the logs of 2026-12-22-gru-arenas and 2027-01-01-gru-arenas-kill-to-exit) were removed. Leave their flags out when copying
  those runs' `args.json`. Real maps with doors that open only when monsters die are kept out of practice
  (`realmaps.KILL_GATED`); check a new pack for sectors tagged 666 or 667, then run `python -m doomai.real_order`.
- Scattered-rooms levels (`--scatter-share`, tier 18) need `looks=level.looks` in `write_grid_wad`; without it they compile
  with one look and whole areas merge into one sector. Areas count far higher on them, so never compare that number across styles.
- Terrain levels (`--terrain-share`, tier 19) carry a floor height per cell in `level.looks["heights"]`: pass it to `write_grid_wad` (with
  `looks`), `solve_path`, `Subgoals` and `ShapedDoomEnv` (`subgoal_heights`), or the guide climbs ledges the player can only drop off.
- `--real-ramp` levels are separate from the tiers' and saved as `real_level`; practice exit rates on real maps mean little without them
  (at level 0 there are no monsters). Validation and the tests always play every monster.
- A running trainer reads this folder again when it validates or restarts a crashed worker, so keep the code importable and new
  behaviour off by default while a run is going.
- `--priv-critic` checkpoints keep the critic under `"critic"` in `latest.pt`; `--resume` can switch it on or off. `--init` restores
  only the layout difficulty: with `--ramp` give `--start-combat` too, or full-size tiers start again without enemies. Tiers below full size always keep few (0.2 or less).
- `--ramp` opens a tier only once all tiers before it are at full size (`--unlock-at`, default 1.0; `--open-first N` starts with N open). A tier that stalls below 75% exits keeps the later
  ones shut: the log line `tiers open for practice` shows it; resume with a lower `--unlock-at` to open them anyway.
  With `--real-after-tier 5` such a stall also keeps every real map out of practice; validation plays them all the same.
- Eleven trainer flags were removed on 2027-01-01, and the trainer refuses them: leave them out when copying an older run's `args.json`.
  `--explore-first` and `--sync-levels` are now part of `--ramp`; `--raise-at`, `--explore-raise-at`, `--tier-weights`, `--hard-share`,
  `--teleport`, `--shipped-score` (`autoship` keeps its own), `--no-tensorboard`, `--pipe-obs` and `--no-cuda-graphs` are gone. Without
  `--ramp` there is no curriculum: levels stay at `--start-difficulty` with normal enemies.
- `mp.Pool` waits forever if one of its processes is killed, so an `evaluate` or `spec_test` whose workers sit idle is lost: stop it and
  run it again.
- Near-exit practice starts (`--near-exit`) move the player with the `warp` console command and collect keys by
  warping onto them; some keys cannot be collected that way, so the start is chosen from the keys actually held.
  Those games are logged as tier 10 and are not comparable to tiers 8 and 9. Only spots and keys connected to the
  last player 1 start are used: earlier player 1 starts are voodoo dolls, which some maps (the `gd` pack) keep in a
  sealed room beside the exit line.
- Some real maps cannot be finished by walking to an exit (the `gd` deathmatch pack, whose exit lines sit in sealed
  rooms for a scripted voodoo doll; requiem MAP21, av MAP30; Freedoom 1 E2M8 and E3M8, boss maps). They are left out
  of practice (`realmaps.PACKS`, `realmaps.BROKEN`, `worker.FREEDOOM1_MAPS`); check a new pack with
  `ExitHint(wad, map).route(*hint.start)` before adding it.
- Teleport specials 125, 126 and 264-269 move monsters only; the exit hint must not route the player through them.
