# Doom-AI architecture

A detailed reference for people who want to understand, check or extend the project. For a plain overview read
`README.md`; for the two-page summary read `brief/brief.pdf`; for AI coding agents read `AGENTS.md`.

## 1. The task

The organisers run our `submission/agent.py` (class `DoomAgent`) on unseen DOOM maps in four tiers: combat and
survival, multi-room exploration with doors, keycard progression, and a full gauntlet. Each map ends at the exit,
on death or at a tick cap. Points come from four categories: exit (largest, plus a bonus for health and time left),
progression (keys, doors, locked doors), exploration (unique areas) and combat (kills, minus self-damage and early
death). Harder tiers weigh more. The official rules, contract and limits are in `docs/` and `env/` (unchanged
template). Limits per map: 40 ms of agent compute per decision on average, 10 s for the first `act()`, 5 s for any
other, 8 GB RAM, 2 GB VRAM, 1 CPU.

## 2. What the agent sees and does

Each decision covers 4 game tics. The official observation (`docs/CONTRACT.md`) is turned into network inputs in
`submission/doomobs.py` (`preprocess`, `observe`):

| Input | Shape | Source |
| --- | --- | --- |
| Image | 4 x 60 x 80, uint8 | RGB screen and depth buffer, downsampled 2x |
| Rays | 7 x 64 | distance plus one-hot hit type (none, wall, door, locked door, enemy, item) for 64 rays round the player |
| Objects | 32 x 5 + type | visible entities: distance, direction (sin, cos), relative velocity; 12 coarse types |
| Vitals | 17 | health, armour, weapon, ammo, six key flags, velocity |
| Previous action | 9 | the last buttons pressed |
| Landmarks | 8 x 7 | see section 3 |
| Breadcrumbs | 26 | see section 3 |
| Level map | 4 x 32 x 32, uint8 | see section 3 |
| Room around me | 17 | nearest hit and mean distance in 8 slices of the rays, plus straight ahead |
| `attack_ok` | 1 | an enemy is in view (used only as a mask) |

Actions are six categorical heads decoded into the 9 official buttons (`decode_action`): move (none, forward,
back), strafe (none, left, right), turn (none, left, right), fire (off, on), USE (off, on) and next weapon (off, on).
Two masks are built from observation fields, which the rules allow: fire is masked off when no enemy is in view,
and USE is masked for 8 decisions after a press because pressing USE on a moving door reverses it.

## 3. Memories (`submission/landmarks.py`)

The game never gives the agent its position. `Odometry` dead-reckons heading from the turn buttons (DOOM's turn
table, including that rotation starts on tic 8 after reset and slows for the first held tics) and position from
the observed player-frame velocity. Measured against the true position on Freedoom maps (training only): heading
is exact; position is off by a median of about 85 units after 500 decisions and 200 after 1000, more on some maps.
With `teleport` on, a teleport (a dead stop the action and the rays do not explain, while the rays change a lot)
clears everything stored by position, since the dead-reckoned position is wrong from then on. On Freedoom it caught
every teleport the agent took, with about one false alarm per 7000-20000 decisions.

With `true_pose` on (`--true-pose`, added after the competition) the tracker takes the game's true position from
`obs["pose"]` instead, in the same start frame, and nothing is cleared at a teleport. The network's inputs keep their
shapes, so a model trained with dead reckoning also runs with it.

With `enemy_kind` on (`--enemy-kind`) the network also gets the exact kind of each visible enemy, from `obs["enemy_name"]`
(added by `ShapedDoomEnv`; in a plain `make_env` game the input is all zeros). The official input only says melee, hitscan or
projectile, and a trained network could not tell a chaingunner from a zombieman or a lost soul from a demon.

With `switches` on (`--switches`) it also gets up to four switches in line of sight, whichever way the player faces, from
`obs["switches"]`: distance, direction, whether USE would work it now, whether it ends the level and whether it was pressed before. The rays call
a switch a wall. They are read from the map file (`training/doomai/envs/switches.py`), exits first, then the nearest.

- **Landmarks** (`LandmarkTracker`): 8 typed slots (start, key, locked door, door, health, ammo, weapon, armour).
  When rays or objects show one, its position is stored in the start frame; every decision each slot is reported
  relative to the agent (valid, forward and left offset, distance, bearing, age). Objects are kept up to 4096 units
  away (`entity_range` 4.0).
- **Breadcrumbs** (`crumbs()`): visit counts per 128-unit cell of the dead-reckoned path; the input is visits here
  and at 1, 2 and 4 cells in 8 directions round the heading, plus how much ground has been covered.
- **Level map** (`LevelMap`): every decision the 64 rays mark cells they crossed as open floor and the cell they
  stopped at as wall, door or locked door; the cell underfoot is marked walked. A 32 x 32 crop (64 units per cell)
  centred on the agent and turned to its heading is the input. Doors that open are cleared by later rays.
- **Coarse map** (`coarse_map`): the same map at 256 units per cell, 32 x 32 (about 8000 units across, most of a
  large real map): share of floor seen, wall, walked, and a frontier channel marking seen floor next to cells where
  nothing has been seen, i.e. which way unexplored ground lies.
- **Remembered keys and doors** (`memo`): up to 3 keys, 3 locked doors and 4 doors (the single slots keep only the
  latest of each). A key is forgotten when one is picked up beside it, a door when the rays pass through where it
  was. The observation gives no key or lock colours, so these slots have none.
- **Clock** (`clock`): decisions since the map started (as a share of 1050, the longest official map, and log).
- **Entity velocities** (`ent_vel`): the entity list again with velocities divided by 16 instead of clipped at 4,
  which made fireballs (10-20 units per tic) and rockets look the same.

## 4. Network (`submission/doomnet.py`, `DoomNet`)

CNN on the image (3 convolutions, 256 out), circular 1D convolutions on the rays (128 out), an embedding plus MLP
on objects pooled by mean and max (128 out), an MLP on vitals and previous action (64 out), concatenated into a
256-unit trunk. Optional branches add into the trunk as residuals whose output layer starts at zero, so new inputs
can be added to a trained agent without changing its behaviour at first: breadcrumbs (`crumb_*`), room around me
(`space_*`), level map (`map_*`, small CNN), coarse map (`map_coarse_*`), landmarks (`slot_*`, attention with the
trunk as query), remembered keys and doors (`slot_memo_*`, their own attention), clock (`clock_*`), unclipped
entity velocities (`entv_*`), exact enemy kinds (`kind_*`, attention over the visible enemies) and switches in sight (`switch_*`). `DoomNet.from_config` and `LandmarkTracker.from_config` build both from the same
config, so the trainer and the agent cannot disagree about which inputs exist. A GRU
(256) carries memory between decisions; with config key `rnn: "lstm"` (trainer flag `--lstm`, fresh runs only) an
LSTM (256, forget-gate bias 1) does instead, and the carried state is its h and c side by side (512). Heads: one linear layer for the five original action heads, a separate
zero-initialised layer for next weapon, and a value head used only in training. The submitted config enables every
branch (`submission/weights/config.json`). Inference takes about 2 ms per decision on one CPU thread.

## 5. Training (`training/doomai`)

- **Algorithm** (`ppo.py`): recurrent PPO with GAE. 14 worker processes x 4 games each, rollouts of 128 decisions,
  sequences of 32 for back-propagation through the GRU, 3 epochs, 4 minibatches, clip 0.2, value loss 0.5,
  entropy 0.005, gamma 0.998, lambda 0.95, gradient clip 1.0. Returns are scaled by a running standard deviation
  of discounted returns. Workers (`worker.py`) import no PyTorch so they stay small; `train.py` is the launcher.
  Workers hand observations over through shared memory (`shmobs.py`, two slots per worker) and the pipe carries
  only rewards, ends and stats. On the GPU the
  network trains in channels-last layout with fused Adam, which change the speed and not the maths (saved weights
  are plain); rollout decisions replay CUDA graphs.
  The learning rate was 2e-4, then 1e-4 and 5e-5 for the last hours (a resumed run uses the `--lr` given).
- **Levels** (`maps/`): `grid.py` compiles ASCII layouts into UDMF maps with doors, coloured locked doors, keys,
  enemies, items, weapons and both exit kinds. `ladder.py` makes tiers 1 to 7 at a difficulty from 0 to 1: 1 plain
  flat rooms, 2 rooms and doors, 3 stairs, loops and a keycard, 4 lifts, drops, switch-opened gates and damage floors, 5 and 6 all of it at
  40% and 65% of a real map's floor, 7 the medians of the Freedoom and community maps (2300 cells, 5500 units of walking, 110 monsters, 35
  decorations). It builds on the scattered rooms of `scatter.py` and the heights of `terrain.py`. `generate.generate()` is the way in;
  `generate_classic()` keeps the flat tiers used until 2027-01-01 (combat, rooms, one key, two keys and three gauntlets). Every style
  checks every level is solvable with a key-aware search, and splits seeds 80/10/10 into training, validation and
  locked test levels. The agent also practises on Freedoom 2 MAP01-28 and Freedoom 1 E1M1-E4M9 (not the E2M8 and E3M8 boss maps, which have no exit line, nor E1M5, E2M5, E3M5 and E4M5, kept for validation) (15 to 18% of games,
  sometimes at easier skill); Freedoom 2 MAP29, MAP30 and MAP32 are only used for testing (MAP21-28 joined
  practice in main21; MAP31 starts the player in a cage).
- **Real maps in validation**: background validation plays 28 maps of seven community packs that are used nowhere else
  (`--eval-packs`, `realmaps.VALIDATION_MAPS`) and the seven held-out Freedoom maps (`--eval-freedoom`). Every row gives exits and
  `route`, the share of the way to the exit the agent covered at most.
- **Curriculum** (`--ramp`): each tier has a size and an enemy level, both from 0 to 1. It starts small and empty and grows first, with at most
  0.2 of its enemies; at full size the enemies rise. Each step is `--combat-step` (0.1) past `--combat-raise-at` exits (75%) over `--combat-games`
  games; below 15% the last step is undone by 0.05 (`ppo.ramp_step`). A tier opens once all tiers before it are at full size (`ppo.open_tiers`,
  `--unlock-at`); `--open-first 3` starts with tiers 1 to 3 open. Below full size tier 4 brings in lifts, drops, switch gates and damage floors one at a time, and tier 5 mixes only a few
  (`ladder.features_at`). The rule judges only games that started after the tier's last change and at least that
  tier's longest tick cap ago (`ppo.tier_wait`: about 5 updates for tier 1, 21 for tier 7), so quick exits cannot outnumber
  timeouts that have not ended yet (`ppo.settled_games`). Hard enemies (chaingunners, cacodemons, lost souls) join from enemy level
  0.7 with a quarter of their normal share, rising to all of it at 1.0 (`generate.hard_share`).
  With `--auto-mix` a tier above 90% exits at full level gets a quarter of its practice weight until it falls below 85%.
- **Easy to hard** (also `--ramp`): progress is the mean of the practised tiers' sizes and enemy levels, 0 to 1. Practice weights move with it from mostly
  tiers 1 and 2 to mostly tiers 5 to 7 (`ppo.RAMP_FIRST`, `RAMP_LAST`). Real maps join at 0.2 (with `--real-after-tier 5` not before tier 5 is open) and reach their full share at 0.8,
  opening from easy to hard (`real_order.py`: walking distance and monster hit points) and moving from skill 1 to skill 3.
- **Earlier curricula** (removed 2027-01-01): the submitted agent raised only the layout, past 45% exits, with 35% of games at full
  difficulty, normal enemies and tier weights 1.25 / 1 / 1 / 1.25 for tiers 1 to 4 (before the split into 7); `focus.py` shifts that
  mix from spec-test results and has no effect with `--ramp`. 2026-12-16-gru-big-map-inputs to 2027-01-01-gru-arenas-kill-to-exit grew the layout without enemies first, then added enemies.
- **Scattered rooms** (`maps/scatter.py`, `--scatter-share`, logged as tier 18): a second level style for tiers 2 to 7. Rooms are
  scattered over the map and joined by the cheapest corridors plus about one extra per four rooms, so there are loops, which
  `generate.py`'s trees never have; every room has its own light, heights and textures (`Level.looks`, drawn by
  `compile_grid`). Locks, enemies and items are like the tier's own. They follow their tier's difficulty and enemy level but do not count
  toward it. 2026-12-22-gru-arenas (update 1000) finishes 60% of the tier 5 validation levels and 36% of 70 scattered ones with the same
  contents and time per step: much of its skill is specific to one generator.
- **Terrain** (`maps/terrain.py`, `--terrain-share`, logged as tier 19): scattered rooms with a floor height for every cell: stairs,
  platforms, lifts, ledges, gates with a remote switch and uneven rooms, more of them as the tier's level rises. The way to every room
  can be walked both ways, so a drop is never a trap. Practice only.
- **Real maps step by step** (`--real-ramp`, `envs/thin.py`): monsters are left out through a small overlay WAD and come back as exits rise.
- **Critic with the true state** (`critic.py`, `--priv-critic`): the value estimate also reads the way to the next goal, enemies
  left, time used and so on (`shaped.TRUTH`). It is the network's own value plus a correction whose output layer starts at zero, so
  switching it on in a trained run (`--resume`) changes nothing at first. The policy never sees these numbers and gets no gradient from
  them; the extra `critic_` parameters are kept apart in `latest.pt` and left out of `model_uN.pt`. Not yet tried in a full run.
- **Rewards** (`envs/shaped.py`, training only):

| Event | Reward |
| --- | --- |
| Exit | 25, plus up to 2 for health and 5 for time left |
| Key / door / locked door | 3 / 1 / 3 |
| New area / new 64-unit cell | 0.2 / 0.02 (decays 0.998 per cell; x3 once only the exit is left) |
| Kill / damage dealt | 1 / 0.005 per point |
| Pickups | health 0.003 per point gained (up to 3x when low), armour 0.005, ammo 0.01 per round (up to 5x when low), new weapon 1.5 |
| Dodging | up to 0.02 per decision moving sideways while a fireball closes in |
| Progress hint | generated levels: 0.05 per cell closer to the next key, its door, then the exit (x2 on the last stretch); real maps (`--exit-hint`): 0.25 per 64 units closer to the exit along the map, through the keys still needed (`envs/exithint.py`, way points on the map's lines) |
| Damage taken | -0.03 per point |
| Death | -12, the same whenever it happens (a penalty that shrank with time paid for stalling) |
| Wasted ammo / firing at nothing | -0.02 per round / -0.02 |
| USE on a locked door without its key | -0.1 |
| Fighting while boxed in | -0.003 per decision |
| Off by default: a shot that hits / misses / turning straight back | `--shot-hit` / `--shot-miss` / `--turn-flip` (try 0.05 / 0.02 / 0.02; damage dealt already pays about 0.05 per bullet that lands) |
| Time | -0.001 per decision |

Privileged game state (position, door locks, sector heights) is used only to compute these rewards and, with `--priv-critic`,
by the critic.

## 6. Testing and shipping

- **Validation** (`evaluate.py`): every 200 updates a snapshot plays 40 validation levels per tier (`--eval-per-tier`) plus
  `two_rooms.wad` through the real `DoomAgent`, scored 0 to 10 per game: 10 for the exit, else up to 5 for the share of the way covered. Weights
  (`evaluate.SCORE_WEIGHT`): 1 on tiers 1 to 3, 2 on 4 and 5, 3 on 6 and 7, 6 on all real maps together; `score_noise` is its 95% margin.
- **Spec test** (`spec_test.py`): our copy of the official evaluation. 25 locked test levels per tier (100 for
  the final pick), the official tick caps on generated levels, caps sized to each real map (`ExitHint.ticks`) and compute limits, points in the four official categories with tier
  weights 1 to 4 (point values are our estimate). Held-out Freedoom 2 maps and 25 scattered-rooms gauntlets are reported beside it.
- **Temperature**: the agent can sample its actions less randomly than in training (config key `temperature`, default 1.0;
  `--temperature` in `package`, `evaluate` and `spec_test`). 0.35 gave 2026-12-22-gru-arenas about 3 points more exits over 430 paired levels
  (95% range -1 to +8), so it is not proven. Training always samples at 1.
- **Auto-ship** (`autoship.py`): a snapshot replaces `submission/weights` only if it beats the shipped validation
  score by 0.3, is within 0.5 of the shipped spec score, and `validate.py` passes; then it is committed and pushed.
- **Final pick** (`final_pick.py`): the leading snapshots on 100 locked levels per tier. Main20 update 4200 won
  with 63.7 points and was submitted.
- **Tests** (`training/tests`, 130 with the template's): the level compiler and generator, every reward, the rules
  checks (no banned imports, limits, strict weight loading) and that the trainer and the submitted agent produce the
  same outputs and choices for the same game.
- **Tools**: `watch.py` and `live.py` show the agent playing; `best_attempts.py` keeps the best runs on the hardest
  levels with video and a written review;
  `dashboard.py` serves the progress page, read live from `runs/`.

## 7. Results of the submitted agent

On held-out levels (validation, 25 and 100 locked test levels per tier): tier 1 exits 50-55% with 12-25% deaths,
tier 2 68-80%, tier 3 72-84%, tier 4 (today's tier 5) 32-36% with about half dying, `two_rooms.wad` every time. Real Freedoom maps
are not yet finished. About 115 million training decisions in total; the last run (main20) trained about 44 million.

## 8. Decisions and lessons

- The exit reward went from 10 to 25 after the exit was found to be only 26% of all reward; this was the largest
  single gain.
- Penalties for standing still in fights made the policy steadily more random and lowered the score; they were
  removed and a positive dodge reward used instead.
- Cutting the keycard tier's practice share made it slip unnoticed by validation; the spec test caught it, and
  shipping now needs both tests.
- The agent could not change weapons until a next-weapon head was added; Doom also switches automatically on pickup.
- Nothing in the observation marks the exit, so finding it relies on the image and on exploration; this is the
  main remaining weakness, with fights against several enemies and very large real maps.
