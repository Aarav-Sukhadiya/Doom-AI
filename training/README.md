# Training

Everything used to build, train and test the agent. The submitted agent in `submission/` never imports from
here; the network code it shares with training lives in `submission/` and training imports it from there.

## What is in here

| File | What it does |
| --- | --- |
| `doomai/maps/grid.py` | Turns a small text drawing of a level into a real DOOM map (UDMF), with doors, coloured locked doors, keys, enemies, items, exits, lifts, teleporters and remote switches with gates. |
| `doomai/maps/ladder.py` | Makes today's seven tiers of random level, from a few plain rooms (1) to levels with the size, monsters and features of a real map (7). |
| `doomai/maps/generate.py` | The way in to random levels (`generate`), the tiers used until 2027-01-01 (`generate_classic`) and the shared tools. Every level is solved by a search before it is used, and seeds are split 80/10/10 into practice, validation and locked test levels. |
| `doomai/maps/scatter.py` | A second style of random level, for practice and testing: scattered rooms joined by corridors that form loops, each room with its own light, heights and textures. |
| `doomai/maps/walker.py` | A scripted walker used only by the tests, to prove generated levels can be finished in the real game. |
| `doomai/envs/shaped.py` | The official environment plus our practice rewards: exit, keys, doors, new areas and ground, kills, pickups, dodging fireballs, and costs for damage, dying, wasted ammo and pressing USE on a door it has no key for. These rewards exist only in training. |
| `doomai/envs/subgoals.py` | A training-only hint: reward for getting closer to the next key, its door, then the exit, worked out from the level's solution. |
| `doomai/worker.py` | A game process that plays several practice levels at once. It has no PyTorch, so dozens of them fit in memory. |
| `doomai/ppo.py` | The learning loop (recurrent PPO): plays, learns, adjusts difficulty per tier, tests itself every 200 updates and saves snapshots. |
| `doomai/critic.py` | Training only: a value estimate that also sees the true state of the game (`--priv-critic`). |
| `doomai/train.py` | A small launcher for `ppo.py` that keeps the game processes light. |
| `doomai/evaluate.py` | Plays a snapshot through the real submitted agent class on validation or test levels and scores it. |
| `doomai/spec_test.py` | Our copy of the organisers' evaluation: locked test levels in four tiers, the official time and compute limits, points in the four scoring categories. |
| `doomai/autoship.py` | Watches a training run and ships a snapshot to `submission/weights` only when it beats the current one on validation and does not fall behind on the spec test, and `validate.py` passes. |
| `doomai/focus.py` | Shifts practice between tiers while training runs, in stages chosen from spec-test results, and moves back if a tier slips. |
| `doomai/final_pick.py` | Plays the leading snapshots on 100 locked levels per tier and ranks them, to choose the agent to submit. |
| `doomai/package.py` | Copies a snapshot and its settings into `submission/weights`. |
| `doomai/best_attempts.py` | Keeps the best run on each of the hardest levels, with a video, a replay and a written review. |
| `doomai/watch.py` | Plays one level with the real agent and shows it at normal speed, or saves it as a video with a step-by-step review. |
| `doomai/live.py` | Shows the current agent playing, level after level, in a window. |
| `doomai/dashboard.py` | The progress page at http://127.0.0.1:8770/: `PYTHONPATH=training uv run python -m doomai.dashboard`. One table of every kind of level, generated and real; click a row for its full story. Opens any run and compares two. Reads `runs/` live and writes nothing. |
| `doomai/tb.py` | TensorBoard at http://127.0.0.1:6006/#custom_scalars: `PYTHONPATH=training uv run python -m doomai.tb`. The trainer writes no event files, so this makes them from `diag.jsonl` and the validations (in `runs/NAME/tb`) and follows the live run. |
| `doomai/sysmon.py` | Watches a running trainer's processes: CPU cores, threads, context switches and private memory for the learner, game workers, engines and evaluators, plus free memory and the GPU, every 30 s into `runs/NAME/sysmon.jsonl`. |
| `doomai/shmobs.py` | Shared-memory blocks the game workers write observations into, so they do not go pickled through the pipes. |
| `doomai/envs/exithint.py` | For real maps with no level solution: the walking distance to the exit through the keys still needed, read from the map's lines and sectors. Gives the optional `exit_hint` practice reward. |
| `doomai/pool/` | A curated pool of harder real maps for practice: Obsidian-generated maps (`obsidian.py`) and community maps, each measured (`measure.py`: route, keys and locks, monsters against ammo and health, geometry, and a scripted walk to the exit with the agent's buttons), then selected, given a tier 1-4 and split train/val/heldout (`select.py`). `manifest.json` lists every candidate with its measurements and decision; `SELECTION.md` explains the choice. The WADs are not committed. |
| `tests/` | Our tests: level maker, generator, rewards, the rules checks, and that training and the submitted agent choose the same moves. |

## Running it

```bash
uv sync --group train
PYTHONPATH=training uv run python -m doomai.train --run myrun --slots --crumbs --map --weapon --space \
    --fire-mask --weapon-mask --use-release --true-pose --tiers 1 2 3 4 5 6 7 --ramp --auto-mix --freedoom-share 0.2 \
    --exit-hint 0.25 --subgoal 0.05 --hours 6
PYTHONPATH=training uv run python -m doomai.autoship --run myrun --shipped-score S   # the shipped agent's own score from doomai.evaluate, on today's 0 to 10 scale
PYTHONPATH=training uv run python -m doomai.spec_test --weights runs/myrun/model_u400.pt
PYTHONPATH=training uv run python -m doomai.final_pick runs/myrun/model_u400.pt runs/myrun/model_u600.pt
uv run pytest training/tests
```

`--ramp` is the curriculum: every tier starts small and without enemies, grows to full size with few of them as it wins, and then gets the
rest. A tier opens once all those before it are at full size (`--unlock-at`; `--open-first 3` starts with three open), and practice moves from the easy tiers to the hard ones and
then to real maps, easiest first (`--real-after-tier 5`: none before tier 5 is open). Without it levels stay at `--start-difficulty`.

Large real maps (see ARCHITECTURE.md section 3): `--coarse-map --memo --clock --ent-vel` add inputs
(start from an older run with `--init`, which accepts the new branches as missing); `--exit-hint 0.25` pays for
walking toward the exit through the keys it needs; `--near-exit 0.4` starts that share of real-map games near the
exit (tier 10). Every real map gets a tick cap sized to its walk from the start to the exit through the keys
(`ExitHint.ticks`: 2100 + 4 x walking time, 4200-21000; near-exit starts from their own distance; 8400 when no
route is known), in practice, validation, the spec test and the watch tools alike. There is no fixed real-map cap.

Leading up to real maps (all off by default; built 2027-01-01 after a test in which the agent finished 91% of tier 5-7
levels without monsters but only 6% of real maps without monsters):

- `--real-ramp`: real maps start with no monsters, and near-exit starts 100-800 units from the exit. Whole maps, pool maps and
  near-exit starts each have a level that rises by `--combat-step` past `--real-raise-at` exits (0.75): it is the share of the
  monsters that are there, and for near-exit starts also the distance, up to 4000 units. The log prints `real maps (near) level`.
- `--terrain-share 0.4`: tier 2-7 practice levels with stairs, ledges, lifts, gates with a remote switch and uneven rooms
  (`maps/terrain.py`, tier 19, `terrain` in the log). `--scatter-share` then applies to the rest.
- `--hint-switches`: the exit hint leads to the switch of a closed barrier before the barrier.
- `--pool-exit-hint 0.25`: the same pull on pool maps as on the others.

`--switches` adds the switches in line of sight as an input, which the rays show as plain wall, and `--switch-reward 1.0` pays for walking
up to the exit switch and facing it (taken back on turning away) and again for pressing it. `--init RUN/latest.pt` accepts the input on an older run;
give `--start-combat` the run's enemy levels then, since `--init` keeps only the sizes.

`--timeout-penalty 6` makes running out of time a real end of the game that costs 6 points. Without it a time-out costs nothing: the learner adds the
value it expected from the last observation on. Keep it below the 12 points of dying.

`--map-reward 0.02` pays for each 64-unit square of floor the first time it is seen, in place of the reward for each square stepped on: a new room
pays by its size and a known one nothing. Mapping a whole level of any size pays less than 20 points at 0.02; the exit pays 25 or more.

`--auto-mix` moves practice off tiers already won over 90% of the time, and `--enemy-kind` adds the exact kind of each
visible enemy as an input (`--init` accepts it on an older run). Background validation plays
`--eval-per-tier 40` levels per tier and prints its margin of error.

Playing well on levels from another maker: `--scatter-share 0.4` builds that share of tier 2-7 practice in a second style
(tier 18, also added to the background validation). By hand: `python -m doomai.evaluate --weights W --scatter 40`, and
`python -m doomai.watch --tier 18 --seed 2` to look at one. `--priv-critic` lets the value estimate see the true state of the
game; it can be switched on or off when a run is resumed (`--init` works too, but starts every tier without enemies
unless `--start-combat` is given). `--shot-hit 0.05
--shot-miss 0.02 --turn-flip 0.02` pay for shots that land and charge for shots that miss and for turning straight back.
All of these are off by default and have had only a short trial, not a full run.

The agent plays with the randomness it was trained with. `--temperature 0.35` makes `evaluate` or `spec_test` (which then needs
its own `--out-dir`) pick the likelier actions more often, and `package --temperature 0.35` ships it that way.

`--lstm` swaps the GRU memory for an LSTM (config key `rnn`). It changes the network's core, so it needs a fresh run:
`--init` and `--resume` refuse a GRU checkpoint, and a resumed LSTM run must be given `--lstm` again.

Community map packs (`--packs`, and the community maps in the curated pool) are third-party files kept out of this
repository. `PYTHONPATH=training uv run python -m doomai.fetch_wads` downloads them from the idgames archive into
`DOOM_WADS` (default `~/Projects/Python_Projects/doom-wads`), checking each zip's size and SHA-256 first.

Practice on the curated pool (off by default) adds `--pool-share 0.15` to the training command: that share of
practice episodes plays the pool's train split, each map with its own tick cap and the `exit_hint` reward
(`--pool-exit-hint`, default 0.05; `--pool-tiers` limits the tiers). Pool maps are logged as `pool_t1`..`pool_t4`
(the official category each was labelled with), apart from the generated tiers 1-7. `--eval-pool 40` makes the background validation also play 40 maps of the pool's val split
(`python -m doomai.evaluate --weights W --pool 40` does the same by hand, weight 0 in the score). The WADs are
rebuilt with `python -m doomai.pool.obsidian` (Obsidian built in `~/Tools/obsidian`) and the community packs in
`DOOM_WADS`; then `python -m doomai.pool.measure` and `python -m doomai.pool.select` redo the selection.

Snapshots, logs, test results and videos go to `runs/`, which is not committed. Progress is written to
`runs/NAME/diag.jsonl` and the log, which the dashboard shows. `PYTHONPATH=training uv run python -m doomai.sysmon --run myrun` shows
where the machine's time and memory go while it trains (`--once` for a single sample).

## Rules we follow

The organisers allow anything during training, so practice uses custom levels, extra rewards, easier difficulty
and the game's hidden state (positions, which doors are locked) to work out rewards. None of that reaches the
submitted agent: it sees only the official observations and decides everything with its trained network.
