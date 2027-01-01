# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The project's goal, invariants, main commands, "where things are set" table and known traps are in AGENTS.md,
imported here. This file only adds to it.

@AGENTS.md

## More commands

There is no build step, linter or formatter. Every `python -m doomai.X` needs `PYTHONPATH=training`.

```bash
# One file, one test
uv run pytest training/tests/test_parity.py
uv run pytest "training/tests/test_agent.py::test_packaged_weights_load_strictly"

# Every test, in four parts at once: about a minute instead of 4. Read all four summary lines.
K="parity or ppo or lstm or worker or shaped"; R=training/tests/test_realmaps.py
(uv run pytest -q -p no:cacheprovider tests &
 uv run pytest -q -p no:cacheprovider $R &
 uv run pytest -q -p no:cacheprovider training/tests --ignore=$R -k "$K" &
 uv run pytest -q -p no:cacheprovider training/tests --ignore=$R -k "not ($K)" &
 wait)

# Validation score of a snapshot, by hand
PYTHONPATH=training uv run python -m doomai.evaluate --weights runs/NAME/model_uN.pt --per-tier 20

# Watch one level (--tier/--seed, --wad FILE --map MAP, or --freedoom MAP21; --weights for a snapshot)
PYTHONPATH=training uv run python -m doomai.watch --tier 3 --seed 2 --no-window --video runs/demo.mp4
```

Tests that need the community packs or the pool WADs skip when those files are not on disk, so check the skip count
before relying on a pass for real-map changes.

## How the pieces connect

**One decision path, used twice.** `DoomEnv` observation -> `doomobs.observe(obs, tracker, last_action)` -> dict of
arrays -> `DoomNet` -> six categorical heads -> `decode_action` -> 9 buttons. `submission/agent.py` runs it for one
game; in training it is split across processes: `observe` runs in the game workers, and the network, action
sampling and USE cooldown run in the learner (`ppo.py`). That split is why parity needs its own tests.

**Training processes.** `train.py` is a launcher without PyTorch, so the forkserver workers stay small. Each
`worker.py` process steps several `ShapedDoomEnv` games, builds the next levels in a background thread, and returns
observations through shared memory (`shmobs.py`). The learner collects the rollout asynchronously, updates, and
adjusts the curriculum, which workers read live from shared arrays (`difficulty`, `weights`, `combat`). Validation
runs beside it as a `doomai.evaluate` subprocess.

**`runs/NAME/` is how the tools talk to each other.** The trainer writes `config.json` (network and tracker inputs),
`args.json` (all flags), `latest.pt` (resumable), `model_uN.pt` (plain weights), `eval_uN.json` and `diag.jsonl`.
`spec_test --follow` writes `runs/spec/NAME_uN.json`; `focus.py` reads those and writes `tier_weights.json` back to
the trainer; `autoship.py` reads the validation and spec results. `dashboard.py` reads
`diag.jsonl`, `eval_uN.json`, `args.json` and the trainer's stdout, which it expects at `runs/NAME.log`.

**Levels.** A generated level is an ASCII grid (legend in `maps/grid.py`). The same grid is compiled to a WAD and
passed to `ShapedDoomEnv`, where `envs/subgoals.py` uses it for the progress reward. Real maps have no grid;
`envs/exithint.py` works out the route from the WAD's lines and sectors, and also sizes their tick cap.

**Adding a network input** touches, in order: the feature in `submission/doomobs.py` or `landmarks.py` (with its
`LandmarkTracker.from_config` key), the branch in `submission/doomnet.py` (`from_config`, `__init__`, `encode`), the
flag and the `config` dict in `ppo.py`, and `NEW_BRANCH_PREFIXES` if the name prefix is new. Then extend
`test_parity.py`.

## More traps

- Errors are swallowed on the decision path: `DoomAgent.act` returns a no-op on any exception, and `observe` replaces
  most memory inputs that fail with a constant array. An agent that stands still, or an input that seems to have no
  effect, may be a hidden exception; call the function directly to see it.
- `--resume` takes the weights, optimizer, counters, curriculum, return scale and entropy coefficient from the
  checkpoint. Every other setting comes from the flags given now, and `args.json` and `config.json` are overwritten,
  even if loading then fails. A missing input flag fails to load, but a missing mask, `--true-pose`, `--ramp`, `--gamma` and the
  like change silently. Copy the flags from the run's `args.json` first (a checkpoint also keeps them under `"args"`),
  including ones left at their default then: defaults have changed.
- The trainer does not delete `runs/NAME/STOP`; remove it before resuming or the run stops at once.
- `evaluate`, `spec_test`, `final_pick` and `watch` read `config.json` from the folder the weights are in. Copy it along
  when moving a snapshot.
- `autoship.py` commits and pushes to `origin main` by itself.
- A level is a pure function of tier, seed and options. An extra random draw in `generate.py` changes the validation and
  test levels and makes earlier results incomparable; give new options their own random stream, as `extra_ammo` does.
