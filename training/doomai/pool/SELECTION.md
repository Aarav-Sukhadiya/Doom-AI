# Curated practice pool: selection report

Built 2026-12-16 by `python -m doomai.pool.select` from `measurements.jsonl`. Rules: the docstring of `training/doomai/pool/select.py`; data: `manifest.json` / `manifest.csv` (every candidate with its measurements, decision and reason).

**1420 candidates -> 200 kept** (173 more passed every rule but their tier was full; 1047 rejected).

## How many and why

Each tier keeps at most 70 maps, so the pool is at most 280. At the planned share (about 15% of practice, two plays per level) a run of a few thousand updates plays each train map dozens of times: enough to learn from a map, not enough to memorise all of them, while 70% of each tier stays in train and 15% each in val and heldout, so validation has a handful of unseen maps per tier. Tiers with fewer passing maps keep all of them. Going past this would mostly add more no-key Obsidian maps, which already fill tiers 1 and 2.

## Known biases

- Only maps the scripted walk finished are kept (`walk_failed` is the main rejection). The walk has no player-radius clearance in its planner and handles only simple switch puzzles, so the pool leans toward maps with clear walkways; the hardest navigation (narrow ledges, switch-and-lift chains) is under-represented.
- Keys: single-level Obsidian maps seldom need two keys, so tier 4 is mostly one-key maps that are hard for their fights or scarce health, not multi-lock maps.
- Community maps were measured with the same rules and few pass: their exits sit behind switch puzzles, lifts, raised walkways and scripted events the walk could not do (gd's exits are scripted, so it has no route at all). The pool is therefore almost all Obsidian; the community maps that pass are kept, whatever their tier's count.

## Per source

| source | candidates | kept | spare | rejected |
| --- | --- | --- | --- | --- |
| obsidian | 1170 | 194 | 173 | 803 |
| 1monster | 25 | 0 | 0 | 25 |
| av | 32 | 0 | 0 | 32 |
| d2reload | 32 | 2 | 0 | 30 |
| d2twid | 33 | 0 | 0 | 33 |
| gd | 32 | 0 | 0 | 32 |
| requiem | 32 | 2 | 0 | 30 |
| scythe | 32 | 1 | 0 | 31 |
| scythe2 | 32 | 1 | 0 | 31 |

## Rejection reasons

| reason | count | obsidian | 1monster | av | d2reload | d2twid | gd | requiem | scythe | scythe2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| walk_failed | 885 | 715 | 20 | 25 | 24 | 28 | 1 | 20 | 28 | 24 |
| no_route | 63 | 18 | 1 | 4 | 2 | 1 | 29 | 7 | 0 | 1 |
| slaughter | 32 | 30 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| too_many_sectors | 28 | 25 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| route_too_long | 21 | 14 | 1 | 3 | 2 | 1 | 0 | 0 | 0 | 0 |
| no_normal_exit | 15 | 0 | 1 | 0 | 1 | 2 | 1 | 3 | 3 | 4 |
| secret_exit_only | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| trivial | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Kept maps per tier and split

| tier | kept | train | val | heldout | obsidian | community | median walk (tics) | median cap (tics) | median route (units) | keys (mean) | monsters near route (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 70 | 50 | 10 | 10 | 68 | 2 | 805 | 3220 | 3099 | 0.0 | 19.7 |
| 2 | 70 | 50 | 10 | 10 | 68 | 2 | 765 | 3080 | 2676 | 0.0 | 9.9 |
| 3 | 33 | 23 | 5 | 5 | 33 | 0 | 1277 | 5110 | 5112 | 1.0 | 15.1 |
| 4 | 27 | 18 | 4 | 5 | 25 | 2 | 1337 | 5355 | 5268 | 1.0 | 25.4 |

## Geometry of the kept maps

| feature | tier 1 | tier 2 | tier 3 | tier 4 | all |
| --- | --- | --- | --- | --- | --- |
| 15+ stair runs | 35 | 35 | 20 | 16 | 106 |
| lift on the map | 24 | 29 | 2 | 5 | 60 |
| lift on the route | 13 | 13 | 1 | 3 | 30 |
| floor range on route >= 128 | 35 | 35 | 17 | 13 | 100 |
| off-grid walls >= 10% | 50 | 40 | 22 | 21 | 133 |
| teleport on the route | 9 | 29 | 11 | 8 | 57 |
| 20+ non-convex sectors | 69 | 68 | 33 | 25 | 195 |
| door on the route | 44 | 53 | 25 | 19 | 141 |
| locked door on the route | 0 | 0 | 33 | 27 | 60 |
| damaging floor on the route | 2 | 1 | 0 | 2 | 5 |
| theme tech | 22 | 23 | 15 | 6 | 66 |
| theme urban | 23 | 23 | 9 | 9 | 64 |
| theme hell | 23 | 22 | 9 | 10 | 64 |
| community map | 2 | 2 | 0 | 2 | 6 |

## Tick caps

`ticks = min(6300, max(floor[tier], 4 x walk))`, rounded up to whole seconds; floors {1: 2100, 2: 2100, 3: 3150, 4: 4200}. The walk is the scripted walk's tic count (agent buttons, doors and lifts waited for, monsters removed). A map is kept only if its walk is at most 2100 tics, so even the longest cap (6300, 3x the evaluation's 2,100) gives at least 3x the walk.

## Obsidian settings

Obsidian commit `f4c93451e10fd3ab13395dfb8e7b0416c1cd6633`, console build, run under `setarch -R` (deterministic per seed). Fixed: `engine=idtech_1`, `game=doom2`, `port=boom`, `length=single`, `bool_prebuilt_levels=0`, `secrets=none`, `secret_monsters=no`, `bosses=none`, `bossesnormal=no`, `bool_pistol_starts=1`, `@sky_generator=0`, `@music_swapper=0`. Theme cycles tech/urban/hell; the rest drawn per candidate (seeded by its index) from: `float_size` 10/12/14/16/18/22/26; `keys` none/few/some/more/heaps; `switches` none/few/some; `float_mons` 0.5/0.75/1.0/1.5/2.0; `health` normal/bit_less/less/scarce; `ammo` normal/bit_less/less; `steepness` some/more/heaps/mixed; `teleporters` none/few/some; `traps` none/few/some/more; `cages` none/few/some; `outdoors` few/some/mixed; `caves` none/few/some; `liquids` none/few/some; `hallways` few/some/mixed; `bool_quiet_start` 0/1.
