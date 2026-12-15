"""Curated practice pool of harder, less boxy maps (training only; nothing here reaches submission/).

Candidates come from two sources: Obsidian (the maintained successor of Oblige) run in batch mode with
controlled settings (`obsidian.py`), and the community map packs already on disk (`community.py`). Every
candidate is measured (`measure.py`: route to the exit through keys, checked by a scripted walk in the real
game; monsters against ammo and health; geometry), then kept or rejected with a recorded reason, labelled
with the tier its measurements match and split into train / val / held-out (`select.py`). The manifest
(`manifest.json`, with a CSV twin) and `SELECTION.md` beside this file are the result; `manifest.py` loads
them for the trainer, the worker and evaluate.py.

The WADs themselves are not committed. They live under POOL_DIR (default ~/Tools/obsidian-out) and
DOOM_WADS (default ~/Projects/Python_Projects/doom-wads) and can be rebuilt with:

    python -m doomai.pool.obsidian --count 1200        # generate the Obsidian candidates
    python -m doomai.pool.measure --procs 3            # measure every candidate (resumable)
    python -m doomai.pool.select                       # decide, label, split; write the manifest and report
"""
