"""Observations from game workers to the learner through shared memory instead of pickled pipe messages.

Every step a worker sends one observation per game (screen, maps, rays and the rest, about 30 KB). Pickling them
through a pipe cost the learner about a quarter of each rollout. Instead each worker writes its observations
into a shared block and the pipe carries only rewards, dones and episode stats; the learner reads the very same
numbers in place. Training-only plumbing: the data is unchanged.

Two slots per worker, used in turn: the learner still reads the previous observation of a game after the next
one arrives (the USE cooldown in ppo.collect), and a worker writes a slot only after the learner has sent the
actions for the step after it, so neither observation is overwritten while it is still in use.
"""

from __future__ import annotations

from multiprocessing import shared_memory

import numpy as np

SLOTS = 2


def spec_of(obs: dict) -> dict:
    """{field: (shape, dtype)} of one observation, as observe() builds it."""
    return {k: (np.asarray(v).shape, np.asarray(v).dtype.str) for k, v in obs.items()}


class ObsBuffer:
    """SLOTS x n observations laid out field by field in one shared-memory block.

    The learner creates it (name None) and unlinks it at the end; a worker attaches by name.
    """

    def __init__(self, spec: dict, n: int, name: str | None = None):
        self.spec, self.n = spec, n
        sizes = {k: int(np.prod(shape, dtype=np.int64)) * np.dtype(dt).itemsize for k, (shape, dt) in spec.items()}
        self.total = SLOTS * n * sum(sizes.values())
        self.owner = name is None
        if self.owner:
            self.shm = shared_memory.SharedMemory(create=True, size=max(1, self.total))
        else:
            self.shm = shared_memory.SharedMemory(name=name, track=False)  # the learner owns and unlinks it
        self.name = self.shm.name
        self.fields: dict = {}
        offset = 0
        for k, (shape, dt) in spec.items():
            arr = np.ndarray((SLOTS, n, *shape), dtype=np.dtype(dt), buffer=self.shm.buf, offset=offset)
            self.fields[k] = arr
            offset += arr.nbytes

    def fits(self, obs: dict) -> bool:
        """Same fields, shapes and dtypes as the spec (anything else goes through the pipe instead)."""
        if obs.keys() != self.spec.keys():
            return False
        for k, (shape, dt) in self.spec.items():
            v = np.asarray(obs[k])
            if v.shape != shape or v.dtype.str != dt:
                return False
        return True

    def write(self, slot: int, i: int, obs: dict) -> None:
        for k, arr in self.fields.items():
            arr[slot, i] = obs[k]

    def read(self, slot: int, i: int) -> dict:
        """Views (no copy) of game i's observation in a slot; valid until the worker writes that slot again."""
        return {k: arr[slot, i] for k, arr in self.fields.items()}

    def close(self) -> None:
        self.fields = {}
        try:
            self.shm.close()
        except BufferError:  # views still held elsewhere (e.g. the learner's last observations); the OS frees it at exit
            pass
        if self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
