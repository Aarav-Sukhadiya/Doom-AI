"""Training only: a value estimate that also sees the true state of the game (--priv-critic).

PPO judges every action against an estimate of the reward still to come. The policy's own estimate has to guess where
the exit is; this one is told (ShapedDoomEnv.true_state). Better estimates mean less noisy learning, and the policy
that plays never sees any of it: the extra parameters start with "critic_" and are saved apart from the weights.

The estimate is the network's own value plus a correction from the true state. The correction's output layer starts at
zero, so switching this on in a trained run changes nothing at first, and its errors do not reach the policy's part of
the network: that keeps learning from its own value error (own_value), as without this option.
"""

from __future__ import annotations

import torch
from torch import nn

from doomai.envs.shaped import TRUTH

from doomnet import DoomNet, _zero_linear

PREFIX = "critic_"


class TruthCriticNet(DoomNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.critic_mlp = nn.Sequential(nn.Linear(self.hidden + len(TRUTH), 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.critic_out = _zero_linear(128, 1)

    def encode(self, x: dict[str, torch.Tensor], prev_action: torch.Tensor) -> torch.Tensor:
        self._truth = x["truth"]  # heads() is always called for the same rows as the encode() before it
        return super().encode(x, prev_action)

    def heads(self, h: torch.Tensor, *masks):
        logits, self.own_value = super().heads(h, *masks)
        correction = self.critic_out(self.critic_mlp(torch.cat([h.detach(), self._truth], dim=-1))).squeeze(-1)
        return logits, self.own_value.detach() + correction


def critic_part(state: dict) -> dict:
    """The parameters only training uses."""
    return {k: v for k, v in state.items() if k.startswith(PREFIX)}


def playing_part(state: dict) -> dict:
    """The parameters the agent loads."""
    return {k: v for k, v in state.items() if not k.startswith(PREFIX)}
