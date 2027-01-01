"""The Doom-AI policy network, shared by the submitted agent and the training code.

Everything here depends only on numpy and torch and on the observation dict act() receives, so the
trainer and the evaluated agent run exactly the same preprocessing and network.

Inputs (all ego-centric, as the official wrapper provides them):
  image     rgb + depth, downsampled 2x to 4 x 60 x 80
  rays      64 rays: distance + one-hot hit type, read by a circular 1-D conv (no seam behind the player)
  entities  up to 32 visible things: features + type embedding, pooled over the mask (any number of enemies)
  vitals    health, armour, ammo, keys, velocity, plus the agent's previous action
  masks     USE is blocked for 8 steps after a press (door rules); ATTACK is blocked when no enemy is
            in view, so ammo is not wasted on empty rooms (both are action masks from observation fields)
  slots     landmark memory (landmarks.py): where keys, locked doors, doors and pickups were seen,
            relative to the agent now; read by learned attention and added to the GRU input through a
            zero-initialised layer, so turning it on leaves an existing policy unchanged at first
A GRU (or an LSTM, config key rnn) carries short-term memory between decisions. The action head is factorised into five small
choices (move, strafe, turn, attack, use); weapon switching is left to the engine's auto-switch.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from doomobs import (  # noqa: F401
    ATTACK_HEAD,
    ENEMY_KINDS,
    HEAD_SIZES,
    HEADS,
    IMG_SHAPE,
    MAX_ENTITIES,
    NUM_BUTTONS,
    NUM_ENTITY_FEATURES,
    NUM_ENTITY_TYPES,
    NUM_HIT_TYPES,
    NUM_RAYS,
    NUM_VITALS,
    USE_COOLDOWN,
    SPACE_FEATURES,
    SWITCH_FEATURES,
    USE_HEAD,
    VITAL_SCALE,
    WEAPON_HEAD,
    decode_action,
    observe,
    preprocess,
    stack,
)
from landmarks import (  # noqa: F401
    CLOCK_FEATURES,
    COARSE_CHANNELS,
    COARSE_VIEW,
    CRUMB_FEATURES,
    MAP_CHANNELS,
    MAP_VIEW,
    MEMO_KIND,
    MEMO_KINDS,
    NUM_MEMO,
    NUM_SLOTS,
    SLOT_FEATURES,
    LandmarkTracker,
)

def to_tensors(arrays: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device, non_blocking=True) for k, v in arrays.items()}


def _zero_linear(n_in: int, n_out: int) -> nn.Linear:
    """Output layer of a new input branch: starts at zero so an existing policy is unchanged at first."""
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _map_cnn(channels: int, view: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * (view // 8) ** 2, 128), nn.ReLU(),
    )


class DoomNet(nn.Module):
    @classmethod
    def from_config(cls, config: dict) -> "DoomNet":
        """The network submission/weights/config.json (or a run's config.json) describes."""
        return cls(hidden=int(config.get("hidden", 256)), slots=bool(config.get("slots", False)),
                   crumbs=bool(config.get("crumbs", False)), mapping=bool(config.get("map", False)),
                   weapon=bool(config.get("weapon", False)), space=bool(config.get("space", False)),
                   coarse_map=bool(config.get("coarse_map", False)), memo=bool(config.get("memo", False)),
                   clock=bool(config.get("clock", False)), ent_vel=bool(config.get("ent_vel", False)),
                   enemy_kind=bool(config.get("enemy_kind", False)), switches=bool(config.get("switches", False)), rnn=str(config.get("rnn", "gru")))

    def __init__(self, hidden: int = 256, slots: bool = False, crumbs: bool = False, mapping: bool = False, weapon: bool = False, space: bool = False,
                 coarse_map: bool = False, memo: bool = False, clock: bool = False, ent_vel: bool = False,
                 enemy_kind: bool = False, switches: bool = False, rnn: str = "gru"):
        super().__init__()
        if rnn not in ("gru", "lstm"):
            raise ValueError(f"unknown rnn {rnn!r}")
        self.rnn = rnn
        self.use_coarse = coarse_map
        self.use_memo = memo
        self.use_clock = clock
        self.use_ent_vel = ent_vel
        self.use_enemy_kind = enemy_kind
        self.use_switches = switches
        self.use_weapon = weapon
        self.use_space = space
        self.hidden = hidden
        self.use_slots = slots
        self.use_crumbs = crumbs
        self.use_map = mapping
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            cnn_out = self.cnn(torch.zeros(1, *IMG_SHAPE)).shape[1]
        self.img_fc = nn.Linear(cnn_out, 256)
        self.ray1 = nn.Conv1d(1 + NUM_HIT_TYPES, 32, 5, padding=2, padding_mode="circular")
        self.ray2 = nn.Conv1d(32, 32, 5, stride=2, padding=2, padding_mode="circular")
        self.ray_fc = nn.Linear(32 * NUM_RAYS // 2, 128)
        self.ent_embed = nn.Embedding(NUM_ENTITY_TYPES, 16)
        self.ent_mlp = nn.Sequential(nn.Linear(NUM_ENTITY_FEATURES + 16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.vit_fc = nn.Sequential(nn.Linear(NUM_VITALS + NUM_BUTTONS, 64), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(256 + 128 + 128 + 64, hidden), nn.ReLU())
        if slots:
            self.slot_type = nn.Embedding(NUM_SLOTS, 8)
            self.slot_mlp = nn.Sequential(nn.Linear(SLOT_FEATURES + 8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.slot_q = nn.Linear(hidden, 64)
            self.slot_k = nn.Linear(64, 64)
            self.slot_v = nn.Linear(64, 64)
            self.slot_out = nn.Linear(64, hidden)
            nn.init.zeros_(self.slot_out.weight)
            nn.init.zeros_(self.slot_out.bias)
        if crumbs:
            self.crumb_mlp = nn.Sequential(nn.Linear(CRUMB_FEATURES, 64), nn.ReLU())
            self.crumb_out = nn.Linear(64, hidden)
            nn.init.zeros_(self.crumb_out.weight)
            nn.init.zeros_(self.crumb_out.bias)
        if space:
            self.space_mlp = nn.Sequential(nn.Linear(SPACE_FEATURES, 64), nn.ReLU())
            self.space_out = nn.Linear(64, hidden)
            nn.init.zeros_(self.space_out.weight)
            nn.init.zeros_(self.space_out.bias)
        if mapping:
            self.map_cnn = _map_cnn(MAP_CHANNELS, MAP_VIEW)
            self.map_out = nn.Linear(128, hidden)
            nn.init.zeros_(self.map_out.weight)
            nn.init.zeros_(self.map_out.bias)
        if coarse_map:
            # Map-scale view (256 units per cell, about 8000 units across) with an explored-edge channel.
            self.map_coarse_cnn = _map_cnn(COARSE_CHANNELS, COARSE_VIEW)
            self.map_coarse_out = _zero_linear(128, hidden)
        if memo:
            # Several keys, locked doors and doors at once, read by their own attention.
            self.slot_memo_type = nn.Embedding(len(MEMO_KINDS), 8)
            self.slot_memo_mlp = nn.Sequential(nn.Linear(SLOT_FEATURES + 8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.slot_memo_q = nn.Linear(hidden, 64)
            self.slot_memo_k = nn.Linear(64, 64)
            self.slot_memo_v = nn.Linear(64, 64)
            self.slot_memo_out = _zero_linear(64, hidden)
            self.register_buffer("memo_kind", torch.as_tensor(MEMO_KIND, dtype=torch.long), persistent=False)
        if clock:
            self.clock_mlp = nn.Sequential(nn.Linear(CLOCK_FEATURES, 32), nn.ReLU())
            self.clock_out = _zero_linear(32, hidden)
        if ent_vel:
            # Entities again, with velocities that are not clipped (fireballs, rockets), pooled like the first.
            self.entv_embed = nn.Embedding(NUM_ENTITY_TYPES, 8)
            self.entv_mlp = nn.Sequential(nn.Linear(NUM_ENTITY_FEATURES + 2 + 8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.entv_out = _zero_linear(128, hidden)
        if enemy_kind:
            # Enemies again with their exact kind, read by attention so that one of several can be singled out.
            self.kind_embed = nn.Embedding(1 + len(ENEMY_KINDS), 16)
            self.kind_mlp = nn.Sequential(nn.Linear(NUM_ENTITY_FEATURES + 16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.kind_q = nn.Linear(hidden, 64)
            self.kind_k = nn.Linear(64, 64)
            self.kind_v = nn.Linear(64, 64)
            self.kind_out = _zero_linear(64, hidden)
        if switches:
            self.switch_mlp = nn.Sequential(nn.Linear(SWITCH_FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.switch_out = _zero_linear(64, hidden)
        if rnn == "lstm":
            # The recurrent state is one tensor (B, 2H): the LSTM's output h, then its cell c.
            self.lstm = nn.LSTMCell(hidden, hidden)
            with torch.no_grad():  # forget-gate bias 1 (gate order i, f, g, o): keep the cell by default at the start
                self.lstm.bias_ih[hidden : 2 * hidden].fill_(1.0)
                self.lstm.bias_hh[hidden : 2 * hidden].zero_()
        else:
            self.gru = nn.GRUCell(hidden, hidden)
        self.state_size = hidden * (2 if rnn == "lstm" else 1)
        self.policy = nn.Linear(hidden, sum(HEAD_SIZES[:WEAPON_HEAD]))
        if weapon:
            # "Next weapon" head: starts almost never pressing (about once every 150 decisions),
            # so a run started from weapon-less weights behaves the same until it learns to switch.
            self.weapon = nn.Linear(hidden, 2)
            nn.init.zeros_(self.weapon.weight)
            with torch.no_grad():
                self.weapon.bias.copy_(torch.tensor([0.0, -5.0]))
        self.value = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)
        nn.init.orthogonal_(self.value.weight, 1.0)
        nn.init.zeros_(self.value.bias)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.state_size, device=device)

    def recur(self, z: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One recurrent step: returns the features the heads read (B, H) and the next state (B, state_size)."""
        if self.rnn == "lstm":
            h, c = self.lstm(z, (state[:, : self.hidden], state[:, self.hidden :]))
            return h, torch.cat([h, c], dim=1)
        h = self.gru(z, state)
        return h, h

    def encode(self, x: dict[str, torch.Tensor], prev_action: torch.Tensor) -> torch.Tensor:
        img = self.img_fc(self.cnn(x["image"].float() / 255.0)).relu()
        r = F.relu(self.ray1(x["rays"]))
        r = F.relu(self.ray2(r))
        r = self.ray_fc(r.flatten(1)).relu()
        e = self.ent_mlp(torch.cat([x["ent_feat"], self.ent_embed(x["ent_type"])], dim=-1))
        m = x["ent_mask"].unsqueeze(-1)
        any_entity = m.sum(1) > 0
        e_mean = (e * m).sum(1) / m.sum(1).clamp(min=1.0)
        e_max = e.masked_fill(m < 0.5, -1e4).max(1).values
        e_max = torch.where(any_entity, e_max, torch.zeros_like(e_max))
        v = self.vit_fc(torch.cat([x["vitals"], prev_action], dim=-1))
        z = self.trunk(torch.cat([img, r, torch.cat([e_mean, e_max], -1), v], dim=-1))
        if self.use_crumbs:
            z = z + self.crumb_out(self.crumb_mlp(x["crumbs"]))
        if self.use_space:
            z = z + self.space_out(self.space_mlp(x["space"]))
        if self.use_map:
            z = z + self.map_out(self.map_cnn(x["map"].float() / 255.0))
        if self.use_coarse:
            z = z + self.map_coarse_out(self.map_coarse_cnn(x["map_coarse"].float() / 255.0))
        if self.use_clock:
            z = z + self.clock_out(self.clock_mlp(x["clock"]))
        if self.use_ent_vel:
            ev = self.entv_mlp(torch.cat([x["ent_feat"], x["ent_vel"], self.entv_embed(x["ent_type"])], dim=-1))
            ev_mean = (ev * m).sum(1) / m.sum(1).clamp(min=1.0)
            ev_max = ev.masked_fill(m < 0.5, -1e4).max(1).values
            ev_max = torch.where(any_entity, ev_max, torch.zeros_like(ev_max))
            z = z + self.entv_out(torch.cat([ev_mean, ev_max], -1))
        if self.use_enemy_kind:
            z = z + self.read_enemies(x["ent_feat"], x["enemy_kind"], z)
        if self.use_switches:
            sw = x["switches"]
            there = sw[..., :1]  # ReLU features are never negative, so a row of zeros is no switch, and no switch at all adds nothing
            z = z + self.switch_out((self.switch_mlp(sw) * there).amax(1)) * there.amax(1)
        if self.use_slots:
            z = z + self.read_slots(x["slots"], z)
        if self.use_memo:
            z = z + self.read_memo(x["memo"], z)
        return z

    def read_enemies(self, feats: torch.Tensor, kind: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        s = self.kind_mlp(torch.cat([feats, self.kind_embed(kind)], dim=-1))
        valid = kind > 0
        score = (self.kind_q(z).unsqueeze(1) * self.kind_k(s)).sum(-1) / 8.0
        att = torch.softmax(score.masked_fill(~valid, -1e9), dim=-1).unsqueeze(-1)
        read = self.kind_out((att * self.kind_v(s)).sum(1))
        return read * valid.any(-1, keepdim=True).float()

    def read_memo(self, memo: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        types = self.slot_memo_type(self.memo_kind).unsqueeze(0).expand(memo.shape[0], -1, -1)
        s = self.slot_memo_mlp(torch.cat([memo, types], dim=-1))
        valid = memo[..., 0] > 0.5
        score = (self.slot_memo_q(z).unsqueeze(1) * self.slot_memo_k(s)).sum(-1) / 8.0
        score = score.masked_fill(~valid, -1e9)
        att = torch.softmax(score, dim=-1).unsqueeze(-1)
        read = (att * self.slot_memo_v(s)).sum(1) * valid.any(-1, keepdim=True).float()
        return self.slot_memo_out(read)

    def read_slots(self, slots: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        types = self.slot_type.weight.unsqueeze(0).expand(slots.shape[0], -1, -1)
        s = self.slot_mlp(torch.cat([slots, types], dim=-1))
        score = (self.slot_q(z).unsqueeze(1) * self.slot_k(s)).sum(-1) / 8.0
        score = score.masked_fill(slots[..., 0] < 0.5, -1e9)
        att = torch.softmax(score, dim=-1).unsqueeze(-1)
        return self.slot_out((att * self.slot_v(s)).sum(1))

    def heads(self, h: torch.Tensor, use_allowed: torch.Tensor, attack_ok: torch.Tensor | None = None, weapon_ok: torch.Tensor | None = None):
        if self.use_weapon:
            weapon = self.weapon(h)
        else:
            weapon = _blocked_logits(h.device).expand(h.shape[0], 2)
        logits = mask_use(torch.cat([self.policy(h), weapon], dim=1), use_allowed)
        if attack_ok is not None:
            logits = mask_attack(logits, attack_ok)
        if weapon_ok is not None and self.use_weapon:
            logits = mask_weapon(logits, weapon_ok)
        return logits, self.value(h).squeeze(-1)

    def forward(self, x, prev_action, h, use_allowed):
        """One step: returns per-head logits (B, 13), value (B,), next state (B, state_size)."""
        out, h = self.recur(self.encode(x, prev_action), h)
        logits, value = self.heads(out, use_allowed, x.get("attack_ok"), x.get("weapon_ok"))
        return logits, value, h

    def forward_sequence(self, x, prev_action, h, use_allowed, dones):
        """L steps for N sequences at once. x tensors are (L, N, ...); dones (L, N) reset h after step t."""
        L, N = dones.shape
        flat = {k: v.reshape(L * N, *v.shape[2:]) for k, v in x.items()}
        feats = self.encode(flat, prev_action.reshape(L * N, -1)).reshape(L, N, -1)
        hs = []
        for t in range(L):
            out, h = self.recur(feats[t], h)
            hs.append(out)
            h = h * (1.0 - dones[t]).unsqueeze(-1)
        hs = torch.stack(hs).reshape(L * N, -1)
        attack_ok = flat.get("attack_ok")
        logits, value = self.heads(hs, use_allowed.reshape(L * N), attack_ok, flat.get("weapon_ok"))
        return logits, value


_BLOCKED_LOGITS: dict = {}


def _blocked_logits(device) -> torch.Tensor:
    """[0, -1e9] (choose "off") on this device, made once: a fresh tensor every call costs a
    host-to-device copy and sync per forward pass and cannot be recorded in a CUDA graph."""
    t = _BLOCKED_LOGITS.get(device)
    if t is None:
        t = _BLOCKED_LOGITS[device] = torch.tensor([0.0, -1e9], device=device)
    return t


def mask_attack(logits: torch.Tensor, attack_ok: torch.Tensor) -> torch.Tensor:
    """Fire only when the observation shows an enemy in view (action masking from observation fields)."""
    start = sum(HEAD_SIZES[:ATTACK_HEAD])
    blocked = (attack_ok < 0.5).unsqueeze(-1)
    att = logits[:, start : start + 2]
    att = torch.where(blocked, _blocked_logits(logits.device).expand_as(att), att)
    return torch.cat([logits[:, :start], att, logits[:, start + 2 :]], dim=1)


def mask_weapon(logits: torch.Tensor, weapon_ok: torch.Tensor) -> torch.Tensor:
    """Press "next weapon" only with the fist out and ammo in stock (action masking from vitals)."""
    start = sum(HEAD_SIZES[:WEAPON_HEAD])
    blocked = (weapon_ok < 0.5).unsqueeze(-1)
    wpn = logits[:, start : start + 2]
    wpn = torch.where(blocked, _blocked_logits(logits.device).expand_as(wpn), wpn)
    return torch.cat([logits[:, :start], wpn, logits[:, start + 2 :]], dim=1)


def mask_use(logits: torch.Tensor, use_allowed: torch.Tensor) -> torch.Tensor:
    start = sum(HEAD_SIZES[:USE_HEAD])
    blocked = (use_allowed < 0.5).unsqueeze(-1)
    use = logits[:, start : start + 2]
    use = torch.where(blocked, _blocked_logits(logits.device).expand_as(use), use)
    return torch.cat([logits[:, :start], use, logits[:, start + 2 :]], dim=1)


def split_logits(logits: torch.Tensor) -> list[torch.Tensor]:
    return list(torch.split(logits, HEAD_SIZES, dim=-1))


def sample(logits: torch.Tensor, greedy: bool = False, temperature: float = 1.0) -> torch.Tensor:
    """One choice per head. A temperature below 1 (config key temperature, used only when playing) picks the likelier
    choices more often; training always samples at 1, the policy it learns the probabilities of."""
    choices = []
    for part in split_logits(logits):
        if not greedy:
            if temperature != 1.0:
                part = part / temperature
            u = torch.rand_like(part).clamp_(1e-9, 1.0 - 1e-9)
            part = part - torch.log(-torch.log(u))
        choices.append(part.argmax(-1))
    return torch.stack(choices, dim=-1)


def log_prob_entropy(logits: torch.Tensor, choice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lp = torch.zeros(logits.shape[0], device=logits.device)
    ent = torch.zeros(logits.shape[0], device=logits.device)
    for i, part in enumerate(split_logits(logits)):
        logp = torch.log_softmax(part, dim=-1)
        lp = lp + logp.gather(-1, choice[:, i : i + 1]).squeeze(-1)
        ent = ent - (logp.exp() * logp).sum(-1)
    return lp, ent
