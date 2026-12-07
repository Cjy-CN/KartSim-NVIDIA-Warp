"""Temporal Sliding-Window + Multi-Scale Route Encoder + Asymmetric Twin-Gamma ResMLP Policy for KartSim RL.

Designed for large-VRAM CUDA GPUs (H100 / A100) to solve:
1. Partial observability & lack of acceleration/timer memory via a K-step causal sliding window.
2. Myopia & greedy corner-cutting via Twin-Gamma Critic [V_short, V_long] + extended 12-gate lookahead.
3. Human-learnable fingering via exact per-key release-to-repress cooldown Action Masking (>= 0.160s game time).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from action_space import HEADS

PRO_OBS_DIM = 137
# Dynamic vehicle + key-held + key-cooldown + boost-window features tracked across the K-step sliding window:
DYN_INDICES = [*range(0, 33), *range(82, 102)]  # 53 channels
DYN_DIM = len(DYN_INDICES)
DEFAULT_WINDOW = 16

# Indices of the 7 physical-key remaining cooldown ratios in PRO_OBS_DIM (matches KEY_ORDER in kartenv.ts):
# [up(89), down(90), left(91), right(92), drift(93), boost(94), exceed(95)]
CD_UP = 89
CD_DOWN = 90
CD_LEFT = 91
CD_RIGHT = 92
CD_DRIFT = 93
CD_BOOST = 94
CD_EXCEED = 95


def build_valid_logit_mask(raw_obs: torch.Tensor, heads: Sequence[int] = HEADS) -> torch.Tensor:
    """Build exact [..., sum(heads)] boolean mask of legal choices from per-key cooldown ratios in raw_obs.

    Each of the 7 physical keys is locked ONLY while released and cooling down (raw_obs[..., cd_idx] > 1e-5).
    Choice 0 ('none' / 'off') of every head is always True, guaranteeing a well-defined categorical distribution.
    """
    if raw_obs.shape[-1] < 96:
        return torch.ones((*raw_obs.shape[:-1], sum(heads)), dtype=torch.bool, device=raw_obs.device)

    cd = raw_obs[..., 89:96] > 1e-5
    allow_up = ~cd[..., 0]
    allow_down = ~cd[..., 1]
    allow_left = ~cd[..., 2]
    allow_right = ~cd[..., 3]
    allow_drift = ~cd[..., 4]
    allow_boost = ~cd[..., 5]
    allow_exceed = ~cd[..., 6]
    always = torch.ones_like(allow_up)

    if heads[0] == 4:
        steer_mask = torch.stack([always, allow_left, allow_right, allow_left & allow_right], dim=-1)
    else:
        steer_mask = torch.stack([always, allow_left, allow_right], dim=-1)
    accel_mask = torch.stack([always, allow_up, allow_down], dim=-1)
    drift_mask = torch.stack([always, allow_drift], dim=-1)
    boost_mask = torch.stack([always, allow_boost], dim=-1)
    exceed_mask = torch.stack([always, allow_exceed], dim=-1)
    return torch.cat([steer_mask, accel_mask, drift_mask, boost_mask, exceed_mask], dim=-1)


class HistoryWindowBuffer:
    """Episode-aware K-step sliding window over dynamic vehicle & key-cooldown observations."""

    def __init__(self, num_envs: int, window: int = DEFAULT_WINDOW, device: torch.device | str = "cpu"):
        self.num_envs = num_envs
        self.window = window
        self.device = torch.device(device)
        self.dyn_idx = torch.tensor(DYN_INDICES, dtype=torch.long, device=self.device)
        self.buf = torch.zeros((num_envs, window, DYN_DIM), dtype=torch.float32, device=self.device)

    def to(self, device: torch.device | str) -> "HistoryWindowBuffer":
        self.device = torch.device(device)
        self.dyn_idx = self.dyn_idx.to(self.device)
        self.buf = self.buf.to(self.device)
        return self

    def reset_all(self, raw_obs: torch.Tensor) -> torch.Tensor:
        dyn = raw_obs.to(self.device).index_select(-1, self.dyn_idx)
        self.buf.copy_(dyn.unsqueeze(1).expand(self.num_envs, self.window, DYN_DIM))
        return self.buf

    def step(self, raw_obs: torch.Tensor, done_mask: torch.Tensor | None = None,
             env_slice: slice | None = None) -> torch.Tensor:
        """Advance window for all envs (or a pipeline slice), resetting history cleanly where done_mask is True."""
        sl = slice(None) if env_slice is None else env_slice
        dyn = raw_obs.to(self.device).index_select(-1, self.dyn_idx)
        cur = self.buf[sl]
        rolled = torch.cat([cur[:, 1:, :], dyn.unsqueeze(1)], dim=1)
        if done_mask is not None:
            rst = (done_mask.to(self.device) != 0).view(-1, 1, 1)
            fresh = dyn.unsqueeze(1).expand_as(rolled)
            rolled = torch.where(rst, fresh, rolled)
        self.buf[sl] = rolled
        return self.buf[sl]


class ResMLPBlock(nn.Module):
    """Pre-LayerNorm SiLU residual MLP block (SimBa-style) to prevent plasticity loss in long RL runs."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)
        nn.init.orthogonal_(self.fc1.weight, 2 ** 0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, 0.2)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class SpatioTemporalEncoder(nn.Module):
    """Encodes K-step dynamic history + 12 multi-scale lookahead gates + current instantaneous state."""

    def __init__(self, obs_dim: int, window: int = DEFAULT_WINDOW, out_dim: int = 512, num_blocks: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.window = window
        self.temporal = nn.Sequential(
            nn.Conv1d(DYN_DIM, 128, kernel_size=3),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2),
            nn.SiLU(),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(128 * 3, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.route_conv = nn.Sequential(
            nn.Conv1d(5, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.route_proj = nn.Sequential(
            nn.Linear(12 * 64, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        fused_in = 192 + 160 + obs_dim
        self.stem = nn.Sequential(
            nn.Linear(fused_in, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResMLPBlock(out_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(out_dim)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, norm_obs: torch.Tensor, norm_win: torch.Tensor) -> torch.Tensor:
        # 1. Causal sliding-window branch: [N, K=16, 53] -> [N, 53, 16] -> [N, 128, 6]
        t_feat = self.temporal(norm_win.transpose(1, 2))
        t_summary = torch.cat([t_feat[:, :, -1], t_feat[:, :, -3], t_feat.mean(dim=-1)], dim=-1)
        t_emb = self.temporal_proj(t_summary)

        # 2. Multi-scale 12-gate route geometry branch: near 5 gates [33:58] + far 7 gates [102:137]
        near_gates = norm_obs[:, 33:58].view(-1, 5, 5)
        far_gates = norm_obs[:, 102:137].view(-1, 7, 5)
        gates = torch.cat([near_gates, far_gates], dim=1).transpose(1, 2)  # [N, 5, 12]
        r_feat = self.route_conv(gates).flatten(1)
        r_emb = self.route_proj(r_feat)

        # 3. Fusion + Residual trunk
        h = self.stem(torch.cat([t_emb, r_emb, norm_obs], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class ProPolicy(nn.Module):
    """Sliding-Window + Twin-Gamma Asymmetric Actor-Critic with Exact Cooldown Action Masking."""

    is_pro_policy = True

    def __init__(
        self,
        obs_dim: int = PRO_OBS_DIM,
        heads: Sequence[int] | None = None,
        window: int = DEFAULT_WINDOW,
        actor_dim: int = 512,
        critic_dim: int = 768,
        reverse_start: bool = False,
    ):
        super().__init__()
        assert obs_dim == PRO_OBS_DIM, f"ProPolicy expects {PRO_OBS_DIM} obs dims, got {obs_dim}"
        self.obs_dim = obs_dim
        self.window = window
        self.heads = list(HEADS if heads is None else heads)

        self.actor_body = SpatioTemporalEncoder(obs_dim, window=window, out_dim=actor_dim, num_blocks=2)
        self.actor_head = nn.Linear(actor_dim, sum(self.heads))
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [0.75, -0.75, 0.5, -0.5, 0.75, -0.75])
            )

        # Asymmetric larger Twin-Gamma Critic: outputs [V_short, V_long]
        self.critic_body = SpatioTemporalEncoder(obs_dim, window=window, out_dim=critic_dim, num_blocks=3)
        self.critic_head = nn.Linear(critic_dim, 2)
        nn.init.orthogonal_(self.critic_head.weight, 1.0)
        nn.init.zeros_(self.critic_head.bias)

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("dyn_idx", torch.tensor(DYN_INDICES, dtype=torch.long), persistent=False)

    def update_norm(self, obs: torch.Tensor) -> None:
        obs_f = obs.float()
        mean, var, count = obs_f.mean(0), obs_f.var(0, unbiased=False), obs_f.shape[0]
        delta, total = mean - self.obs_mean, self.obs_count + count
        self.obs_var.copy_(
            (self.obs_var * self.obs_count + var * count + delta ** 2 * self.obs_count * count / total) / total
        )
        self.obs_mean.add_(delta * count / total)
        self.obs_count.copy_(total)

    def norm_obs_and_win(self, raw_obs: torch.Tensor, raw_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        std = self.obs_var.sqrt() + 1e-6
        n_obs = ((raw_obs.float() - self.obs_mean) / std).clamp(-8.0, 8.0)
        dyn_mean = self.obs_mean.index_select(0, self.dyn_idx)
        dyn_std = std.index_select(0, self.dyn_idx)
        n_win = ((raw_win.float() - dyn_mean) / dyn_std).clamp(-8.0, 8.0)
        return n_obs, n_win

    def masked_logits(self, raw_obs: torch.Tensor, norm_obs: torch.Tensor,
                      norm_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid_mask = build_valid_logit_mask(raw_obs, self.heads)
        raw_logits = self.actor_head(self.actor_body(norm_obs, norm_win))
        masked = raw_logits.masked_fill(~valid_mask, -1e9)
        return masked, valid_mask

    @torch.no_grad()
    def act(self, raw_obs: torch.Tensor, raw_win: torch.Tensor,
            deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        logits, _ = self.masked_logits(raw_obs, n_obs, n_win)
        actions = []
        logp = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        for part in logits.split(self.heads, dim=-1):
            log_probs = part.log_softmax(-1)
            if deterministic:
                choice = part.argmax(-1)
            else:
                gumbel = -torch.empty_like(log_probs).exponential_().log()
                choice = (log_probs + gumbel).argmax(-1)
            actions.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        values = self.critic_head(self.critic_body(n_obs, n_win))  # [N, 2]: [V_short, V_long]
        return torch.stack(actions, dim=-1), logp, values

    @torch.no_grad()
    def value(self, raw_obs: torch.Tensor, raw_win: torch.Tensor) -> torch.Tensor:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        return self.critic_head(self.critic_body(n_obs, n_win))  # [N, 2]

    def evaluate(self, raw_obs: torch.Tensor, raw_win: torch.Tensor,
                 action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        logits, valid_mask = self.masked_logits(raw_obs, n_obs, n_win)
        logp = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        entropy = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        for i, (part, mask_part) in enumerate(zip(logits.split(self.heads, dim=-1),
                                                  valid_mask.split(self.heads, dim=-1))):
            log_probs = part.log_softmax(-1)
            probs = part.softmax(-1)
            logp = logp + log_probs.gather(-1, action[:, i].unsqueeze(-1)).squeeze(-1)
            ent_terms = torch.where(mask_part, -probs * log_probs, torch.zeros_like(probs))
            entropy = entropy + ent_terms.sum(dim=-1)
        values = self.critic_head(self.critic_body(n_obs, n_win))  # [N, 2]
        return logp, entropy, values


def verify_fingering_cooldown(trajectory_path: str | Path, min_repress_ms: int = 150) -> dict:
    """Audit a kart-ai-live-trajectory-v1 file to verify every key's release->repress gap >= min_repress_ms."""
    doc = json.loads(Path(trajectory_path).read_text("utf-8"))
    ticks = doc["ticks"]
    tick_ms = int(doc["timing"]["tickMs"])
    last_release_ms: dict[int, int] = {}
    held: dict[int, bool] = {}
    min_gap_by_action: dict[int, int] = {}
    press_counts: dict[int, int] = {}
    violations: list[dict] = []

    for entry in ticks:
        t_ms = int(entry["timeMs"])
        assert t_ms == int(entry["tick"]) * tick_ms, f"Non-contiguous tick timeMs at {entry}"
        for edge in entry["edges"]:
            act = int(edge["action"])
            down = bool(edge["down"])
            was_held = held.get(act, False)
            if down and not was_held:
                press_counts[act] = press_counts.get(act, 0) + 1
                if act in last_release_ms:
                    gap = t_ms - last_release_ms[act]
                    if act not in min_gap_by_action or gap < min_gap_by_action[act]:
                        min_gap_by_action[act] = gap
                    if gap < min_repress_ms:
                        violations.append({"action": act, "releaseMs": last_release_ms[act], "pressMs": t_ms, "gapMs": gap})
                held[act] = True
            elif (not down) and was_held:
                last_release_ms[act] = t_ms
                held[act] = False

    return {
        "ticks": len(ticks),
        "durationS": round(len(ticks) * tick_ms / 1000.0, 3),
        "pressCounts": press_counts,
        "minGapMsByAction": min_gap_by_action,
        "violations": violations,
        "ok": len(violations) == 0,
    }
