"""Extensible multi-backbone policy registry for Single, Base, and LoRA training.

New base-model architectures can be plugged in via `register_backbone(...)` without modifying
LoRA injection, cohort training, or panel APIs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from action_space import HEADS, checkpoint_heads
from foundation_model import (
    FOUNDATION_NATIVE_OBS_DIM,
    FOUNDATION_WINDOW,
    OBS_SCHEMA_NATIVE,
    KartFoundationPolicy,
)
from pro_model import DEFAULT_WINDOW, PRO_OBS_DIM, ProPolicy


class WideMlpPolicy(nn.Module):
    """High-capacity 82-dim Tanh MLP (512x3) compatible with both Warp/Node and live-policy.ts."""

    def __init__(
        self,
        obs_dim: int = 82,
        heads: Sequence[int] | None = None,
        hidden_dim: int = 512,
        reverse_start: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.heads = list(HEADS if heads is None else heads)
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim))
        self.register_buffer("obs_var", torch.ones(self.obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        def mlp(out_dim: int, gain: float) -> nn.Sequential:
            net = nn.Sequential(
                nn.Linear(self.obs_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh(),
                nn.Linear(self.hidden_dim, out_dim),
            )
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, 2 ** 0.5)
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[-1].weight, gain)
            return net

        self.actor = mlp(sum(self.heads), 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor[-1].bias.copy_(torch.tensor(steer_bias + accel_bias + [1.0, -1.0, 0.5, -0.5, 1.0, -1.0]))
        self.critic = mlp(1, 1.0)

    def update_norm(self, x: torch.Tensor) -> None:
        n = x.shape[0]
        if n == 0:
            return
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        total = self.obs_count + n
        delta = mean - self.obs_mean
        self.obs_mean += delta * (n / total)
        m2 = self.obs_var * self.obs_count + var * n + delta.pow(2) * (self.obs_count * n / total)
        self.obs_var = (m2 / total).clamp(min=1e-4)
        self.obs_count = total

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8, 8)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        x = self.norm(obs)
        logits = self.actor(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p, dim=-1) for p in parts]
        if deterministic:
            actions = [lp.argmax(-1) for lp in logps]
        else:
            actions = [
                (lp - torch.empty_like(lp).exponential_().clamp_min(1e-20).log()).argmax(-1)
                for lp in logps
            ]
        logp = sum(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) for lp, a in zip(logps, actions))
        return torch.stack(actions, -1), logp, self.critic(x).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        x = self.norm(obs)
        logits = self.actor(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p, dim=-1) for p in parts]
        logp = sum(lp.gather(-1, action[:, i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
        entropy = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
        return logp, entropy, self.critic(x).squeeze(-1)


@dataclass(frozen=True)
class BackboneSpec:
    id: str
    label: str
    description: str
    obs_dim: int
    uses_window: bool
    pro_obs: bool
    twin_critic: bool
    min_repress_ticks: int
    supports_live_driver: bool
    params_hint: str
    recommended_for: tuple[str, ...]
    builder: Callable[..., nn.Module]
    default_window: int = DEFAULT_WINDOW
    is_foundation: bool = False
    foundation_obs: bool = False

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "obsDim": self.obs_dim,
            "usesWindow": self.uses_window,
            "defaultWindow": self.default_window if self.uses_window else 1,
            "proObs": self.pro_obs,
            "foundationObs": self.foundation_obs,
            "twinCritic": self.twin_critic,
            "isFoundation": self.is_foundation,
            "minRepressTicks": self.min_repress_ticks,
            "supportsLiveDriver": self.supports_live_driver,
            "paramsHint": self.params_hint,
            "recommendedFor": list(self.recommended_for),
        }


BACKBONES: dict[str, BackboneSpec] = {}


def register_backbone(spec: BackboneSpec) -> BackboneSpec:
    """Register a policy architecture for Single, Base, and LoRA workflows."""
    BACKBONES[spec.id] = spec
    return spec


def get_backbone(arch: str) -> BackboneSpec:
    key = str(arch or "mlp_82").strip()
    if key not in BACKBONES:
        raise ValueError(f"未注册的模型架构：{arch}（可用：{', '.join(BACKBONES)}）")
    return BACKBONES[key]


def list_backbones() -> list[dict[str, Any]]:
    return [spec.public_dict() for spec in BACKBONES.values()]


def build_policy(arch: str, heads: Sequence[int] | None = None, **kwargs) -> nn.Module:
    spec = get_backbone(arch)
    return spec.builder(heads=list(HEADS if heads is None else heads), **kwargs)


def infer_arch(ckpt: dict) -> str:
    """Infer registered backbone architecture ID from a checkpoint dict."""
    if not isinstance(ckpt, dict):
        return "mlp_82"
    explicit = ckpt.get("arch") or (ckpt.get("args") or {}).get("arch")
    if isinstance(explicit, str) and explicit in BACKBONES:
        return explicit
    state = ckpt.get("policy") or {}
    if not isinstance(state, dict):
        return "mlp_82"
    if "actor.slots" in state or ckpt.get("foundation_version"):
        d_model = int(state["actor.slots"].shape[1]) if "actor.slots" in state else 384
        return "foundation_xl" if d_model >= 512 else "foundation_base"
    if "actor_body.stem.0.weight" in state or ckpt.get("pro_version"):
        actor_dim = int(state["actor_head.weight"].shape[1]) if "actor_head.weight" in state else 512
        return "pro_137_xl" if actor_dim >= 768 else "pro_137"
    if "actor.6.weight" in state:
        return "mlp_82_wide"
    return "mlp_82"


def inspect_checkpoint(path_or_dict: Path | str | dict) -> dict[str, Any]:
    """Inspect a `.pt` checkpoint file or dict without executing training code."""
    ckpt = (
        path_or_dict
        if isinstance(path_or_dict, dict)
        else torch.load(path_or_dict, map_location="cpu", weights_only=False)
    )
    if "lora_version" in ckpt and "lora_tensors" in ckpt:
        base_meta = ckpt.get("base_meta") or {}
        manifest = ckpt.get("manifest") or {}
        arch = str(base_meta.get("arch") or manifest.get("arch") or "mlp_82")
        return {
            "isLoraAdapter": True,
            "arch": arch,
            "kind": "lora",
            "baseModel": str(base_meta.get("base_model") or ""),
            "loraConfig": ckpt.get("config") or {},
            "manifest": manifest,
            "obsDim": get_backbone(arch).obs_dim if arch in BACKBONES else 82,
            "heads": list(base_meta.get("heads") or HEADS),
        }
    arch = infer_arch(ckpt)
    spec = get_backbone(arch)
    state = ckpt.get("policy") or {}
    obs_mean = state.get("obs_mean")
    obs_dim = int(obs_mean.shape[0]) if isinstance(obs_mean, torch.Tensor) else spec.obs_dim
    args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    return {
        "isLoraAdapter": False,
        "arch": arch,
        "kind": str(ckpt.get("model_kind") or args.get("train_mode") or "single"),
        "baseModel": str(args.get("base_model") or ""),
        "obsDim": obs_dim,
        "obsSchema": str(ckpt.get("obs_schema") or (OBS_SCHEMA_NATIVE if spec.foundation_obs else "")),
        "heads": list(checkpoint_heads(ckpt)),
        "window": int(args.get("window", spec.default_window)) if spec.uses_window else 1,
        "map": str(args.get("map") or ""),
        "kart": int(args.get("kart") or 0),
        "pet": int(args.get("flying_pet") or 0),
    }


def _build_mlp_82(heads: Sequence[int], reverse_start: bool = False, **_kwargs) -> nn.Module:
    from train import Policy
    return Policy(82, heads=list(heads), reverse_start=reverse_start)


def _build_mlp_82_wide(heads: Sequence[int], reverse_start: bool = False, **_kwargs) -> nn.Module:
    return WideMlpPolicy(82, heads=list(heads), hidden_dim=512, reverse_start=reverse_start)


def _build_pro_137(heads: Sequence[int], window: int = DEFAULT_WINDOW, reverse_start: bool = False, **_kwargs) -> nn.Module:
    return ProPolicy(
        obs_dim=PRO_OBS_DIM,
        heads=list(heads),
        window=int(window),
        actor_dim=512,
        critic_dim=768,
        reverse_start=reverse_start,
    )


def _build_pro_137_xl(heads: Sequence[int], window: int = DEFAULT_WINDOW, reverse_start: bool = False, **_kwargs) -> nn.Module:
    return ProPolicy(
        obs_dim=PRO_OBS_DIM,
        heads=list(heads),
        window=int(window),
        actor_dim=768,
        critic_dim=1024,
        reverse_start=reverse_start,
    )


def _build_foundation_base(
    heads: Sequence[int],
    window: int = FOUNDATION_WINDOW,
    reverse_start: bool = False,
    critic_stem_grad_scale: float = 0.25,
    include_critic: bool = True,
    **_kwargs,
) -> nn.Module:
    return KartFoundationPolicy(
        variant="foundation_base",
        heads=list(heads),
        window=int(window),
        critic_stem_grad_scale=float(critic_stem_grad_scale),
        include_critic=bool(include_critic),
        reverse_start=reverse_start,
    )


def _build_foundation_xl(
    heads: Sequence[int],
    window: int = FOUNDATION_WINDOW,
    reverse_start: bool = False,
    critic_stem_grad_scale: float = 0.25,
    include_critic: bool = True,
    **_kwargs,
) -> nn.Module:
    return KartFoundationPolicy(
        variant="foundation_xl",
        heads=list(heads),
        window=int(window),
        critic_stem_grad_scale=float(critic_stem_grad_scale),
        include_critic=bool(include_critic),
        reverse_start=reverse_start,
    )


register_backbone(BackboneSpec(
    id="mlp_82",
    label="经典轻量 MLP (82维)",
    description="原版 256×2 Tanh 网络，推理极快，完全支持离线网页 AI 司机、KSV 与指法导出。",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=False,
    min_repress_ticks=0,
    supports_live_driver=True,
    params_hint="~0.18M",
    recommended_for=("single", "lora"),
    builder=_build_mlp_82,
))

register_backbone(BackboneSpec(
    id="mlp_82_wide",
    label="宽容量 MLP (82维 · 512×3)",
    description="更大容量的 512×3 Tanh 策略网络，适合多图轻量底模与 LoRA 微调，仍原生兼容离线网页 AI 司机。",
    obs_dim=82,
    uses_window=False,
    pro_obs=False,
    twin_critic=False,
    min_repress_ticks=0,
    supports_live_driver=True,
    params_hint="~1.18M",
    recommended_for=("single", "base", "lora"),
    builder=_build_mlp_82_wide,
))

register_backbone(BackboneSpec(
    id="pro_137",
    label="Pro 时空滑窗架构 (137维)",
    description="16 帧因果 Conv1d + 12 门远眺路由编码 + 双 Gamma ResMLP，带 ≥160ms 人类指法冷却掩码。",
    obs_dim=PRO_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="~5.2M",
    recommended_for=("base", "lora", "single"),
    builder=_build_pro_137,
    default_window=16,
))

register_backbone(BackboneSpec(
    id="pro_137_xl",
    label="Pro XL 大容量底模 (137维)",
    description="768/1024 宽残差主干的通用底模，适合批量赛道/车型/改装/飞宠联合预训练。",
    obs_dim=PRO_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="~10.8M",
    recommended_for=("base",),
    builder=_build_pro_137_xl,
    default_window=16,
))

register_backbone(BackboneSpec(
    id="foundation_base",
    label="Foundation 多模态底模 (18.1M · 推荐底模)",
    description="64-Token 原生多模态双层 BEV + FiLM-SwiGLU (Actor 12.53M) + 84维成车物理条件 + 32帧因果历史 + PopArt 8-Query 池化双头 Critic (5.58M)。",
    obs_dim=FOUNDATION_NATIVE_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="18.11M (Actor 12.53M)",
    recommended_for=("base", "lora"),
    builder=_build_foundation_base,
    default_window=FOUNDATION_WINDOW,
    is_foundation=True,
    foundation_obs=True,
))

register_backbone(BackboneSpec(
    id="foundation_xl",
    label="Foundation XL 旗舰底模 (56.6M)",
    description="原生多模态双层 BEV + 8×512 FiLM-SwiGLU Actor (25.04M) + 4×1024 池化双头 PopArt Critic (31.60M)，专为大规模跨赛道/世代车型/改装/126飞宠底模设计。",
    obs_dim=FOUNDATION_NATIVE_OBS_DIM,
    uses_window=True,
    pro_obs=True,
    twin_critic=True,
    min_repress_ticks=10,
    supports_live_driver=False,
    params_hint="56.64M (Actor 25.04M)",
    recommended_for=("base", "lora"),
    builder=_build_foundation_xl,
    default_window=FOUNDATION_WINDOW,
    is_foundation=True,
    foundation_obs=True,
))
