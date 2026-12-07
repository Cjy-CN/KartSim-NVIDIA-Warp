"""Architecture-agnostic & Foundation-exact module-level LoRA (Low-Rank Adaptation) for KartSim RL policies.

Supports `nn.Linear` and `nn.Conv1d` layers across ANY registered policy architecture
(`mlp_82`, `mlp_82_wide`, `pro_137`, `pro_137_xl`, `foundation_base`, `foundation_xl`, and custom backbones).

Key guarantees:
- Exact identity initialization (`lora_B` = 0): right after `inject_lora()`, the adapted policy
  produces outputs bit-for-bit identical to the frozen base model.
- Base parameters remain frozen (`requires_grad=False`) during LoRA fine-tuning.
- Exact consensus presets for `KartFoundationPolicy`:
    - `foundation_track`: `r=16, alpha=32` on all `actor.blocks.i.attn.{q,k,v,out}_proj`,
      second-half `actor.blocks.i.ffn.{w_gate,w_up,w_down}`, and `actor.action_head` (`r_eff=13`).
      (`foundation_base`: 34 modules / 502,825 params; `foundation_xl`: 45 modules / 826,025 params)
    - `foundation_full_adapt`: adds `r=8, alpha=16` (`rank//2, alpha/2`) on all `actor.blocks.i.film`
      and `actor.physics_encoder.last`.
      (`foundation_base`: 41 modules / 584,745 params; `foundation_xl`: 54 modules / 972,457 params)
- Explicit manifest-based Dual Checkpoint Export (never relying on transient `requires_grad` during warmup):
    1. `extract_lora_state()` saves Actor A/B, calibrated last Critic block + value head, PopArt `(mu, m2, sigma, N)`,
       vehicle physics normalizer & schema digest, base SHA-256, and per-module effective ranks.
    2. `export_merged_state_dict()` folds `(alpha / rank) * (B @ A)` in FP32 back into standard `.weight` tensors,
       yielding a vanilla checkpoint directly compatible with authoritative Node `.ksv` and fingering `.json` export.
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_SCOPES = (
    "actor_only",
    "actor_and_heads",
    "all",
    "foundation_track",
    "foundation_full_adapt",
)
FOUNDATION_LORA_SCOPES = ("foundation_track", "foundation_full_adapt")


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    scope: str = "actor_only"
    train_norms: bool = True
    train_head_bias: bool = True

    def validate(self) -> "LoRAConfig":
        if not isinstance(self.rank, int) or not 1 <= self.rank <= 256:
            raise ValueError(f"LoRA rank 必须在 1..256 内：{self.rank}")
        if not math.isfinite(float(self.alpha)) or float(self.alpha) <= 0:
            raise ValueError(f"LoRA alpha 必须大于 0：{self.alpha}")
        if not 0.0 <= float(self.dropout) < 0.8:
            raise ValueError(f"LoRA dropout 必须在 [0, 0.8) 内：{self.dropout}")
        if self.scope not in LORA_SCOPES:
            raise ValueError(f"LoRA 范围无效：{self.scope}（可选：{'/'.join(LORA_SCOPES)}）")
        if self.scope in FOUNDATION_LORA_SCOPES:
            # Consensus spec: Foundation presets force dropout=0, train_norms=False, train_head_bias=False
            self.dropout = 0.0
            self.train_norms = False
            self.train_head_bias = False
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoRAConfig":
        scope = str(data.get("scope", "actor_only"))
        default_extra = scope not in FOUNDATION_LORA_SCOPES
        return cls(
            rank=int(data.get("rank", 16)),
            alpha=float(data.get("alpha", 32.0)),
            dropout=float(data.get("dropout", 0.0)),
            scope=scope,
            train_norms=bool(data.get("train_norms", default_extra)),
            train_head_bias=bool(data.get("train_head_bias", default_extra)),
        ).validate()


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen `nn.Linear` layer."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = min(int(rank), self.in_features, self.out_features)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        base_f32 = self.base.weight.detach().float()
        delta_f32 = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * float(self.scaling)
        return (base_f32 + delta_f32).to(dtype=self.base.weight.dtype)


class LoRAConv1d(nn.Module):
    """Low-rank adapter wrapping a frozen `nn.Conv1d` layer (exact merged kernel parity in FP32)."""

    def __init__(self, base: nn.Conv1d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_channels = base.in_channels
        self.out_channels = base.out_channels
        self.kernel_size = base.kernel_size[0]
        self.rank = min(int(rank), self.in_channels * self.kernel_size, self.out_channels)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_channels, self.kernel_size), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_channels, self.rank, 1), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = F.conv1d(
            self.drop(x),
            self.lora_A,
            bias=None,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
        )
        delta = F.conv1d(h, self.lora_B, bias=None, stride=1, padding=0) * self.scaling
        return out + delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta_w = torch.einsum(
            "or,rik->oik",
            self.lora_B.detach().float().squeeze(-1),
            self.lora_A.detach().float(),
        )
        merged_f32 = self.base.weight.detach().float() + delta_w * float(self.scaling)
        return merged_f32.to(dtype=self.base.weight.dtype)


def _actor_linear_names(policy: nn.Module) -> list[str]:
    names = []
    for name, module in policy.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and (
            name.startswith("actor") or ".actor" in name
        ):
            names.append(name)
    return names


def _is_final_actor_head(name: str, actor_names: list[str]) -> bool:
    if name in ("actor_head", "actor.action_head") or name.endswith((".actor_head", ".action_head")):
        return True
    if actor_names and name == actor_names[-1] and name.startswith("actor."):
        return True
    return False


def should_adapt_module(name: str, module: nn.Module, scope: str, actor_names: list[str]) -> bool:
    if not isinstance(module, (nn.Linear, nn.Conv1d)):
        return False
    if scope == "all":
        return True
    is_actor = name.startswith("actor") or ".actor" in name
    if not is_actor:
        return False
    if scope == "actor_and_heads":
        return True
    return not _is_final_actor_head(name, actor_names)


def _set_submodule(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = (
            parent[int(part)]
            if part.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList))
            else getattr(parent, part)
        )
    last = parts[-1]
    if last.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(last)] = replacement
    else:
        setattr(parent, last, replacement)


def _build_foundation_targets(policy: nn.Module, cfg: LoRAConfig) -> list[tuple[str, nn.Linear, int, float]]:
    """Build and strictly verify exact consensus LoRA targets for `foundation_track` / `foundation_full_adapt`."""
    actor = getattr(policy, "actor", None)
    blocks = getattr(actor, "blocks", None) if actor is not None else None
    if actor is None or not isinstance(blocks, nn.ModuleList) or len(blocks) < 2 or len(blocks) % 2 != 0:
        raise ValueError(
            f"LoRA preset {cfg.scope!r} 仅适用于 KartFoundationPolicy（缺少有效的 actor.blocks 结构）。"
        )

    L = len(blocks)
    half = L // 2
    full_adapt = cfg.scope == "foundation_full_adapt"
    r_main = int(cfg.rank)
    alpha_main = float(cfg.alpha)
    r_cond = max(1, r_main // 2)
    alpha_cond = alpha_main / 2.0

    spec_list: list[tuple[str, int, float]] = []
    for i in range(L):
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            spec_list.append((f"actor.blocks.{i}.attn.{proj}", r_main, alpha_main))
        if i >= half:
            for w in ("w_gate", "w_up", "w_down"):
                spec_list.append((f"actor.blocks.{i}.ffn.{w}", r_main, alpha_main))
        if full_adapt:
            spec_list.append((f"actor.blocks.{i}.film", r_cond, alpha_cond))

    spec_list.append(("actor.action_head", r_main, alpha_main))
    if full_adapt:
        spec_list.append(("actor.physics_encoder.last", r_cond, alpha_cond))

    expected_count = 4 * L + 3 * (L - half) + 1 + ((L + 1) if full_adapt else 0)
    if len(spec_list) != expected_count:
        raise ValueError(f"Foundation LoRA 目标数量异常：预期 {expected_count}，实际 {len(spec_list)}")

    module_map = dict(policy.named_modules())
    d_model = int(getattr(actor, "d_model", 0))
    ffn_dim = int(getattr(actor, "ffn_dim", 0))
    z_dim = int(getattr(actor, "z_dim", 0))
    out_actions = sum(getattr(policy, "heads", [4, 3, 2, 2, 2]))

    resolved: list[tuple[str, nn.Linear, int, float]] = []
    for dotted, r, alpha in spec_list:
        mod = module_map.get(dotted)
        if not isinstance(mod, nn.Linear):
            raise ValueError(f"Foundation LoRA 目标层缺失或类型错误：{dotted}（实际：{type(mod).__name__}）")
        # Strict shape check
        if ".attn." in dotted and (mod.in_features, mod.out_features) != (d_model, d_model):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(d_model, d_model)}，实际 {(mod.in_features, mod.out_features)}")
        elif dotted.endswith((".w_gate", ".w_up")) and (mod.in_features, mod.out_features) != (d_model, ffn_dim):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(d_model, ffn_dim)}，实际 {(mod.in_features, mod.out_features)}")
        elif dotted.endswith(".w_down") and (mod.in_features, mod.out_features) != (ffn_dim, d_model):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(ffn_dim, d_model)}，实际 {(mod.in_features, mod.out_features)}")
        elif dotted.endswith(".film") and (mod.in_features, mod.out_features) != (z_dim, 4 * d_model):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(z_dim, 4 * d_model)}，实际 {(mod.in_features, mod.out_features)}")
        elif dotted == "actor.action_head" and (mod.in_features, mod.out_features) != (d_model, out_actions):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(d_model, out_actions)}，实际 {(mod.in_features, mod.out_features)}")
        elif dotted == "actor.physics_encoder.last" and (mod.in_features, mod.out_features) != (z_dim, z_dim):
            raise ValueError(f"{dotted} 形状不匹配：预期 {(z_dim, z_dim)}，实际 {(mod.in_features, mod.out_features)}")
        resolved.append((dotted, mod, r, alpha))
    return resolved


def inject_lora(policy: nn.Module, cfg: LoRAConfig) -> dict[str, Any]:
    """Freeze all base weights and inject LoRA adapters in-place across matched modules."""
    cfg.validate()
    if any(isinstance(m, (LoRALinear, LoRAConv1d)) for m in policy.modules()):
        raise ValueError("当前模型已经注入过 LoRA 适配器，不能重复调用 inject_lora。")

    for param in policy.parameters():
        param.requires_grad_(False)

    adapted: list[str] = []
    module_ranks: dict[str, int] = {}

    if cfg.scope in FOUNDATION_LORA_SCOPES:
        if hasattr(policy, "set_critic_stem_grad_scale"):
            policy.set_critic_stem_grad_scale(0.0)
        targets = _build_foundation_targets(policy, cfg)
        for name, linear_mod, r, alpha in targets:
            wrapped = LoRALinear(linear_mod, r, alpha, dropout=0.0)
            _set_submodule(policy, name, wrapped)
            adapted.append(name)
            module_ranks[name] = int(wrapped.rank)
    else:
        actor_names = _actor_linear_names(policy)
        candidates = [
            (name, module)
            for name, module in list(policy.named_modules())
            if name and should_adapt_module(name, module, cfg.scope, actor_names)
        ]
        if not candidates:
            raise ValueError(f"LoRA scope={cfg.scope!r} 在当前模型中未匹配到任何可适配的 Linear/Conv1d 层。")

        for name, module in candidates:
            if isinstance(module, nn.Linear):
                wrapped_mod: nn.Module = LoRALinear(module, cfg.rank, cfg.alpha, cfg.dropout)
            elif isinstance(module, nn.Conv1d):
                wrapped_mod = LoRAConv1d(module, cfg.rank, cfg.alpha, cfg.dropout)
            else:
                continue
            _set_submodule(policy, name, wrapped_mod)
            adapted.append(name)
            module_ranks[name] = int(getattr(wrapped_mod, "rank", cfg.rank))

        if cfg.train_norms:
            for name, module in policy.named_modules():
                if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
                    if cfg.scope == "all" or name.startswith("actor") or ".actor" in name:
                        for param in module.parameters():
                            param.requires_grad_(True)

        if cfg.train_head_bias:
            for name, module in policy.named_modules():
                if _is_final_actor_head(name, actor_names):
                    target_bias = getattr(module, "bias", None)
                    if target_bias is None and isinstance(module, LoRALinear):
                        target_bias = module.base.bias
                    if target_bias is not None:
                        target_bias.requires_grad_(True)

    setattr(policy, "_lora_config", cfg.to_dict())
    setattr(policy, "_lora_adapted_modules", adapted)
    setattr(policy, "_lora_module_ranks", module_ranks)
    setattr(policy, "_lora_phase", "actor_lora_only")

    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total = sum(p.numel() for p in policy.parameters())
    return {
        "trainable_params": trainable,
        "actor_lora_params": actor_lora_parameter_count(policy),
        "actor_lora_fp16_bytes": actor_lora_parameter_count(policy) * 2,
        "total_params": total,
        "trainable_ratio": trainable / max(1, total),
        "adapted_count": len(adapted),
        "adapted_modules": adapted,
        "module_ranks": module_ranks,
        "config": cfg.to_dict(),
    }


def is_lora_policy(policy: nn.Module) -> bool:
    return any(isinstance(m, (LoRALinear, LoRAConv1d)) for m in policy.modules())


def actor_lora_named_parameters(policy: nn.Module) -> dict[str, nn.Parameter]:
    """Return all `.lora_A` and `.lora_B` parameters regardless of transient `requires_grad` state."""
    out: dict[str, nn.Parameter] = {}
    for mod_name, module in policy.named_modules():
        if isinstance(module, (LoRALinear, LoRAConv1d)):
            out[f"{mod_name}.lora_A"] = module.lora_A
            out[f"{mod_name}.lora_B"] = module.lora_B
    return out


def actor_lora_parameter_count(policy: nn.Module) -> int:
    return sum(p.numel() for p in actor_lora_named_parameters(policy).values())


def foundation_critic_tail_named_parameters(policy: nn.Module) -> dict[str, nn.Parameter]:
    """Return the calibrated Critic tail (`critic.blocks.<last>.*` and `critic.head.*`) for Foundation policies."""
    if not getattr(policy, "is_foundation_policy", False):
        return {}
    critic = getattr(policy, "critic", None)
    if critic is None or not hasattr(critic, "blocks") or len(critic.blocks) == 0:
        return {}
    last_idx = len(critic.blocks) - 1
    prefixes = (f"critic.blocks.{last_idx}.", "critic.head.")
    return {
        name: param
        for name, param in policy.named_parameters()
        if name.startswith(prefixes)
    }


def set_foundation_lora_phase(policy: nn.Module, phase: str) -> list[nn.Parameter]:
    """Switch Foundation LoRA training phase between 2-rollout Critic warmup and full LoRA adaptation.

    - `phase == "warmup"`: Freeze ALL Actor weights & LoRA adapters (`requires_grad=False`) so AdamW weight decay
      cannot alter Actor parameters; unfreeze ONLY `critic.blocks[-1]` + `critic.head`, and set stem grad scale = `0.0`.
    - `phase == "adapt"`: Unfreeze Actor LoRA A/B parameters alongside `critic.blocks[-1]` + `critic.head`, keeping
      base Actor/Stem weights frozen and stem grad scale = `0.0`.
    - `phase == "actor_lora_only"`: Unfreeze ONLY Actor LoRA A/B parameters (Critic completely frozen).
    """
    if phase not in ("warmup", "adapt", "actor_lora_only"):
        raise ValueError(f"Unknown Foundation LoRA phase: {phase!r}")
    if hasattr(policy, "set_critic_stem_grad_scale"):
        policy.set_critic_stem_grad_scale(0.0)

    for p in policy.parameters():
        p.requires_grad_(False)

    lora_params = actor_lora_named_parameters(policy)
    critic_tail = foundation_critic_tail_named_parameters(policy)

    if phase in ("adapt", "actor_lora_only"):
        for p in lora_params.values():
            p.requires_grad_(True)
    if phase in ("warmup", "adapt"):
        for p in critic_tail.values():
            p.requires_grad_(True)

    setattr(policy, "_lora_phase", phase)
    return trainable_parameters(policy)


def trainable_parameters(policy: nn.Module) -> list[nn.Parameter]:
    return [p for p in policy.parameters() if p.requires_grad]


def compute_state_dict_sha256(state_dict: dict[str, torch.Tensor], actor_only: bool = False) -> str:
    """Compute a deterministic SHA-256 digest of tensor shapes, dtypes, and raw little-endian bytes."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        if actor_only and not key.startswith("actor."):
            continue
        t = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def extract_lora_state(
    policy: nn.Module,
    cfg: LoRAConfig | None = None,
    base_meta: dict[str, Any] | None = None,
    actor_fp16: bool = False,
) -> dict[str, Any]:
    """Manifest-driven LoRA state extraction (independent of transient `requires_grad` during warmup)."""
    lora_params = actor_lora_named_parameters(policy)
    critic_tail = foundation_critic_tail_named_parameters(policy)

    lora_tensors: dict[str, torch.Tensor] = {}
    for name, param in lora_params.items():
        t = param.detach().cpu().clone()
        lora_tensors[name] = t.to(torch.float16) if actor_fp16 else t

    critic_tail_tensors: dict[str, torch.Tensor] = {
        name: param.detach().cpu().clone()
        for name, param in critic_tail.items()
    }

    extra_tensors: dict[str, torch.Tensor] = {}
    for name, param in policy.named_parameters():
        if name in lora_params or name in critic_tail:
            continue
        if param.requires_grad:
            extra_tensors[name] = param.detach().cpu().clone()

    norm_buffers: dict[str, torch.Tensor] = {}
    all_buffers = dict(policy.named_buffers())
    tracked_buffer_names = (
        "obs_mean",
        "obs_var",
        "obs_count",
        "critic.popart_mu",
        "critic.popart_m2",
        "critic.popart_sigma",
        "critic.popart_count",
        "veh_normalizer.veh_median",
        "veh_normalizer.veh_scale",
        "veh_normalizer.fitted",
    )
    for buf_name in tracked_buffer_names:
        if buf_name in all_buffers:
            norm_buffers[buf_name] = all_buffers[buf_name].detach().cpu().clone()

    module_ranks = {
        name: int(module.rank)
        for name, module in policy.named_modules()
        if isinstance(module, (LoRALinear, LoRAConv1d))
    }
    meta = dict(base_meta or {})
    veh_norm = getattr(policy, "veh_normalizer", None)
    veh_digest = veh_norm.schema_digest() if veh_norm is not None and hasattr(veh_norm, "schema_digest") else ""

    manifest = {
        "arch": str(meta.get("arch") or getattr(policy, "variant", "")),
        "obs_schema": str(getattr(policy, "obs_schema", meta.get("obs_schema", ""))),
        "veh_schema_digest": veh_digest,
        "base_sha256": str(meta.get("base_sha256") or ""),
        "adapted_modules": list(module_ranks.keys()),
        "module_ranks": module_ranks,
        "actor_lora_params": sum(t.numel() for t in lora_tensors.values()),
        "actor_lora_fp16": bool(actor_fp16),
        "lora_phase": str(getattr(policy, "_lora_phase", "adapt")),
        "has_critic_tail": bool(critic_tail_tensors),
        "has_popart": "critic.popart_mu" in norm_buffers,
    }

    return {
        "lora_version": 2,
        "config": cfg.to_dict() if cfg is not None else copy.deepcopy(getattr(policy, "_lora_config", {})),
        "manifest": manifest,
        "base_meta": meta,
        "lora_tensors": lora_tensors,
        "extra_tensors": extra_tensors,
        "critic_tail_tensors": critic_tail_tensors,
        "norm_buffers": norm_buffers,
    }


@torch.no_grad()
def load_lora_state(
    policy: nn.Module,
    lora_ckpt: dict[str, Any],
    load_norm_buffers: bool = False,
) -> None:
    """Load saved LoRA tensors (+ Foundation Critic tail & PopArt statistics) into a LoRA-injected policy."""
    manifest = lora_ckpt.get("manifest")
    if isinstance(manifest, dict) and isinstance(manifest.get("module_ranks"), dict):
        expected_ranks = {str(k): int(v) for k, v in manifest["module_ranks"].items()}
        actual_ranks = {
            name: int(module.rank)
            for name, module in policy.named_modules()
            if isinstance(module, (LoRALinear, LoRAConv1d))
        }
        if expected_ranks != actual_ranks:
            raise ValueError(
                f"LoRA 模块清单或有效秩不匹配：预期 {len(expected_ranks)} 层，实际 {len(actual_ranks)} 层。"
            )

    params = dict(policy.named_parameters())
    for bucket in ("lora_tensors", "extra_tensors", "critic_tail_tensors"):
        for key, value in (lora_ckpt.get(bucket) or {}).items():
            if key not in params:
                # Allow actor-only deployment policies (`critic=None`) to skip `critic_tail_tensors`
                if bucket == "critic_tail_tensors" and getattr(policy, "critic", None) is None:
                    continue
                raise KeyError(f"LoRA 参数 {key} 在当前模型中不存在，请检查底模架构与 LoRA 范围是否匹配。")
            params[key].copy_(value.to(device=params[key].device, dtype=params[key].dtype))

    buffers = dict(policy.named_buffers())
    saved_buffers = lora_ckpt.get("norm_buffers") or {}
    for key, value in saved_buffers.items():
        is_foundation_stat = key.startswith(("critic.popart_", "veh_normalizer."))
        if (load_norm_buffers or is_foundation_stat) and key in buffers:
            buffers[key].copy_(value.to(device=buffers[key].device, dtype=buffers[key].dtype))


@torch.no_grad()
def export_merged_state_dict(policy: nn.Module) -> dict[str, torch.Tensor]:
    """Fold every LoRALinear / LoRAConv1d in FP32 into standard vanilla `.weight` / `.bias` state_dict keys."""
    lora_modules = {
        name: module
        for name, module in policy.named_modules()
        if isinstance(module, (LoRALinear, LoRAConv1d))
    }
    raw_state = policy.state_dict()
    merged: dict[str, torch.Tensor] = {}
    handled_prefixes = tuple(f"{name}." for name in lora_modules)

    for key, value in raw_state.items():
        if handled_prefixes and key.startswith(handled_prefixes):
            continue
        merged[key] = value.detach().cpu().clone()

    for name, module in lora_modules.items():
        merged[f"{name}.weight"] = module.merged_weight().cpu().clone()
        if module.base.bias is not None:
            merged[f"{name}.bias"] = module.base.bias.detach().cpu().clone()

    return merged
