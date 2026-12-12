"""Consensus KartSim Foundation + LoRA Architecture (`foundation_base` & `foundation_xl`).

Jointly designed and verified against KartSim's dual physics engines (`Warp` GPU + `Node V8` authoritative):
1. 64-Token Multimodal Scene Tokenizer (`FoundationObs` native + lossless `pro137_bridge_v1` adapter):
   - Slot 0:      `CLS` = `slots[0] + source_emb[src] + cls_vehicle(z_vehicle)` (84-dim post-build/post-pet `VehicleTuning`)
   - Slots 1..24: 2-Layer (Support + Landing) x 32-Channel BEV `[B, 2, 32, 24, 13]` -> `6x4` patch tokens (`query_known` validity)
   - Slot 25:     `foot` `[B, 187]` instantaneous dynamics + LiDAR + wheel surface + fork context (with skip connection to readout)
   - Slots 26..41: `main_route` `[B, 16, 30]` metric lookahead gates
   - Slots 42..53: `alt_route` `[B, 12, 30]` fork/shortcut branch gates (shared route MLP, independent slots & mask)
   - Slots 54..59: `obstacles` `[B, 6, 20]` dynamic obstacle states with per-field `known` bits
   - Slots 60..63: `history` `[B, 32, 129]` causal dilated `Conv1d` (exact RF = 32), multi-scale summary tokens `[7, 15, 23, 31]`
2. Pre-LN (affine=False) + Zero-Centered Small-Init FiLM + LayerScale(0.1) + SwiGLU Actor Trunk:
   - Global key mask SDPA (`key_valid[:, None, None, :]`) + post-residual invalid-query zeroing (NaN-free even with CLS-only valid)
   - Exact `>= 160 ms` physical-key release-to-repress cooldown masking + FP32 log-softmax & masked entropy
3. Asymmetric 8-Query Cross-Attention Pooled Twin-Gamma Critic (`[V_short, V_long]`) with PopArt Value Normalization:
   - Controlled stem value-gradient Valve (`critic_stem_grad_scale`: `0.25` Stage 1 -> `0.10` Stage 2 -> `0.0` LoRA)
   - Sequence length reduced `64 -> 8 -> 1` before deep FiLM-ResMLP trunk (`c=512` Base / `c=1024` XL)
   - Dedicated `predict_actor()` path for low-latency closed-loop `.ksv` & standard fingering `.json` generation without loading Critic
4. `SingleFrameHistoryBuffer`:
   - Stores `[T + 31, B, 64]` single-frame tape + episode ages (`25.8x` smaller than `[T, B, 32, 64]`), preserving cross-rollout prefix
     with zero cross-episode reset leakage and exact `done == 2` transient `final_obs` bootstrap windows.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from action_space import HEADS
from pro_model import DYN_INDICES, PRO_OBS_DIM, build_valid_logit_mask

OBS_SCHEMA_BRIDGE = "pro137_bridge_v1"
OBS_SCHEMA_NATIVE = "foundation_obs_v1"

FOUNDATION_TOKENS = 64
FOUNDATION_WINDOW = 32
FOUNDATION_DYN_DIM = 64
FOUNDATION_VEH_DIM = 84
FOUNDATION_BEV_LAYERS = 2
FOUNDATION_BEV_CHANNELS = 32
FOUNDATION_BEV_H = 24
FOUNDATION_BEV_W = 13
FOUNDATION_FOOT_DIM = 187
FOUNDATION_MAIN_GATES = 16
FOUNDATION_ALT_GATES = 12
FOUNDATION_GATE_VAL_DIM = 12
FOUNDATION_GATE_FLAG_DIM = 3
FOUNDATION_OBSTACLES = 6
FOUNDATION_OBSTACLE_VAL_DIM = 10
FOUNDATION_HIST_INDICES = (7, 15, 23, 31)

# Packed flat wire layout for native `foundation_obs_v1` across Node (`KRL1`) and Warp (`obs_t`)
BEV_CELL_PACKED_DIM = 14
NATIVE_OFF_DYN = 0                  # 64 floats (0..63)
NATIVE_OFF_LIDAR = 64               # 22 floats (64..85)
NATIVE_OFF_FINISH = 86              # 2 floats  (86..87)
NATIVE_OFF_WHEEL_SURF = 88          # 32 floats (88..119)
NATIVE_OFF_FORK_CTX = 120           # 3 floats  (120..122)
NATIVE_OFF_VEH_PHYS = 123           # 84 floats (123..206)
NATIVE_OFF_VEH_PRESENT = 207        # 1 float   (207)
NATIVE_OFF_MAIN_ROUTE = 208         # 16 * 16 = 256 floats (208..463)
NATIVE_OFF_ALT_ROUTE = 464          # 12 * 16 = 192 floats (464..655)
NATIVE_OFF_OBSTACLES = 656          # 6 * 12  = 72 floats  (656..727)
NATIVE_OFF_BEV = 728                # 2 * 24 * 13 * 14 = 8736 floats (728..9463)
FOUNDATION_NATIVE_OBS_DIM = 9464

MAIN_GATE_TARGETS_M: tuple[float, ...] = (
    4.0, 8.0, 13.0, 19.0, 26.0, 34.0, 44.0, 56.0,
    70.0, 86.0, 104.0, 125.0, 148.0, 174.0, 204.0, 240.0,
)
BEV_X_START_M = -4.0
BEV_X_STEP_M = 2.5
BEV_Z_STEP_M = 2.0
BEV_Z_CENTER_COL = 6

# Channel index inside each 32-dim BEV layer (`[rel_y(1), normal(3), aux(3), road(1), cmd_params(4),
# surf_1h(8), cmd_1h(6), rail(1), query_known(1), face_valid(1), clearance_blocked(1), reach_known(1), reach_score(1)]`)
BEV_CH_RAIL_PRESENT = 26
BEV_CH_QUERY_KNOWN = 27
BEV_CH_FACE_VALID = 28
BEV_CH_CLEARANCE_BLOCKED = 29
BEV_CH_REACH_KNOWN = 30
BEV_CH_REACH_SCORE = 31

# Twin-Gamma discounts & GAE lambdas fixed by consensus
POPART_GAMMAS = (0.995, 0.9992)
POPART_LAMBDAS = (0.95, 0.98)

# Exact 84 canonical post-build, post-tier, post-flying-pet `VehicleTuning` fields (`core[64] + extra[20]`)
VEHICLE_TUNING_CORE_64: tuple[str, ...] = (
    # 0..7: longitudinal propulsion & drag
    "mass", "forward_accel", "backward_accel", "start_forward_accel_speed",
    "air_friction", "drag_factor", "grip_brake", "slip_brake",
    # 8..15: steering, grip & chassis type
    "max_steer_deg", "steer_constraint", "front_grip_factor", "rear_grip_factor",
    "steer_lean_factor", "drift_lean_factor", "wheel_position", "motorcycle_type",
    # 16..23: separate raw OBB / wheel extents + runtime scale + suspension
    "raw_half_width", "raw_half_length", "raw_height", "scale_x",
    "scale_y", "suspension_spring", "suspension_pos_damp", "suspension_neg_damp",
    # 24..31: drift dynamics & gauge retention
    "drift_trig_factor", "drift_trig_time", "drift_slip_factor", "drift_escape_force",
    "corner_draw_factor", "drift_max_gauge", "drift_preserve_pct", "drift_gauge_factor",
    # 32..39: speed charge & normal/transform boost strength
    "charge_boost_by_speed", "charge_boost_by_speed_added", "auto_charge_low_speed", "drift_gauge_reset",
    "normal_booster_time", "start_booster_time_speed", "boost_accel_factor", "trans_accel_factor",
    # 40..47: mini-boost, transform timing & dual-boost window
    "drift_boost_mul_accel", "drift_boost_tick", "use_transform_booster", "transform_time",
    "is_transform_auto_charge", "dual_booster_enabled", "dual_tick_min", "dual_tick_max",
    # 48..55: dual-boost force, nitro slots, charger & exceed/inst-accel
    "dual_mul_accel", "dual_trans_low_speed", "speed_slot_count", "charger_enabled",
    "charger_use_count", "charger_use_time", "inst_accel_factor", "inst_accel_cooldown_ms",
    # 56..63: exceed gauge & wall-collision velocity loss
    "inst_accel_gauge_length", "inst_accel_min_usable", "charge_inst_by_boost", "charge_inst_by_grip",
    "charge_inst_by_wall", "wall_coll_cooldown_ms", "wall_coll_min_vel_loss", "wall_coll_max_vel_loss",
)

VEHICLE_TUNING_EXTRA_20: tuple[str, ...] = (
    "wall_coll_min_vel_bound",
    "charge_inst_by_boost_added",
    "charge_inst_by_wall_added",
    "inst_accel_min_vel_bound",
    "inst_accel_min_vel_loss",
    "team_booster_time",
    "speed_slot_capacity",
    "clip_ms_0",
    "clip_ms_1",
    "clip_ms_2",
    "clip_ms_3",
    "clip_ms_4",
    "clip_ms_5",
    "clip_ms_6",
    "team_booster",
    "team_booster_direct",
    "dual_boost_auto",
    "dual_boost_auto_arm",
    "dual_boost_assist",
    "grip_race_mode",
)

VEHICLE_TUNING_84_FIELDS: tuple[str, ...] = VEHICLE_TUNING_CORE_64 + VEHICLE_TUNING_EXTRA_20
assert len(VEHICLE_TUNING_84_FIELDS) == FOUNDATION_VEH_DIM

VEHICLE_MS_FIELDS: frozenset[str] = frozenset({
    "normal_booster_time",
    "team_booster_time",
    "start_booster_time_speed",
    "drift_boost_tick",
    "transform_time",
    "charger_use_time",
    "inst_accel_cooldown_ms",
    "wall_coll_cooldown_ms",
    "clip_ms_0",
    "clip_ms_1",
    "clip_ms_2",
    "clip_ms_3",
    "clip_ms_4",
    "clip_ms_5",
    "clip_ms_6",
})

VEHICLE_CLIP_SENTINEL_FIELDS: frozenset[str] = frozenset({
    f"clip_ms_{i}" for i in range(7)
})

VEHICLE_DEG_FIELDS: frozenset[str] = frozenset({"max_steer_deg"})

VEHICLE_PCT_FIELDS: frozenset[str] = frozenset({
    "dual_tick_min",
    "dual_tick_max",
    "drift_preserve_pct",
})

VEHICLE_BOOL_FIELDS: frozenset[str] = frozenset({
    "motorcycle_type",
    "drift_gauge_reset",
    "use_transform_booster",
    "is_transform_auto_charge",
    "dual_booster_enabled",
    "charger_enabled",
    "team_booster",
    "team_booster_direct",
    "dual_boost_auto",
    "dual_boost_auto_arm",
    "dual_boost_assist",
    "grip_race_mode",
})

VEHICLE_BOOL_MASK_84: tuple[bool, ...] = tuple(f in VEHICLE_BOOL_FIELDS for f in VEHICLE_TUNING_84_FIELDS)


def extract_veh_phys_84(source: Any) -> torch.Tensor:
    """Convert a `VehicleTuning` struct or mapping into an 84-dim unit-standardized float32 tensor.

    Unit rules:
    - Millisecond durations -> seconds (`/ 1000.0`); negative animation sentinels (`clip_ms_* < 0`) -> `0.0`.
    - Steering angle `max_steer_deg` -> radians (`* pi / 180`).
    - Percentage windows (`dual_tick_min`, `dual_tick_max`, `drift_preserve_pct`) -> `[0, 1]` ratio (`/ 100.0` when `> 1.5` or integer tick pct).
      Note: in KartSim `dualBoosterTickMin/Max` are integer ticks/percent-like counts (e.g. `20..50`) -> `/ 100.0`.
    - Booleans -> `{0.0, 1.0}`.
    """
    getter = (lambda k: source[k]) if isinstance(source, dict) else (lambda k: getattr(source, k))
    vals = []
    for name in VEHICLE_TUNING_84_FIELDS:
        raw = float(getter(name))
        if name in VEHICLE_BOOL_FIELDS:
            val = 1.0 if raw > 0.5 else 0.0
        elif name in VEHICLE_CLIP_SENTINEL_FIELDS:
            val = 0.0 if raw < 0.0 else (raw / 1000.0)
        elif name in VEHICLE_MS_FIELDS:
            val = raw / 1000.0
        elif name in VEHICLE_DEG_FIELDS:
            val = raw * (math.pi / 180.0)
        elif name in ("dual_tick_min", "dual_tick_max"):
            val = raw / 100.0
        elif name == "drift_preserve_pct" and raw > 1.5:
            val = raw / 100.0
        else:
            val = raw
        vals.append(val)
    return torch.tensor(vals, dtype=torch.float32)


class VehPhysNormalizer(nn.Module):
    """Robust deduplicated-cohort `clip(asinh((x - median) / scale), -5, 5)` normalizer for 84-dim `veh_phys`."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("veh_median", torch.zeros(FOUNDATION_VEH_DIM, dtype=torch.float32))
        self.register_buffer("veh_scale", torch.ones(FOUNDATION_VEH_DIM, dtype=torch.float32))
        self.register_buffer("bool_mask", torch.tensor(VEHICLE_BOOL_MASK_84, dtype=torch.bool), persistent=False)
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_deduplicated(self, raw_batch: torch.Tensor, round_decimals: int = 6) -> int:
        """Fit median and `max(IQR / 1.349, 1e-3)` over unique effective physics signatures."""
        if raw_batch.ndim != 2 or raw_batch.shape[-1] != FOUNDATION_VEH_DIM:
            raise ValueError(f"Expected [N, 84] vehicle physics tensor, got {tuple(raw_batch.shape)}")
        x = raw_batch.detach().float().cpu()
        scale_factor = 10.0 ** round_decimals
        rounded = torch.round(x * scale_factor) / scale_factor
        unique_x = torch.unique(rounded, dim=0)
        if unique_x.shape[0] == 0:
            return 0
        med = unique_x.median(dim=0).values
        q75 = torch.quantile(unique_x, 0.75, dim=0)
        q25 = torch.quantile(unique_x, 0.25, dim=0)
        iqr_std = (q75 - q25) / 1.349
        fallback_std = unique_x.std(dim=0, unbiased=False)
        scale = torch.where(iqr_std > 1e-4, iqr_std, torch.clamp(fallback_std, min=1e-3))
        scale = torch.clamp(scale, min=1e-3)

        bool_cpu = self.bool_mask.cpu()
        med = torch.where(bool_cpu, torch.zeros_like(med), med)
        scale = torch.where(bool_cpu, torch.ones_like(scale), scale)

        self.veh_median.copy_(med.to(self.veh_median.device))
        self.veh_scale.copy_(scale.to(self.veh_scale.device))
        self.fitted.fill_(True)
        return int(unique_x.shape[0])

    def forward(self, raw_veh_phys: torch.Tensor) -> torch.Tensor:
        x = raw_veh_phys.float()
        centered = (x - self.veh_median) / torch.clamp(self.veh_scale, min=1e-4)
        warped = torch.asinh(centered).clamp(-5.0, 5.0)
        return torch.where(self.bool_mask, x.clamp(0.0, 1.0), warped)

    def schema_digest(self) -> str:
        payload = {
            "version": "veh_phys_84_v1",
            "fields": list(VEHICLE_TUNING_84_FIELDS),
            "ms_fields": sorted(VEHICLE_MS_FIELDS),
            "clip_sentinel_fields": sorted(VEHICLE_CLIP_SENTINEL_FIELDS),
            "deg_fields": sorted(VEHICLE_DEG_FIELDS),
            "pct_fields": sorted(VEHICLE_PCT_FIELDS),
            "bool_fields": sorted(VEHICLE_BOOL_FIELDS),
            "fitted": bool(self.fitted.item()),
            "median": [round(float(v), 7) for v in self.veh_median.detach().cpu().tolist()],
            "scale": [round(float(v), 7) for v in self.veh_scale.detach().cpu().tolist()],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]


def critic_input(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity in forward pass; scales backward gradient by `scale` (`0.0` detaches completely)."""
    s = float(scale)
    if s <= 0.0:
        return x.detach()
    if s == 1.0:
        return x
    xd = x.detach()
    return xd + s * (x - xd)


@dataclass
class FoundationObs:
    """Structured multimodal batch contract for `foundation_obs_v1` and `pro137_bridge_v1`."""

    veh_phys: torch.Tensor                  # [B, 84] float
    veh_present: torch.Tensor               # [B] bool
    obs_source: torch.Tensor                # [B] int64: 0 = pro137_bridge_v1, 1 = foundation_obs_v1
    bev: torch.Tensor                       # [B, 2, 32, 24, 13] float
    foot: torch.Tensor                      # [B, 187] float
    main_route_val: torch.Tensor            # [B, 16, 12] float
    main_route_known: torch.Tensor          # [B, 16, 12] bool
    main_route_flags: torch.Tensor          # [B, 16, 3] float
    main_route_flags_known: torch.Tensor    # [B, 16, 3] bool
    main_route_valid: torch.Tensor          # [B, 16] bool
    alt_route_val: torch.Tensor             # [B, 12, 12] float
    alt_route_known: torch.Tensor           # [B, 12, 12] bool
    alt_route_flags: torch.Tensor           # [B, 12, 3] float
    alt_route_flags_known: torch.Tensor     # [B, 12, 3] bool
    alt_route_valid: torch.Tensor           # [B, 12] bool
    obstacles_val: torch.Tensor             # [B, 6, 10] float
    obstacles_known: torch.Tensor           # [B, 6, 10] bool
    obstacles_valid: torch.Tensor           # [B, 6] bool
    history_val: torch.Tensor               # [B, 32, 64] float
    history_known: torch.Tensor             # [B, 32, 64] bool
    history_valid_frame: torch.Tensor       # [B, 32] bool
    bev_valid: torch.Tensor | None = None           # Optional [B, 24] bool override
    foot_valid: torch.Tensor | None = None          # Optional [B] bool override (default all True)
    history_token_valid: torch.Tensor | None = None # Optional [B, 4] bool override (default all True)
    valid_logit_mask: torch.Tensor | None = None    # Optional [B, sum(heads)] bool override

    @property
    def batch_size(self) -> int:
        return int(self.foot.shape[0])

    @property
    def device(self) -> torch.device:
        return self.foot.device

    def validate_schema(self) -> "FoundationObs":
        B = int(self.foot.shape[0])
        expected = (
            ("veh_phys", self.veh_phys, (B, FOUNDATION_VEH_DIM)),
            ("veh_present", self.veh_present, (B,)),
            ("obs_source", self.obs_source, (B,)),
            ("bev", self.bev, (B, FOUNDATION_BEV_LAYERS, FOUNDATION_BEV_CHANNELS, FOUNDATION_BEV_H, FOUNDATION_BEV_W)),
            ("foot", self.foot, (B, FOUNDATION_FOOT_DIM)),
            ("main_route_val", self.main_route_val, (B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_VAL_DIM)),
            ("main_route_known", self.main_route_known, (B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_VAL_DIM)),
            ("main_route_flags", self.main_route_flags, (B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_FLAG_DIM)),
            ("main_route_flags_known", self.main_route_flags_known, (B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_FLAG_DIM)),
            ("main_route_valid", self.main_route_valid, (B, FOUNDATION_MAIN_GATES)),
            ("alt_route_val", self.alt_route_val, (B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_VAL_DIM)),
            ("alt_route_known", self.alt_route_known, (B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_VAL_DIM)),
            ("alt_route_flags", self.alt_route_flags, (B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_FLAG_DIM)),
            ("alt_route_flags_known", self.alt_route_flags_known, (B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_FLAG_DIM)),
            ("alt_route_valid", self.alt_route_valid, (B, FOUNDATION_ALT_GATES)),
            ("obstacles_val", self.obstacles_val, (B, FOUNDATION_OBSTACLES, FOUNDATION_OBSTACLE_VAL_DIM)),
            ("obstacles_known", self.obstacles_known, (B, FOUNDATION_OBSTACLES, FOUNDATION_OBSTACLE_VAL_DIM)),
            ("obstacles_valid", self.obstacles_valid, (B, FOUNDATION_OBSTACLES)),
            ("history_val", self.history_val, (B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM)),
            ("history_known", self.history_known, (B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM)),
            ("history_valid_frame", self.history_valid_frame, (B, FOUNDATION_WINDOW)),
        )
        for name, tensor, shape in expected:
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                got = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
                raise ValueError(f"FoundationObs schema error on '{name}': expected shape {shape}, got {got}")
        if self.bev_valid is not None and tuple(self.bev_valid.shape) != (B, 24):
            raise ValueError(f"FoundationObs schema error on 'bev_valid': expected {(B, 24)}, got {tuple(self.bev_valid.shape)}")
        if self.foot_valid is not None and tuple(self.foot_valid.shape) != (B,):
            raise ValueError(f"FoundationObs schema error on 'foot_valid': expected {(B,)}, got {tuple(self.foot_valid.shape)}")
        if self.history_token_valid is not None and tuple(self.history_token_valid.shape) != (B, 4):
            raise ValueError(
                f"FoundationObs schema error on 'history_token_valid': expected {(B, 4)}, got {tuple(self.history_token_valid.shape)}"
            )
        return self

    def to(self, device: torch.device | str) -> "FoundationObs":
        dev = torch.device(device)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            kwargs[f.name] = val.to(dev) if isinstance(val, torch.Tensor) else val
        return FoundationObs(**kwargs)


def compute_bev_patch_valid(bev: torch.Tensor) -> torch.Tensor:
    """Pool `query_known` across the exact `3x3, s=2, p=1` x2 BEV receptive field.

    Crucially uses `query_known` (channel 27) rather than `face_valid` (channel 28), so confirmed
    bridge gaps / abysses remain valid informative tokens instead of being masked out!
    """
    # bev: [B, 2, 32, 24, 13]
    q_known = (bev[:, :, BEV_CH_QUERY_KNOWN, :, :] > 0.5).any(dim=1, keepdim=True).float()  # [B, 1, 24, 13]
    p1 = F.max_pool2d(q_known, kernel_size=3, stride=2, padding=1)  # [B, 1, 12, 7]
    p2 = F.max_pool2d(p1, kernel_size=3, stride=2, padding=1)       # [B, 1, 6, 4]
    return p2.flatten(1) > 0.5                                      # [B, 24]


def build_valid_logit_mask_from_foot(foot: torch.Tensor, heads: Sequence[int] = HEADS) -> torch.Tensor:
    """Derive exact `[B, sum(heads)]` physical-key cooldown mask from `foot` channels `0..127`.

    In `dyn[64]`, indices `0..32` correspond to `pro137[0..32]` and `33..52` correspond to `pro137[82..101]`.
    Thus the 7 physical-key cooldown ratios `pro137[89..95]` reside at `dyn[40..46]`, and their known bits
    reside at `foot[64 + 40 : 64 + 47]` = `foot[104:111]`.
    """
    cd_known = foot[..., 104:111] > 0.5
    cd_active = (foot[..., 40:47] > 1e-5) & cd_known
    allow_up = ~cd_active[..., 0]
    allow_down = ~cd_active[..., 1]
    allow_left = ~cd_active[..., 2]
    allow_right = ~cd_active[..., 3]
    allow_drift = ~cd_active[..., 4]
    allow_boost = ~cd_active[..., 5]
    allow_exceed = ~cd_active[..., 6]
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


def bridge_from_pro137(
    raw_obs: torch.Tensor,
    raw_win: torch.Tensor | None = None,
    *,
    veh_phys: torch.Tensor | None = None,
    veh_present: torch.Tensor | None = None,
    history_valid_frame: torch.Tensor | None = None,
    heads: Sequence[int] = HEADS,
) -> FoundationObs:
    """Lossless `pro137_bridge_v1` adapter mapping `[B, 137]` (+ `[B, K, 53|64]` window) into `FoundationObs`."""
    if raw_obs.ndim != 2 or raw_obs.shape[-1] != PRO_OBS_DIM:
        raise ValueError(f"pro137_bridge_v1 expects [B, {PRO_OBS_DIM}] raw_obs, got {tuple(raw_obs.shape)}")
    B = int(raw_obs.shape[0])
    device = raw_obs.device
    obs_f = raw_obs.float()

    # 1. Vehicle physics [B, 84]
    if veh_phys is None:
        v_phys = torch.zeros((B, FOUNDATION_VEH_DIM), dtype=torch.float32, device=device)
        v_pres = torch.zeros((B,), dtype=torch.bool, device=device)
    else:
        v_phys = veh_phys.to(device=device, dtype=torch.float32)
        if v_phys.ndim == 1:
            v_phys = v_phys.unsqueeze(0).expand(B, FOUNDATION_VEH_DIM).contiguous()
        if veh_present is None:
            v_pres = torch.ones((B,), dtype=torch.bool, device=device)
        else:
            v_pres = veh_present.to(device=device, dtype=torch.bool)
            if v_pres.ndim == 0:
                v_pres = v_pres.expand(B).contiguous()

    obs_source = torch.zeros((B,), dtype=torch.long, device=device)  # 0 = pro137_bridge_v1

    # 2. Current dynamics [B, 64] & foot [B, 187]
    dyn53 = torch.cat([obs_f[:, :33], obs_f[:, 82:102]], dim=-1)  # [B, 53]
    dyn_val = torch.zeros((B, FOUNDATION_DYN_DIM), dtype=torch.float32, device=device)
    dyn_val[:, :53] = dyn53
    dyn_known = torch.zeros((B, FOUNDATION_DYN_DIM), dtype=torch.float32, device=device)
    dyn_known[:, :53] = 1.0

    lidar_22 = obs_f[:, 58:80]
    finish_2 = obs_f[:, 80:82]
    wheel_surf_32 = torch.zeros((B, FOUNDATION_BEV_CHANNELS), dtype=torch.float32, device=device)
    fork_ctx_3 = torch.zeros((B, 3), dtype=torch.float32, device=device)  # [dist, saved, known=0]
    foot = torch.cat([dyn_val, dyn_known, lidar_22, finish_2, wheel_surf_32, fork_ctx_3], dim=-1)

    # 3. Main route [B, 16, 12]: 5 near gates (100/100/30 m) + 7 far gates (250/250/50 m -> rescaled to 100/100/30 m)
    near5 = obs_f[:, 33:58].reshape(B, 5, 5)
    far7 = obs_f[:, 102:137].reshape(B, 7, 5)
    far_gain = torch.tensor([2.5, 2.5, 50.0 / 30.0, 1.0, 1.0], dtype=torch.float32, device=device)

    main_route_val = torch.zeros((B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_VAL_DIM), dtype=torch.float32, device=device)
    main_route_val[:, 0:5, 0:5] = near5
    main_route_val[:, 5:12, 0:5] = far7 * far_gain

    main_route_known = torch.zeros((B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_VAL_DIM), dtype=torch.bool, device=device)
    main_route_known[:, 0:12, 0:5] = True
    main_route_flags = torch.zeros((B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_FLAG_DIM), dtype=torch.float32, device=device)
    main_route_flags_known = torch.zeros((B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_FLAG_DIM), dtype=torch.bool, device=device)
    main_route_valid = torch.zeros((B, FOUNDATION_MAIN_GATES), dtype=torch.bool, device=device)
    main_route_valid[:, 0:12] = True

    # 4. Unobserved modalities in Pro137 (BEV, alt_route, obstacles) cleanly marked invalid (never fabricated!)
    bev = torch.zeros(
        (B, FOUNDATION_BEV_LAYERS, FOUNDATION_BEV_CHANNELS, FOUNDATION_BEV_H, FOUNDATION_BEV_W),
        dtype=torch.float32,
        device=device,
    )
    bev_valid = torch.zeros((B, 24), dtype=torch.bool, device=device)

    alt_route_val = torch.zeros((B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_VAL_DIM), dtype=torch.float32, device=device)
    alt_route_known = torch.zeros((B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_VAL_DIM), dtype=torch.bool, device=device)
    alt_route_flags = torch.zeros((B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_FLAG_DIM), dtype=torch.float32, device=device)
    alt_route_flags_known = torch.zeros((B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_FLAG_DIM), dtype=torch.bool, device=device)
    alt_route_valid = torch.zeros((B, FOUNDATION_ALT_GATES), dtype=torch.bool, device=device)

    obstacles_val = torch.zeros((B, FOUNDATION_OBSTACLES, FOUNDATION_OBSTACLE_VAL_DIM), dtype=torch.float32, device=device)
    obstacles_known = torch.zeros((B, FOUNDATION_OBSTACLES, FOUNDATION_OBSTACLE_VAL_DIM), dtype=torch.bool, device=device)
    obstacles_valid = torch.zeros((B, FOUNDATION_OBSTACLES), dtype=torch.bool, device=device)

    # 5. History [B, 32, 64] right-aligned with left first-frame padding + explicit `history_valid_frame`
    hist_val = torch.zeros((B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM), dtype=torch.float32, device=device)
    hist_known = torch.zeros((B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM), dtype=torch.bool, device=device)
    hist_valid = torch.zeros((B, FOUNDATION_WINDOW), dtype=torch.bool, device=device)

    if raw_win is None:
        # Single current frame at index 31; left 31 frames repeat current frame with valid_frame=False
        hist_val[:, :, :53] = dyn53.unsqueeze(1).expand(B, FOUNDATION_WINDOW, 53)
        hist_known[:, :, :53] = True
        hist_valid[:, -1] = True
    else:
        win_f = raw_win.to(device=device, dtype=torch.float32)
        if win_f.ndim != 3 or win_f.shape[0] != B or win_f.shape[2] not in (53, FOUNDATION_DYN_DIM):
            raise ValueError(f"Expected raw_win [B={B}, K, 53|64], got {tuple(win_f.shape)}")
        K = int(win_f.shape[1])
        C = int(win_f.shape[2])
        if K >= FOUNDATION_WINDOW:
            tail = win_f[:, -FOUNDATION_WINDOW:, :]
            hist_val[:, :, :C] = tail
            hist_valid[:, :] = True
        else:
            pad_len = FOUNDATION_WINDOW - K
            first_frame = win_f[:, 0:1, :].expand(B, pad_len, C)
            hist_val[:, :pad_len, :C] = first_frame
            hist_val[:, pad_len:, :C] = win_f
            hist_valid[:, pad_len:] = True
        hist_known[:, :, :53] = True
        if C == FOUNDATION_DYN_DIM:
            # Only mark 53..63 known if native 64-dim history was explicitly supplied via history_valid_frame
            pass

    if history_valid_frame is not None:
        hv = history_valid_frame.to(device=device, dtype=torch.bool)
        if hv.shape == (B, FOUNDATION_WINDOW):
            hist_valid = hist_valid & hv
        elif raw_win is not None and hv.shape == (B, raw_win.shape[1]) and raw_win.shape[1] < FOUNDATION_WINDOW:
            pad_len = FOUNDATION_WINDOW - int(raw_win.shape[1])
            padded_hv = torch.zeros((B, FOUNDATION_WINDOW), dtype=torch.bool, device=device)
            padded_hv[:, pad_len:] = hv
            hist_valid = hist_valid & padded_hv
        else:
            raise ValueError(f"Unexpected history_valid_frame shape {tuple(hv.shape)} for B={B}")

    logit_mask = build_valid_logit_mask(obs_f, heads=heads)

    return FoundationObs(
        veh_phys=v_phys,
        veh_present=v_pres,
        obs_source=obs_source,
        bev=bev,
        bev_valid=bev_valid,
        foot=foot,
        main_route_val=main_route_val,
        main_route_known=main_route_known,
        main_route_flags=main_route_flags,
        main_route_flags_known=main_route_flags_known,
        main_route_valid=main_route_valid,
        alt_route_val=alt_route_val,
        alt_route_known=alt_route_known,
        alt_route_flags=alt_route_flags,
        alt_route_flags_known=alt_route_flags_known,
        alt_route_valid=alt_route_valid,
        obstacles_val=obstacles_val,
        obstacles_known=obstacles_known,
        obstacles_valid=obstacles_valid,
        history_val=hist_val,
        history_known=hist_known,
        history_valid_frame=hist_valid,
        valid_logit_mask=logit_mask,
    )


def reconstruct_pro137_from_bridge(fobs: FoundationObs) -> torch.Tensor:
    """Invert `bridge_from_pro137` back into `[B, 137]` wire units to verify lossless round-trip."""
    fobs.validate_schema()
    device = fobs.device
    far_gain = torch.tensor([2.5, 2.5, 50.0 / 30.0, 1.0, 1.0], dtype=torch.float32, device=device)
    dyn53 = fobs.foot[:, :53]
    near25 = fobs.main_route_val[:, 0:5, 0:5].reshape(-1, 25)
    lidar22 = fobs.foot[:, 128:150]
    finish2 = fobs.foot[:, 150:152]
    far35 = (fobs.main_route_val[:, 5:12, 0:5] / far_gain).reshape(-1, 35)
    return torch.cat([dyn53[:, :33], near25, lidar22, finish2, dyn53[:, 33:53], far35], dim=-1)


def unpack_native_foundation_obs(
    raw_native: torch.Tensor,
    raw_win: torch.Tensor | None = None,
    *,
    veh_phys: torch.Tensor | None = None,
    veh_present: torch.Tensor | None = None,
    history_valid_frame: torch.Tensor | None = None,
    heads: Sequence[int] = HEADS,
) -> FoundationObs:
    """Unpack `[B, 9464]` native `foundation_obs_v1` wire tensor into structured `FoundationObs` (`obs_source = 1`)."""
    if raw_native.ndim != 2 or raw_native.shape[-1] != FOUNDATION_NATIVE_OBS_DIM:
        raise ValueError(
            f"foundation_obs_v1 expects [B, {FOUNDATION_NATIVE_OBS_DIM}] raw_native, got {tuple(raw_native.shape)}"
        )
    B = int(raw_native.shape[0])
    device = raw_native.device
    obs_f = raw_native.float()

    # 1. Vehicle physics [B, 84] (embedded natively at 123..208; optional caller override where present)
    emb_phys = obs_f[:, NATIVE_OFF_VEH_PHYS : NATIVE_OFF_VEH_PRESENT]
    emb_pres = obs_f[:, NATIVE_OFF_VEH_PRESENT] > 0.5
    if veh_phys is not None:
        ext_phys = veh_phys.to(device=device, dtype=torch.float32)
        if ext_phys.ndim == 1:
            ext_phys = ext_phys.unsqueeze(0).expand(B, FOUNDATION_VEH_DIM).contiguous()
        if veh_present is None:
            ext_pres = torch.ones((B,), dtype=torch.bool, device=device)
        else:
            ext_pres = veh_present.to(device=device, dtype=torch.bool)
            if ext_pres.ndim == 0:
                ext_pres = ext_pres.expand(B).contiguous()
        v_phys = torch.where(ext_pres.unsqueeze(-1), ext_phys, emb_phys)
        v_pres = emb_pres | ext_pres
    else:
        v_phys = emb_phys
        v_pres = emb_pres

    obs_source = torch.ones((B,), dtype=torch.long, device=device)  # 1 = foundation_obs_v1

    # 2. Native 64-dim dynamics & 187-dim foot
    dyn_val = obs_f[:, NATIVE_OFF_DYN : NATIVE_OFF_LIDAR]  # [B, 64]
    dyn_known = torch.ones((B, FOUNDATION_DYN_DIM), dtype=torch.float32, device=device)
    foot_tail = obs_f[:, NATIVE_OFF_LIDAR : NATIVE_OFF_VEH_PHYS]  # [B, 59]: lidar(22)+finish(2)+wheel_surf(32)+fork(3)
    foot = torch.cat([dyn_val, dyn_known, foot_tail], dim=-1)     # [B, 187]

    # 3. Main route [B, 16, 16] -> val[12], flags[3], valid[1]
    mr_raw = obs_f[:, NATIVE_OFF_MAIN_ROUTE : NATIVE_OFF_ALT_ROUTE].reshape(B, FOUNDATION_MAIN_GATES, 16)
    main_route_val = mr_raw[:, :, 0:12]
    main_route_flags = mr_raw[:, :, 12:15]
    main_route_valid = mr_raw[:, :, 15] > 0.5
    main_route_known = main_route_valid.unsqueeze(-1).expand(B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_VAL_DIM).contiguous()
    main_route_flags_known = main_route_valid.unsqueeze(-1).expand(B, FOUNDATION_MAIN_GATES, FOUNDATION_GATE_FLAG_DIM).contiguous()

    # 4. Alt route [B, 12, 16] -> val[12], flags[3], valid[1]
    ar_raw = obs_f[:, NATIVE_OFF_ALT_ROUTE : NATIVE_OFF_OBSTACLES].reshape(B, FOUNDATION_ALT_GATES, 16)
    alt_route_val = ar_raw[:, :, 0:12]
    alt_route_flags = ar_raw[:, :, 12:15]
    alt_route_valid = ar_raw[:, :, 15] > 0.5
    alt_route_known = alt_route_valid.unsqueeze(-1).expand(B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_VAL_DIM).contiguous()
    alt_route_flags_known = alt_route_valid.unsqueeze(-1).expand(B, FOUNDATION_ALT_GATES, FOUNDATION_GATE_FLAG_DIM).contiguous()

    # 5. Dynamic obstacles [B, 6, 12] -> val[10], vel_known[1], slot_valid[1]
    ob_raw = obs_f[:, NATIVE_OFF_OBSTACLES : NATIVE_OFF_BEV].reshape(B, FOUNDATION_OBSTACLES, 12)
    obstacles_val = ob_raw[:, :, 0:10]
    ob_vel_known = ob_raw[:, :, 10] > 0.5
    obstacles_valid = ob_raw[:, :, 11] > 0.5
    obstacles_known = torch.zeros((B, FOUNDATION_OBSTACLES, FOUNDATION_OBSTACLE_VAL_DIM), dtype=torch.bool, device=device)
    obstacles_known[:, :, 0:3] = obstacles_valid.unsqueeze(-1)
    obstacles_known[:, :, 3:6] = (obstacles_valid & ob_vel_known).unsqueeze(-1)
    obstacles_known[:, :, 6:10] = obstacles_valid.unsqueeze(-1)

    # 6. Dual-layer BEV [B, 2, 24, 13, 14] -> [B, 2, 32, 24, 13]
    bev_raw = obs_f[:, NATIVE_OFF_BEV : FOUNDATION_NATIVE_OBS_DIM].reshape(
        B, FOUNDATION_BEV_LAYERS, FOUNDATION_BEV_H, FOUNDATION_BEV_W, BEV_CELL_PACKED_DIM
    )
    cont12 = bev_raw[..., 0:12]
    reach_score = bev_raw[..., 12:13]
    code = torch.round(bev_raw[..., 13]).to(torch.long).clamp(min=0)
    surf_idx = (code & 7).clamp(0, 7)
    cmd_idx = ((code >> 3) & 7).clamp(0, 5)
    status = code >> 6

    rail_present = ((status & 1) != 0).float().unsqueeze(-1)
    query_known = ((status & 2) != 0).float().unsqueeze(-1)
    face_valid_ch = ((status & 4) != 0).float().unsqueeze(-1)
    clearance_blocked = ((status & 8) != 0).float().unsqueeze(-1)
    reach_known = ((status & 16) != 0).float().unsqueeze(-1)

    # Mask surface & command one-hots by face_valid so confirmed abysses have zero material/command channels
    surf_1h = F.one_hot(surf_idx, num_classes=8).float() * face_valid_ch
    cmd_1h = F.one_hot(cmd_idx, num_classes=6).float() * face_valid_ch

    bev_hwc = torch.cat(
        [cont12, surf_1h, cmd_1h, rail_present, query_known, face_valid_ch, clearance_blocked, reach_known, reach_score],
        dim=-1,
    )  # [B, 2, 24, 13, 32]
    bev = bev_hwc.permute(0, 1, 4, 2, 3).contiguous()  # [B, 2, 32, 24, 13]
    bev_valid = compute_bev_patch_valid(bev)

    # 7. Native 32-frame 64-dim history
    hist_val = torch.zeros((B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM), dtype=torch.float32, device=device)
    hist_known = torch.ones((B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM), dtype=torch.bool, device=device)
    hist_valid = torch.zeros((B, FOUNDATION_WINDOW), dtype=torch.bool, device=device)

    if raw_win is None:
        hist_val.copy_(dyn_val.unsqueeze(1).expand(B, FOUNDATION_WINDOW, FOUNDATION_DYN_DIM))
        hist_valid[:, -1] = True
    else:
        win_f = raw_win.to(device=device, dtype=torch.float32)
        if win_f.ndim != 3 or win_f.shape[0] != B or win_f.shape[2] not in (53, FOUNDATION_DYN_DIM):
            raise ValueError(f"Expected raw_win [B={B}, K, 53|64], got {tuple(win_f.shape)}")
        K = int(win_f.shape[1])
        C = int(win_f.shape[2])
        if C < FOUNDATION_DYN_DIM:
            hist_known[:, :, C:] = False
        if K >= FOUNDATION_WINDOW:
            hist_val[:, :, :C] = win_f[:, -FOUNDATION_WINDOW:, :]
            hist_valid[:, :] = True
        else:
            pad_len = FOUNDATION_WINDOW - K
            hist_val[:, :pad_len, :C] = win_f[:, 0:1, :].expand(B, pad_len, C)
            hist_val[:, pad_len:, :C] = win_f
            hist_valid[:, pad_len:] = True

    if history_valid_frame is not None:
        hv = history_valid_frame.to(device=device, dtype=torch.bool)
        if hv.shape == (B, FOUNDATION_WINDOW):
            hist_valid = hist_valid & hv
        elif raw_win is not None and hv.shape == (B, raw_win.shape[1]) and raw_win.shape[1] < FOUNDATION_WINDOW:
            pad_len = FOUNDATION_WINDOW - int(raw_win.shape[1])
            padded_hv = torch.zeros((B, FOUNDATION_WINDOW), dtype=torch.bool, device=device)
            padded_hv[:, pad_len:] = hv
            hist_valid = hist_valid & padded_hv
        else:
            raise ValueError(f"Unexpected history_valid_frame shape {tuple(hv.shape)} for B={B}")

    logit_mask = build_valid_logit_mask_from_foot(foot, heads=heads)

    return FoundationObs(
        veh_phys=v_phys,
        veh_present=v_pres,
        obs_source=obs_source,
        bev=bev,
        bev_valid=bev_valid,
        foot=foot,
        main_route_val=main_route_val,
        main_route_known=main_route_known,
        main_route_flags=main_route_flags,
        main_route_flags_known=main_route_flags_known,
        main_route_valid=main_route_valid,
        alt_route_val=alt_route_val,
        alt_route_known=alt_route_known,
        alt_route_flags=alt_route_flags,
        alt_route_flags_known=alt_route_flags_known,
        alt_route_valid=alt_route_valid,
        obstacles_val=obstacles_val,
        obstacles_known=obstacles_known,
        obstacles_valid=obstacles_valid,
        history_val=hist_val,
        history_known=hist_known,
        history_valid_frame=hist_valid,
        valid_logit_mask=logit_mask,
    )


def pack_native_foundation_obs(fobs: FoundationObs) -> torch.Tensor:
    """Pack a structured `FoundationObs` into the `[B, 9464]` native `foundation_obs_v1` wire tensor."""
    fobs.validate_schema()
    B = fobs.batch_size
    device = fobs.device
    out = torch.zeros((B, FOUNDATION_NATIVE_OBS_DIM), dtype=torch.float32, device=device)

    out[:, NATIVE_OFF_DYN : NATIVE_OFF_LIDAR] = fobs.foot[:, 0:64]
    out[:, NATIVE_OFF_LIDAR : NATIVE_OFF_VEH_PHYS] = fobs.foot[:, 128:187]
    out[:, NATIVE_OFF_VEH_PHYS : NATIVE_OFF_VEH_PRESENT] = fobs.veh_phys.float()
    out[:, NATIVE_OFF_VEH_PRESENT] = fobs.veh_present.float()

    mr = torch.cat(
        [fobs.main_route_val.float(), fobs.main_route_flags.float(), fobs.main_route_valid.float().unsqueeze(-1)],
        dim=-1,
    )
    out[:, NATIVE_OFF_MAIN_ROUTE : NATIVE_OFF_ALT_ROUTE] = mr.reshape(B, -1)

    ar = torch.cat(
        [fobs.alt_route_val.float(), fobs.alt_route_flags.float(), fobs.alt_route_valid.float().unsqueeze(-1)],
        dim=-1,
    )
    out[:, NATIVE_OFF_ALT_ROUTE : NATIVE_OFF_OBSTACLES] = ar.reshape(B, -1)

    ob_vel_known = fobs.obstacles_known[:, :, 3:6].all(dim=-1, keepdim=True).float()
    ob = torch.cat(
        [fobs.obstacles_val.float(), ob_vel_known, fobs.obstacles_valid.float().unsqueeze(-1)],
        dim=-1,
    )
    out[:, NATIVE_OFF_OBSTACLES : NATIVE_OFF_BEV] = ob.reshape(B, -1)

    # Pack [B, 2, 32, 24, 13] -> [B, 2, 24, 13, 14]
    bev_hwc = fobs.bev.float().permute(0, 1, 3, 4, 2)  # [B, 2, 24, 13, 32]
    cont12 = bev_hwc[..., 0:12]
    surf_1h = bev_hwc[..., 12:20]
    cmd_1h = bev_hwc[..., 20:26]
    rail_b = (bev_hwc[..., 26] > 0.5).long()
    qknown_b = (bev_hwc[..., 27] > 0.5).long()
    fvalid_b = (bev_hwc[..., 28] > 0.5).long()
    cblock_b = (bev_hwc[..., 29] > 0.5).long()
    rknown_b = (bev_hwc[..., 30] > 0.5).long()
    rscore = bev_hwc[..., 31:32]

    surf_code = torch.where(fvalid_b != 0, surf_1h.argmax(dim=-1), torch.zeros_like(fvalid_b))
    cmd_kind = torch.where(fvalid_b != 0, cmd_1h.argmax(dim=-1), torch.zeros_like(fvalid_b))
    status = rail_b | (qknown_b << 1) | (fvalid_b << 2) | (cblock_b << 3) | (rknown_b << 4)
    packed_code = (surf_code + 8 * cmd_kind + 64 * status).float().unsqueeze(-1)

    bev_packed = torch.cat([cont12, rscore, packed_code], dim=-1)
    out[:, NATIVE_OFF_BEV : FOUNDATION_NATIVE_OBS_DIM] = bev_packed.reshape(B, -1)
    return out


class SingleFrameHistoryBuffer:
    """VRAM-efficient `[T + W - 1, B, 64]` single-frame history tape with exact episode-boundary windowing.

    Replaces `[T, B, 32, 64]` materialized window buffers (`25.8x` smaller footprint), preserves history
    across rollout boundaries, guarantees zero cross-episode leakage after reset, and constructs transient
    `done == 2` truncation windows whose final frame equals `final_obs`.
    """

    def __init__(
        self,
        num_envs: int,
        window: int = FOUNDATION_WINDOW,
        dyn_dim: int = FOUNDATION_DYN_DIM,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.window = int(window)
        self.dyn_dim = int(dyn_dim)
        self.device = torch.device(device)
        self.dyn_idx = torch.tensor(DYN_INDICES, dtype=torch.long, device=self.device)

        # Live rolling state for step-by-step acting (`[B, W, C]` + `[B]` episode age)
        self.live_val = torch.zeros((self.num_envs, self.window, self.dyn_dim), dtype=torch.float32, device=self.device)
        self.live_age = torch.ones((self.num_envs,), dtype=torch.long, device=self.device)
        self.known_channels = 53

        # Compact single-frame rollout tape `[T + W - 1, B, C]` + `[T + W - 1, B]` ages
        self.tape_val: torch.Tensor | None = None
        self.tape_age: torch.Tensor | None = None
        self.rollout_len: int = 0

    def to(self, device: torch.device | str) -> "SingleFrameHistoryBuffer":
        self.device = torch.device(device)
        self.dyn_idx = self.dyn_idx.to(self.device)
        self.live_val = self.live_val.to(self.device)
        self.live_age = self.live_age.to(self.device)
        if self.tape_val is not None:
            self.tape_val = self.tape_val.to(self.device)
        if self.tape_age is not None:
            self.tape_age = self.tape_age.to(self.device)
        return self

    def extract_dyn(self, raw_obs_or_dyn: torch.Tensor) -> torch.Tensor:
        x = raw_obs_or_dyn.to(device=self.device, dtype=torch.float32)
        if x.shape[-1] == FOUNDATION_NATIVE_OBS_DIM:
            self.known_channels = self.dyn_dim
            return x[..., : self.dyn_dim]
        if x.shape[-1] == self.dyn_dim:
            self.known_channels = self.dyn_dim
            return x
        if x.shape[-1] >= 102:
            self.known_channels = 53
            out = torch.zeros((*x.shape[:-1], self.dyn_dim), dtype=torch.float32, device=self.device)
            out[..., :53] = x.index_select(-1, self.dyn_idx)
            return out
        if x.shape[-1] == 53:
            self.known_channels = 53
            out = torch.zeros((*x.shape[:-1], self.dyn_dim), dtype=torch.float32, device=self.device)
            out[..., :53] = x
            return out
        raise ValueError(f"Cannot extract dynamic history from shape {tuple(x.shape)}")

    def current_valid_mask(self, ages: torch.Tensor | None = None) -> torch.Tensor:
        """Return `[N, W]` boolean mask where `True` indicates real in-episode history frames."""
        a = self.live_age if ages is None else ages
        offsets = torch.arange(self.window - 1, -1, -1, device=a.device).unsqueeze(0)  # [1, W]: W-1 .. 0
        return offsets < a.unsqueeze(1)

    def reset_all(self, raw_obs_or_dyn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dyn = self.extract_dyn(raw_obs_or_dyn)
        self.live_val.copy_(dyn.unsqueeze(1).expand(self.num_envs, self.window, self.dyn_dim))
        self.live_age.fill_(1)
        return self.live_val, self.current_valid_mask()

    def begin_rollout(self, rollout_steps: int) -> None:
        """Allocate `[T + W - 1, B, C]` single-frame tape seeded with the 31-frame prefix before `t=0`."""
        T = int(rollout_steps)
        W = self.window
        self.rollout_len = T
        self.tape_val = torch.zeros((T + W - 1, self.num_envs, self.dyn_dim), dtype=torch.float32, device=self.device)
        self.tape_age = torch.ones((T + W - 1, self.num_envs), dtype=torch.long, device=self.device)
        if W > 1:
            # live_val currently holds frames for `t=0` (with current `t=0` at live_val[:, -1]);
            # its first `W - 1` frames `live_val[:, :-1]` are the exact `(W - 1)` prefix before `t=0`!
            self.tape_val[: W - 1].copy_(self.live_val[:, :-1].transpose(0, 1))
            # Prefix ages: at `t=0` age is `live_age`; `k` steps earlier inside the same episode age was `max(1, live_age - k)`.
            for k in range(1, W):
                tape_pos = (W - 1) - k
                self.tape_age[tape_pos] = torch.clamp(self.live_age - k, min=1)

    def record_step(self, t: int, obs_t: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Write current live frame at rollout step `t` into the compact single-frame tape."""
        if obs_t is not None:
            # Optional sanity sync if caller supplies obs_t directly at t=0
            pass
        if self.tape_val is not None and self.tape_age is not None:
            idx = (self.window - 1) + int(t)
            self.tape_val[idx].copy_(self.live_val[:, -1])
            self.tape_age[idx].copy_(self.live_age)
        return self.live_val, self.current_valid_mask()

    def build_final_window(
        self,
        final_obs: torch.Tensor,
        env_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct transient pre-reset window for `done == 2` truncated envs without mutating live state."""
        if env_mask is None:
            cur_win = self.live_val
            cur_age = self.live_age
            f_dyn = self.extract_dyn(final_obs)
        else:
            cur_win = self.live_val[env_mask]
            cur_age = self.live_age[env_mask]
            f_dyn = self.extract_dyn(final_obs)
        f_win = torch.cat([cur_win[:, 1:, :], f_dyn.unsqueeze(1)], dim=1)
        f_age = torch.clamp(cur_age + 1, max=self.window)
        return f_win, self.current_valid_mask(f_age)

    def step(
        self,
        next_obs_or_dyn: torch.Tensor,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance live rolling window to `t + 1`, cleanly resetting age & left-padding where `done_mask != 0`."""
        dyn = self.extract_dyn(next_obs_or_dyn)
        rolled = torch.cat([self.live_val[:, 1:, :], dyn.unsqueeze(1)], dim=1)
        next_age = torch.clamp(self.live_age + 1, max=self.window)
        if done_mask is not None:
            rst = (done_mask.to(self.device) != 0)
            fresh = dyn.unsqueeze(1).expand_as(rolled)
            rolled = torch.where(rst.view(-1, 1, 1), fresh, rolled)
            next_age = torch.where(rst, torch.ones_like(next_age), next_age)
        self.live_val.copy_(rolled)
        self.live_age.copy_(next_age)
        return self.live_val, self.current_valid_mask()

    def gather_windows(self, flat_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct `[N, W, C]` windows and `[N, W]` `history_valid_frame` from the `[T + W - 1, B, C]` tape."""
        if self.tape_val is None or self.tape_age is None:
            raise RuntimeError("SingleFrameHistoryBuffer.begin_rollout(T) was not called before gather_windows()")
        B = self.num_envs
        W = self.window
        idx_long = flat_indices.to(device=self.device, dtype=torch.long)
        t_idx = torch.div(idx_long, B, rounding_mode="floor")  # [N]
        e_idx = idx_long % B                                    # [N]

        cur_tape_idx = (W - 1) + t_idx                          # [N]
        age = self.tape_age[cur_tape_idx, e_idx]                # [N], in 1..W
        first_ep_idx = cur_tape_idx - (age - 1)                 # [N]

        # Offsets W-1 .. 0 into the past -> frame 0 is oldest, frame W-1 is `cur_tape_idx`
        past_offsets = torch.arange(W - 1, -1, -1, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, W]
        raw_tape_idx = cur_tape_idx.unsqueeze(1) - past_offsets                                        # [N, W]
        clamped_idx = torch.maximum(raw_tape_idx, first_ep_idx.unsqueeze(1))                           # [N, W]

        win_val = self.tape_val[clamped_idx, e_idx.unsqueeze(1)]                                       # [N, W, C]
        valid_frame = past_offsets < age.unsqueeze(1)                                                  # [N, W]
        return win_val, valid_frame


class PhysicsEncoder(nn.Module):
    """`84 -> z -> z` SiLU MLP with named `.last` projection for `foundation_full_adapt` LoRA targeting."""

    def __init__(self, z_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(FOUNDATION_VEH_DIM, z_dim, bias=False)
        self.act = nn.SiLU()
        self.last = nn.Linear(z_dim, z_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(self.act(self.fc1(x)))


class TwoLayerMLP(nn.Module):
    """Bias-free `in_dim -> hidden_dim -> out_dim` SiLU tokenizer MLP."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CausalHistoryTokenizer(nn.Module):
    """Causal `Conv1d(129, 128, k=2)` + 4 dilated `Conv1d(128, 128, k=3, d=1,2,4,8)` residual blocks (exact RF = 32)."""

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(FOUNDATION_DYN_DIM * 2 + 1, 128, kernel_size=2, bias=False)
        self.dilations = (1, 2, 4, 8)
        self.blocks = nn.ModuleList([
            nn.Conv1d(128, 128, kernel_size=3, dilation=d, bias=False)
            for d in self.dilations
        ])
        self.out_proj = nn.Linear(128, out_dim, bias=False)

    def forward(self, x_129: torch.Tensor) -> torch.Tensor:
        # x_129: [B, 32, 129] -> [B, 129, 32]
        h = x_129.transpose(1, 2)
        h = F.silu(self.in_conv(F.pad(h, (1, 0))))
        for conv, dil in zip(self.blocks, self.dilations):
            h = h + F.silu(conv(F.pad(h, (2 * dil, 0))))
        # Select causal multi-scale summary steps [7, 15, 23, 31] -> [B, 4, 128]
        picked = h[:, :, list(FOUNDATION_HIST_INDICES)].transpose(1, 2)
        return self.out_proj(picked)


class MultiHeadSelfAttention(nn.Module):
    """Bias-free Multi-Head Self-Attention using global key-mask SDPA (`dropout=0`)."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # Global key mask `[B, 1, 1, 64]`: CLS (slot 0) is always True, so every query row has >= 1 True key!
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=key_valid[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, S, D))


class SwiGLUFFN(nn.Module):
    """Three-matrix bias-free SwiGLU FFN: `w_down(SiLU(w_gate(x)) * w_up(x))`."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FoundationActorBlock(nn.Module):
    """Pre-LN (affine=False) + Zero-Centered FiLM + LayerScale(0.1) Transformer block."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, z_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5, elementwise_affine=False)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5, elementwise_affine=False)
        self.ffn = SwiGLUFFN(d_model, ffn_dim)
        self.film = nn.Linear(z_dim, 4 * d_model, bias=True)
        self.ls_attn = nn.Parameter(torch.full((d_model,), 0.1))
        self.ls_ffn = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, x: torch.Tensor, z: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
        xdt = x.dtype
        g1, b1, g2, b2 = self.film(z).to(xdt).unsqueeze(1).chunk(4, dim=-1)
        valid_3d = token_valid.unsqueeze(-1)
        ls_a = self.ls_attn.to(xdt)
        ls_f = self.ls_ffn.to(xdt)

        h1 = ((1.0 + g1) * self.norm1(x) + b1).to(xdt)
        x = x + ls_a * self.attn(h1, token_valid).to(xdt)
        x = torch.where(valid_3d, x, torch.zeros_like(x))

        h2 = ((1.0 + g2) * self.norm2(x) + b2).to(xdt)
        x = x + ls_f * self.ffn(h2).to(xdt)
        x = torch.where(valid_3d, x, torch.zeros_like(x))
        return x


class FoundationActor(nn.Module):
    """Multimodal 64-token Actor + Stems (`12,532,109` params Base / `25,038,285` params XL)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        z_dim: int,
        num_layers: int,
        heads: Sequence[int] = HEADS,
        reverse_start: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)
        self.z_dim = int(z_dim)
        self.num_layers = int(num_layers)
        self.heads = list(heads)

        # Shared Multimodal Stems (reside on Actor so standalone Actor inference carries zero Critic overhead)
        self.physics_encoder = PhysicsEncoder(self.z_dim)
        self.unknown_z = nn.Parameter(torch.zeros(self.z_dim))
        self.bev = nn.Sequential(
            nn.Conv2d(FOUNDATION_BEV_LAYERS * FOUNDATION_BEV_CHANNELS, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(128, self.d_model, kernel_size=1, bias=False),
        )
        self.foot = nn.Linear(FOUNDATION_FOOT_DIM, self.d_model, bias=False)
        self.route = TwoLayerMLP(30, 128, self.d_model)
        self.obstacle = TwoLayerMLP(20, 128, self.d_model)
        self.hist = CausalHistoryTokenizer(self.d_model)

        self.slots = nn.Parameter(torch.empty(FOUNDATION_TOKENS, self.d_model))
        self.source = nn.Parameter(torch.empty(2, self.d_model))
        self.cls_vehicle = nn.Linear(self.z_dim, self.d_model, bias=False)

        self.blocks = nn.ModuleList([
            FoundationActorBlock(self.d_model, self.num_heads, self.ffn_dim, self.z_dim)
            for _ in range(self.num_layers)
        ])
        self.out_norm = nn.LayerNorm(self.d_model, eps=1e-5, elementwise_affine=False)
        self.action_head = nn.Linear(self.d_model, sum(self.heads), bias=True)

        self._init_weights(reverse_start=reverse_start)

    def _init_weights(self, reverse_start: bool = False) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.normal_(self.slots, mean=0.0, std=0.02)
        nn.init.normal_(self.source, mean=0.0, std=0.02)
        nn.init.zeros_(self.unknown_z)

        film_std = 1e-3 / math.sqrt(float(self.z_dim))
        for blk in self.blocks:
            nn.init.normal_(blk.film.weight, mean=0.0, std=film_std)
            nn.init.zeros_(blk.film.bias)
            nn.init.constant_(blk.ls_attn, 0.1)
            nn.init.constant_(blk.ls_ffn, 0.1)

        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.action_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [0.75, -0.75, 0.5, -0.5, 0.75, -0.75], dtype=torch.float32)
            )

    def encode_tokens(
        self,
        fobs: FoundationObs,
        veh_normalizer: VehPhysNormalizer,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize `FoundationObs` into `(tokens_pre_fusion [B,64,d], token_valid [B,64], z_vehicle [B,z], foot_raw [B,d])`."""
        B = fobs.batch_size
        device = fobs.device

        # 0. Vehicle conditioning `z` & Slot 0 (`CLS`)
        veh_pres = fobs.veh_present.bool()
        veh_clean = torch.where(veh_pres.unsqueeze(-1), fobs.veh_phys.float(), torch.zeros_like(fobs.veh_phys, dtype=torch.float32))
        veh_normed = veh_normalizer(veh_clean)
        z_enc = self.physics_encoder(veh_normed)
        tdtype = z_enc.dtype
        slots = self.slots.to(tdtype)
        source = self.source.to(tdtype)
        z_missing = self.unknown_z.to(tdtype).unsqueeze(0).expand(B, self.z_dim)
        z_vehicle = torch.where(veh_pres.unsqueeze(-1), z_enc, z_missing)

        src_idx = fobs.obs_source.clamp(0, 1).long()
        cls_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
        cls_tok = (slots[0].unsqueeze(0) + source[src_idx] + self.cls_vehicle(z_vehicle).to(tdtype)).unsqueeze(1)  # [B, 1, d]

        # 1..24. Dual-Layer BEV `[B, 2, 32, 24, 13]` -> `[B, 24, d]`
        bev_valid = compute_bev_patch_valid(fobs.bev) if fobs.bev_valid is None else fobs.bev_valid.bool()
        bev_any_valid = bev_valid.any(dim=-1)  # [B]
        # Clean unknown BEV cells using `query_known` (channel 27) AND zero whole sample if all 24 patches are disabled
        q_known_cell = (fobs.bev[:, :, BEV_CH_QUERY_KNOWN : BEV_CH_QUERY_KNOWN + 1, :, :] > 0.5) & bev_any_valid[:, None, None, None, None]
        bev_in = fobs.bev.to(tdtype)
        bev_clean = torch.where(q_known_cell, bev_in, torch.zeros_like(bev_in))
        bev_merged = bev_clean.reshape(B, FOUNDATION_BEV_LAYERS * FOUNDATION_BEV_CHANNELS, FOUNDATION_BEV_H, FOUNDATION_BEV_W)
        bev_feat = self.bev(bev_merged).flatten(2).transpose(1, 2).to(tdtype)  # [B, 24, d] (6 longitudinal x 4 lateral)
        bev_tok = torch.where(bev_valid.unsqueeze(-1), bev_feat + slots[1:25].unsqueeze(0), torch.zeros_like(bev_feat))

        # 25. Instantaneous `foot` `[B, 187]` -> `[B, 1, d]` + pre-slot skip connection `foot_raw [B, d]`
        foot_valid = torch.ones((B,), dtype=torch.bool, device=device) if fobs.foot_valid is None else fobs.foot_valid.bool()
        foot_in = fobs.foot.float()
        dyn_k = foot_in[:, 64:128] > 0.5
        fork_k = foot_in[:, 186:187] > 0.5
        surf_k = foot_in[:, 152 + BEV_CH_QUERY_KNOWN : 152 + BEV_CH_QUERY_KNOWN + 1] > 0.5
        foot_parts = torch.cat([
            torch.where(dyn_k, foot_in[:, 0:64], torch.zeros_like(foot_in[:, 0:64])),
            dyn_k.float(),
            foot_in[:, 128:152],
            torch.where(surf_k, foot_in[:, 152:184], torch.zeros_like(foot_in[:, 152:184])),
            torch.where(fork_k, foot_in[:, 184:186], torch.zeros_like(foot_in[:, 184:186])),
            fork_k.float(),
        ], dim=-1)
        foot_clean = torch.where(foot_valid.unsqueeze(-1), foot_parts, torch.zeros_like(foot_parts))
        foot_proj = self.foot(foot_clean).to(tdtype)
        foot_raw = torch.where(foot_valid.unsqueeze(-1), foot_proj, torch.zeros_like(foot_proj))
        foot_tok = torch.where(foot_valid[:, None, None], (foot_raw + slots[25].unsqueeze(0)).unsqueeze(1), torch.zeros((B, 1, self.d_model), dtype=tdtype, device=device))

        # 26..41. Main route `[B, 16, 30]`
        mr_valid = fobs.main_route_valid.bool()
        mr_vk = fobs.main_route_known.bool() & mr_valid.unsqueeze(-1)
        mr_fk = fobs.main_route_flags_known.bool() & mr_valid.unsqueeze(-1)
        mr_in = torch.cat([
            torch.where(mr_vk, fobs.main_route_val.float(), torch.zeros_like(fobs.main_route_val, dtype=torch.float32)),
            mr_vk.float(),
            torch.where(mr_fk, fobs.main_route_flags.float(), torch.zeros_like(fobs.main_route_flags, dtype=torch.float32)),
            mr_fk.float(),
        ], dim=-1)
        mr_proj = self.route(mr_in).to(tdtype)
        mr_tok = torch.where(mr_valid.unsqueeze(-1), mr_proj + slots[26:42].unsqueeze(0), torch.zeros_like(mr_proj))

        # 42..53. Alt route `[B, 12, 30]` (shares `self.route` MLP, independent slots & valid mask)
        ar_valid = fobs.alt_route_valid.bool()
        ar_vk = fobs.alt_route_known.bool() & ar_valid.unsqueeze(-1)
        ar_fk = fobs.alt_route_flags_known.bool() & ar_valid.unsqueeze(-1)
        ar_in = torch.cat([
            torch.where(ar_vk, fobs.alt_route_val.float(), torch.zeros_like(fobs.alt_route_val, dtype=torch.float32)),
            ar_vk.float(),
            torch.where(ar_fk, fobs.alt_route_flags.float(), torch.zeros_like(fobs.alt_route_flags, dtype=torch.float32)),
            ar_fk.float(),
        ], dim=-1)
        ar_proj = self.route(ar_in).to(tdtype)
        ar_tok = torch.where(ar_valid.unsqueeze(-1), ar_proj + slots[42:54].unsqueeze(0), torch.zeros_like(ar_proj))

        # 54..59. Dynamic obstacles `[B, 6, 20]`
        ob_valid = fobs.obstacles_valid.bool()
        ob_k = fobs.obstacles_known.bool() & ob_valid.unsqueeze(-1)
        ob_in = torch.cat([
            torch.where(ob_k, fobs.obstacles_val.float(), torch.zeros_like(fobs.obstacles_val, dtype=torch.float32)),
            ob_k.float(),
        ], dim=-1)
        ob_proj = self.obstacle(ob_in).to(tdtype)
        ob_tok = torch.where(ob_valid.unsqueeze(-1), ob_proj + slots[54:60].unsqueeze(0), torch.zeros_like(ob_proj))

        # 60..63. Causal 32-frame history `[B, 32, 129]` -> `[B, 4, d]`
        hist_tok_valid = (
            torch.ones((B, 4), dtype=torch.bool, device=device)
            if fobs.history_token_valid is None
            else fobs.history_token_valid.bool()
        )
        hist_any = hist_tok_valid.any(dim=-1)  # [B]
        hk = fobs.history_known.bool() & hist_any[:, None, None]
        hv_frame = fobs.history_valid_frame.bool() & hist_any[:, None]
        h_val_clean = torch.where(hk, fobs.history_val.float(), torch.zeros_like(fobs.history_val, dtype=torch.float32))
        hist_in = torch.cat([h_val_clean, hk.float(), hv_frame.unsqueeze(-1).float()], dim=-1)  # [B, 32, 129]
        hist_proj = self.hist(hist_in).to(tdtype)  # [B, 4, d]
        hist_tok = torch.where(hist_tok_valid.unsqueeze(-1), hist_proj + slots[60:64].unsqueeze(0), torch.zeros_like(hist_proj))

        tokens = torch.cat([cls_tok, bev_tok, foot_tok, mr_tok, ar_tok, ob_tok, hist_tok], dim=1)  # [B, 64, d]
        token_valid = torch.cat([
            cls_valid,
            bev_valid,
            foot_valid.unsqueeze(1),
            mr_valid,
            ar_valid,
            ob_valid,
            hist_tok_valid,
        ], dim=1)  # [B, 64]
        return tokens, token_valid, z_vehicle, foot_raw

    def forward_trunk(
        self,
        tokens: torch.Tensor,
        token_valid: torch.Tensor,
        z_vehicle: torch.Tensor,
        foot_raw: torch.Tensor,
    ) -> torch.Tensor:
        x = tokens
        for blk in self.blocks:
            x = blk(x, z_vehicle, token_valid)
        cls_out = x[:, 0, :]
        with torch.amp.autocast(x.device.type, enabled=False):
            readout = self.out_norm((cls_out + foot_raw).float())
            # Call the module so an injected LoRA head contributes its trainable update.
            return self.action_head(readout)


class FoundationCriticBlock(nn.Module):
    """Sequence-length-1 Pre-LN (affine=False) + FiLM + SiLU ResMLP + LayerScale(0.1) block."""

    def __init__(self, c_dim: int, hidden_dim: int, z_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_dim, eps=1e-5, elementwise_affine=False)
        self.ffn = TwoLayerMLP(c_dim, hidden_dim, c_dim)
        self.film = nn.Linear(z_dim, 2 * c_dim, bias=True)
        self.ls = nn.Parameter(torch.full((c_dim,), 0.1))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xdt = x.dtype
        gamma, beta = self.film(z).to(xdt).chunk(2, dim=-1)
        h = ((1.0 + gamma) * self.norm(x) + beta).to(xdt)
        return x + self.ls.to(xdt) * self.ffn(h).to(xdt)


class FoundationCritic(nn.Module):
    """8-Query Cross-Attention Pooled Twin-Gamma Critic (`[V_short, V_long]`) + PopArt Normalization."""

    num_queries = 8
    pool_dim = 256
    pool_heads = 4

    def __init__(
        self,
        d_actor: int,
        z_dim: int,
        c_dim: int,
        hc_dim: int,
        num_blocks: int,
    ) -> None:
        super().__init__()
        self.d_actor = int(d_actor)
        self.z_dim = int(z_dim)
        self.c_dim = int(c_dim)
        self.hc_dim = int(hc_dim)
        self.num_blocks = int(num_blocks)
        self.head_dim = self.pool_dim // self.pool_heads

        self.queries = nn.Parameter(torch.empty(self.num_queries, self.pool_dim))
        self.q_proj = nn.Linear(self.pool_dim, self.pool_dim, bias=False)
        self.k_proj = nn.Linear(self.d_actor, self.pool_dim, bias=False)
        self.v_proj = nn.Linear(self.d_actor, self.pool_dim, bias=False)
        self.o_proj = nn.Linear(self.pool_dim, self.pool_dim, bias=False)

        self.score = nn.Linear(self.pool_dim, 1, bias=False)
        self.in_proj = nn.Linear(self.pool_dim, self.c_dim, bias=False)

        self.blocks = nn.ModuleList([
            FoundationCriticBlock(self.c_dim, self.hc_dim, self.z_dim)
            for _ in range(self.num_blocks)
        ])
        self.out_norm = nn.LayerNorm(self.c_dim, eps=1e-5, elementwise_affine=False)
        self.head = nn.Linear(self.c_dim, 2, bias=True)

        # PopArt statistics buffers (0 trainable parameters; persisted in state_dict & LoRA manifest)
        self.register_buffer("popart_mu", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("popart_m2", torch.ones(2, dtype=torch.float64))
        self.register_buffer("popart_sigma", torch.ones(2, dtype=torch.float64))
        self.register_buffer("popart_count", torch.zeros(1, dtype=torch.float64))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        nn.init.zeros_(self.score.weight)

        film_std = 1e-3 / math.sqrt(float(self.z_dim))
        for blk in self.blocks:
            nn.init.normal_(blk.film.weight, mean=0.0, std=film_std)
            nn.init.zeros_(blk.film.bias)
            nn.init.constant_(blk.ls, 0.1)

        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

    def forward_normalized(
        self,
        tokens_pre_fusion: torch.Tensor,
        key_valid: torch.Tensor,
        z_vehicle: torch.Tensor,
    ) -> torch.Tensor:
        """Compute normalized value prediction `[B, 2]` in FP32."""
        B = tokens_pre_fusion.shape[0]
        tdt = tokens_pre_fusion.dtype
        q_base = self.queries.to(tdt).unsqueeze(0).expand(B, self.num_queries, self.pool_dim)  # [B, 8, 256]

        q = self.q_proj(q_base).view(B, self.num_queries, self.pool_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens_pre_fusion).view(B, FOUNDATION_TOKENS, self.pool_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens_pre_fusion).view(B, FOUNDATION_TOKENS, self.pool_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=key_valid[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
        )
        u = q_base + self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, self.num_queries, self.pool_dim)).to(tdt)  # [B, 8, 256]

        # Shared score -> FP32 softmax pooling across 8 queries -> sequence length becomes 1!
        weights = torch.softmax(self.score(u).float(), dim=1).to(u.dtype)  # [B, 8, 1]
        pooled = (weights * u).sum(dim=1)                                  # [B, 256]
        h = self.in_proj(pooled)                                           # [B, c]
        for blk in self.blocks:
            h = blk(h, z_vehicle)
        with torch.amp.autocast(h.device.type, enabled=False):
            h_out = self.out_norm(h.float())
            return F.linear(h_out, self.head.weight.float(), self.head.bias.float())

    def unnormalize(self, v_norm: torch.Tensor) -> torch.Tensor:
        sigma = self.popart_sigma.to(device=v_norm.device, dtype=torch.float32)
        mu = self.popart_mu.to(device=v_norm.device, dtype=torch.float32)
        return v_norm.float() * sigma + mu

    def normalize_target(self, target_unnorm: torch.Tensor) -> torch.Tensor:
        sigma = self.popart_sigma.to(device=target_unnorm.device, dtype=torch.float32)
        mu = self.popart_mu.to(device=target_unnorm.device, dtype=torch.float32)
        return (target_unnorm.float() - mu) / sigma

    def reset_domain_count(self) -> None:
        """Reset PopArt sample count `N = 0` for new LoRA domain calibration while keeping base `(mu, sigma, W, b)`."""
        self.popart_count.zero_()

    @torch.no_grad()
    def update_popart(
        self,
        targets_unnorm: torch.Tensor,
        optim: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        """Exact PopArt statistics update + output-preserving weight/bias/Adam-moment rescaling."""
        if targets_unnorm.ndim != 2 or targets_unnorm.shape[-1] != 2:
            raise ValueError(f"PopArt expects [N, 2] unnormalized targets, got {tuple(targets_unnorm.shape)}")
        n = int(targets_unnorm.shape[0])
        if n == 0:
            return {"updated": False, "n": 0}

        y = targets_unnorm.detach().to(torch.float64)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            local_stats = torch.tensor(
                [float(n), float(y[:, 0].sum().item()), float(y[:, 1].sum().item()),
                 float(y[:, 0].pow(2).sum().item()), float(y[:, 1].pow(2).sum().item())],
                dtype=torch.float64,
                device=y.device,
            )
            torch.distributed.all_reduce(local_stats, op=torch.distributed.ReduceOp.SUM)
            total_n = float(local_stats[0].item())
            if total_n <= 0:
                return {"updated": False, "n": 0}
            y_mean = local_stats[1:3] / total_n
            y2_mean = local_stats[3:5] / total_n
        else:
            total_n = float(n)
            y_mean = y.mean(dim=0)
            y2_mean = y.pow(2).mean(dim=0)

        prev_N = float(self.popart_count.item())
        eta = total_n / (total_n + min(prev_N, float(1 << 20)))

        old_mu = self.popart_mu.to(device=y.device, dtype=torch.float64).clone()
        old_m2 = self.popart_m2.to(device=y.device, dtype=torch.float64).clone()
        old_sigma = self.popart_sigma.to(device=y.device, dtype=torch.float64).clone()

        new_mu = (1.0 - eta) * old_mu + eta * y_mean
        new_m2 = (1.0 - eta) * old_m2 + eta * y2_mean
        new_sigma = torch.clamp(new_m2 - new_mu.pow(2), min=1e-4).sqrt()

        k64 = old_sigma / new_sigma  # [2]
        w_dtype = self.head.weight.dtype
        w_dev = self.head.weight.device
        old_b64 = self.head.bias.detach().to(device=y.device, dtype=torch.float64)
        new_b64 = (old_sigma * old_b64 + old_mu - new_mu) / new_sigma

        self.head.weight.mul_(k64.to(device=w_dev, dtype=w_dtype).unsqueeze(-1))
        self.head.bias.copy_(new_b64.to(device=w_dev, dtype=self.head.bias.dtype))

        if optim is not None:
            k_sq64 = k64.pow(2)
            w_state = optim.state.get(self.head.weight)
            if isinstance(w_state, dict):
                if isinstance(w_state.get("exp_avg"), torch.Tensor):
                    t = w_state["exp_avg"]
                    t.mul_(k64.to(device=t.device, dtype=t.dtype).unsqueeze(-1))
                if isinstance(w_state.get("exp_avg_sq"), torch.Tensor):
                    t = w_state["exp_avg_sq"]
                    t.mul_(k_sq64.to(device=t.device, dtype=t.dtype).unsqueeze(-1))
            b_state = optim.state.get(self.head.bias)
            if isinstance(b_state, dict):
                if isinstance(b_state.get("exp_avg"), torch.Tensor):
                    t = b_state["exp_avg"]
                    t.mul_(k64.to(device=t.device, dtype=t.dtype))
                if isinstance(b_state.get("exp_avg_sq"), torch.Tensor):
                    t = b_state["exp_avg_sq"]
                    t.mul_(k_sq64.to(device=t.device, dtype=t.dtype))

        self.popart_mu.copy_(new_mu.to(device=self.popart_mu.device, dtype=self.popart_mu.dtype))
        self.popart_m2.copy_(new_m2.to(device=self.popart_m2.device, dtype=self.popart_m2.dtype))
        self.popart_sigma.copy_(new_sigma.to(device=self.popart_sigma.device, dtype=self.popart_sigma.dtype))
        self.popart_count.fill_(prev_N + total_n)

        return {
            "updated": True,
            "n": int(total_n),
            "eta": float(eta),
            "mu": [float(v) for v in new_mu.tolist()],
            "sigma": [float(v) for v in new_sigma.tolist()],
        }


FOUNDATION_VARIANTS: dict[str, dict[str, int]] = {
    "foundation_base": {
        "d_model": 384,
        "num_heads": 6,
        "ffn_dim": 1024,
        "z_dim": 128,
        "num_layers": 6,
        "c_dim": 512,
        "hc_dim": 1536,
        "num_critic_blocks": 3,
    },
    "foundation_xl": {
        "d_model": 512,
        "num_heads": 8,
        "ffn_dim": 1024,
        "z_dim": 192,
        "num_layers": 8,
        "c_dim": 1024,
        "hc_dim": 3584,
        "num_critic_blocks": 4,
    },
}


class KartFoundationPolicy(nn.Module):
    """Production KartSim Foundation Policy (`foundation_base` 18.11M / `foundation_xl` 56.64M)."""

    is_foundation_policy = True
    is_pro_policy = True

    def __init__(
        self,
        variant: str = "foundation_base",
        heads: Sequence[int] | None = None,
        window: int = FOUNDATION_WINDOW,
        critic_stem_grad_scale: float = 0.25,
        include_critic: bool = True,
        reverse_start: bool = False,
    ) -> None:
        super().__init__()
        if variant not in FOUNDATION_VARIANTS:
            raise ValueError(f"Unknown Foundation variant {variant!r}; expected one of {tuple(FOUNDATION_VARIANTS)}")
        cfg = FOUNDATION_VARIANTS[variant]
        self.variant = variant
        self.obs_dim = FOUNDATION_NATIVE_OBS_DIM  # Native `foundation_obs_v1` wire dim (also accepts 137-dim bridge & FoundationObs)
        self.window = int(window)
        self.heads = list(HEADS if heads is None else heads)
        self.critic_stem_grad_scale = float(critic_stem_grad_scale)
        self.obs_schema = OBS_SCHEMA_NATIVE

        self.veh_normalizer = VehPhysNormalizer()
        self.actor = FoundationActor(
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            ffn_dim=cfg["ffn_dim"],
            z_dim=cfg["z_dim"],
            num_layers=cfg["num_layers"],
            heads=self.heads,
            reverse_start=reverse_start,
        )
        self.critic: FoundationCritic | None = (
            FoundationCritic(
                d_actor=cfg["d_model"],
                z_dim=cfg["z_dim"],
                c_dim=cfg["c_dim"],
                hc_dim=cfg["hc_dim"],
                num_blocks=cfg["num_critic_blocks"],
            )
            if include_critic
            else None
        )

    def set_critic_stem_grad_scale(self, scale: float) -> None:
        self.critic_stem_grad_scale = float(scale)

    def update_norm(self, obs: torch.Tensor) -> None:
        """No-op for compatibility with legacy trainers: Foundation uses metric inputs + PopArt value scaling."""
        return None

    def build_optimizer_param_groups(
        self,
        lr: float,
        weight_decay: float = 1e-4,
        params: Sequence[nn.Parameter] | None = None,
    ) -> list[dict[str, Any]]:
        """Exclude PopArt value head (`critic.head.*`) from AdamW weight decay to preserve exact PopArt invariance."""
        head_ids = set()
        if self.critic is not None:
            head_ids = {id(self.critic.head.weight), id(self.critic.head.bias)}

        pool = list(self.parameters()) if params is None else list(params)
        decay_params = [p for p in pool if p.requires_grad and id(p) not in head_ids]
        no_decay_params = [p for p in pool if p.requires_grad and id(p) in head_ids]
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "lr": float(lr), "weight_decay": float(weight_decay)})
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": float(lr), "weight_decay": 0.0})
        return groups

    def _coerce_obs(
        self,
        obs_or_fobs: FoundationObs | torch.Tensor,
        raw_win: torch.Tensor | None = None,
        *,
        veh_phys: torch.Tensor | None = None,
        veh_present: torch.Tensor | None = None,
        history_valid_frame: torch.Tensor | None = None,
    ) -> FoundationObs:
        if isinstance(obs_or_fobs, FoundationObs):
            return obs_or_fobs.validate_schema()
        if obs_or_fobs.shape[-1] == FOUNDATION_NATIVE_OBS_DIM:
            self.obs_schema = OBS_SCHEMA_NATIVE
            return unpack_native_foundation_obs(
                obs_or_fobs,
                raw_win,
                veh_phys=veh_phys,
                veh_present=veh_present,
                history_valid_frame=history_valid_frame,
                heads=self.heads,
            )
        self.obs_schema = OBS_SCHEMA_BRIDGE
        return bridge_from_pro137(
            obs_or_fobs,
            raw_win,
            veh_phys=veh_phys,
            veh_present=veh_present,
            history_valid_frame=history_valid_frame,
            heads=self.heads,
        )

    def _resolve_logit_mask(self, fobs: FoundationObs) -> torch.Tensor:
        if fobs.valid_logit_mask is not None:
            return fobs.valid_logit_mask.bool()
        return build_valid_logit_mask_from_foot(fobs.foot, heads=self.heads)

    def forward_actor_and_critic(
        self,
        fobs: FoundationObs,
        *,
        need_critic: bool = True,
        return_normalized_value: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tokens, token_valid, z_vehicle, foot_raw = self.actor.encode_tokens(fobs, self.veh_normalizer)
        raw_logits = self.actor.forward_trunk(tokens, token_valid, z_vehicle, foot_raw)
        valid_mask = self._resolve_logit_mask(fobs)
        # Apply mask in FP32 so masked items are strictly suppressed before FP32 log_softmax
        masked_logits = raw_logits.float().masked_fill(~valid_mask, -1e9)

        values: torch.Tensor | None = None
        if need_critic:
            if self.critic is None:
                raise RuntimeError("Critic is not loaded on this actor-only KartFoundationPolicy instance.")
            c_tokens = critic_input(tokens, self.critic_stem_grad_scale)
            c_z = critic_input(z_vehicle, self.critic_stem_grad_scale)
            v_norm = self.critic.forward_normalized(c_tokens, token_valid, c_z)
            values = v_norm if return_normalized_value else self.critic.unnormalize(v_norm)
        return masked_logits, valid_mask, values

    @staticmethod
    def _sample_or_argmax(
        masked_logits: torch.Tensor,
        heads: Sequence[int],
        deterministic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        actions = []
        logp = torch.zeros(masked_logits.shape[0], dtype=torch.float32, device=masked_logits.device)
        for part in masked_logits.float().split(list(heads), dim=-1):
            log_probs = F.log_softmax(part, dim=-1)
            if deterministic:
                choice = log_probs.argmax(dim=-1)
            else:
                gumbel = -torch.empty_like(log_probs).exponential_().clamp_min(1e-20).log()
                choice = (log_probs + gumbel).argmax(dim=-1)
            actions.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        return torch.stack(actions, dim=-1), logp

    @torch.no_grad()
    def predict_actor(
        self,
        obs_or_fobs: FoundationObs | torch.Tensor,
        raw_win: torch.Tensor | None = None,
        *,
        deterministic: bool = True,
        veh_phys: torch.Tensor | None = None,
        veh_present: torch.Tensor | None = None,
        history_valid_frame: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Authoritative actor-only closed-loop inference (does not require or evaluate Critic)."""
        fobs = self._coerce_obs(
            obs_or_fobs,
            raw_win,
            veh_phys=veh_phys,
            veh_present=veh_present,
            history_valid_frame=history_valid_frame,
        )
        masked_logits, _, _ = self.forward_actor_and_critic(fobs, need_critic=False)
        return self._sample_or_argmax(masked_logits, self.heads, deterministic=deterministic)

    @torch.no_grad()
    def act(
        self,
        obs_or_fobs: FoundationObs | torch.Tensor,
        raw_win: torch.Tensor | None = None,
        deterministic: bool = False,
        *,
        veh_phys: torch.Tensor | None = None,
        veh_present: torch.Tensor | None = None,
        history_valid_frame: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample/select 5-head action + logp + original-unit Twin-Gamma `[V_short, V_long]`."""
        fobs = self._coerce_obs(
            obs_or_fobs,
            raw_win,
            veh_phys=veh_phys,
            veh_present=veh_present,
            history_valid_frame=history_valid_frame,
        )
        need_critic = self.critic is not None
        masked_logits, _, values = self.forward_actor_and_critic(fobs, need_critic=need_critic)
        actions, logp = self._sample_or_argmax(masked_logits, self.heads, deterministic=deterministic)
        if values is None:
            values = torch.zeros((fobs.batch_size, 2), dtype=torch.float32, device=fobs.device)
        return actions, logp, values

    @torch.no_grad()
    def value(
        self,
        obs_or_fobs: FoundationObs | torch.Tensor,
        raw_win: torch.Tensor | None = None,
        *,
        veh_phys: torch.Tensor | None = None,
        veh_present: torch.Tensor | None = None,
        history_valid_frame: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate original-unit Twin-Gamma `[V_short, V_long]` without running Actor fusion blocks."""
        if self.critic is None:
            raise RuntimeError("Critic is not loaded on this actor-only KartFoundationPolicy instance.")
        fobs = self._coerce_obs(
            obs_or_fobs,
            raw_win,
            veh_phys=veh_phys,
            veh_present=veh_present,
            history_valid_frame=history_valid_frame,
        )
        tokens, token_valid, z_vehicle, _ = self.actor.encode_tokens(fobs, self.veh_normalizer)
        v_norm = self.critic.forward_normalized(tokens.detach(), token_valid, z_vehicle.detach())
        return self.critic.unnormalize(v_norm)

    def evaluate(
        self,
        obs_or_fobs: FoundationObs | torch.Tensor,
        raw_win_or_action: torch.Tensor,
        action: torch.Tensor | None = None,
        *,
        veh_phys: torch.Tensor | None = None,
        veh_present: torch.Tensor | None = None,
        history_valid_frame: torch.Tensor | None = None,
        return_normalized_value: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(logp, entropy, values)` in FP32.

        Accepts either `(fobs, action)` when `obs_or_fobs` is `FoundationObs`, or `(raw_obs, raw_win, action)`
        for drop-in compatibility with unified PPO training loops.
        """
        if isinstance(obs_or_fobs, FoundationObs) and action is None:
            fobs = obs_or_fobs.validate_schema()
            act_t = raw_win_or_action
        else:
            if action is None:
                raise ValueError("evaluate(raw_obs, raw_win, action) requires action tensor")
            fobs = self._coerce_obs(
                obs_or_fobs,
                raw_win_or_action,
                veh_phys=veh_phys,
                veh_present=veh_present,
                history_valid_frame=history_valid_frame,
            )
            act_t = action

        masked_logits, valid_mask, values = self.forward_actor_and_critic(
            fobs,
            need_critic=True,
            return_normalized_value=return_normalized_value,
        )
        assert values is not None

        logp = torch.zeros(fobs.batch_size, dtype=torch.float32, device=fobs.device)
        entropy = torch.zeros(fobs.batch_size, dtype=torch.float32, device=fobs.device)
        for i, (part, mask_part) in enumerate(
            zip(masked_logits.float().split(self.heads, dim=-1), valid_mask.split(self.heads, dim=-1))
        ):
            log_probs = F.log_softmax(part, dim=-1)
            safe_log_probs = torch.where(mask_part, log_probs, torch.zeros_like(log_probs))
            probs = torch.where(mask_part, safe_log_probs.exp(), torch.zeros_like(safe_log_probs))
            logp = logp + log_probs.gather(-1, act_t[:, i].long().unsqueeze(-1)).squeeze(-1)
            entropy = entropy + (-probs * safe_log_probs).sum(dim=-1)
        return logp, entropy, values

    def load_actor_only(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load only `actor.*` and `veh_normalizer.*` keys for low-memory authoritative race deployment."""
        actor_sd = {}
        norm_sd = {}
        for k, v in state_dict.items():
            if k.startswith("actor."):
                actor_sd[k[len("actor."):]] = v
            elif k.startswith("veh_normalizer."):
                norm_sd[k[len("veh_normalizer."):]] = v
        self.actor.load_state_dict(actor_sd, strict=True)
        if norm_sd:
            self.veh_normalizer.load_state_dict(norm_sd, strict=False)


def compute_matched_twin_pbrs(
    r_task: torch.Tensor,
    phi_t: torch.Tensor,
    phi_next: torch.Tensor,
    terminated: torch.Tensor,
    gammas: tuple[float, float] = POPART_GAMMAS,
) -> torch.Tensor:
    """Compute per-head matched PBRS rewards `[..., 2]`: `r_i = r_task + gamma_i * phi_next_eff - phi_t`.

    Terminal potential is strictly `0.0` for BOTH finished and failed true-terminal transitions (`terminated == True`),
    preventing non-zero terminal bias under `gamma_short != gamma_long`.
    """
    term_mask = terminated.bool()
    phi_next_eff = torch.where(term_mask, torch.zeros_like(phi_next, dtype=torch.float32), phi_next.float())
    phi_cur = phi_t.float()
    rt = r_task.float()
    r_short = rt + float(gammas[0]) * phi_next_eff - phi_cur
    r_long = rt + float(gammas[1]) * phi_next_eff - phi_cur
    return torch.stack([r_short, r_long], dim=-1)


def compute_topological_fork_progress(
    p_fork: torch.Tensor | float,
    p_merge: torch.Tensor | float,
    arc_s: torch.Tensor,
    branch_length: torch.Tensor,
) -> torch.Tensor:
    """Cliff-free topological node progress `P_i(s) = P_F + (P_M - P_F) * (s / l_i)` across fork/merge branches.

    Eliminates the `-15.77 m` / `-8.62 m` discounted entry penalty cliff that raw geodesic distance inflicts
    when choosing a longer safe main road over a high-risk shortcut under `gamma_short = 0.995`.
    """
    ratio = (arc_s.float() / torch.clamp(branch_length.float(), min=1e-4)).clamp(0.0, 1.0)
    return float(p_fork) + (float(p_merge) - float(p_fork)) * ratio if isinstance(p_fork, (int, float)) and isinstance(p_merge, (int, float)) else (p_fork + (p_merge - p_fork) * ratio)
