"""Zero-copy GPU Vectorized KartSim Environment (`WarpKartVecEnv`) and
CUDA-Graph `RolloutGraphRunner`.

Full-pipeline VRAM zero-copy contract during steady-state rollout:
- All obs/act/logp/val/rew/done/tail/return-variance tensors are pre-allocated
  once on CUDA and shared with Warp via `wp.from_torch(..., requires_grad=False)`.
- `RolloutGraphRunner` captures `K` consecutive `(policy.act -> Warp step ->
  truncation bootstrap -> float64 return-variance scaling -> rollout buffer write)`
  steps into a single `torch.cuda.CUDAGraph` on a dedicated CUDA stream and
  replays it `T // K` times per round with ZERO host syncs and ZERO PCIe H2D/D2H.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

from .asset_cache import WarpTrackAssets, load_or_export_assets
from .foundation_sensors import FOUNDATION_NATIVE_OBS_DIM, WarpFoundationSensors
from .kernels_input_frame import launch_frame_begin, launch_frame_end
from .kernels_obstacles_rail import prepare_obstacle_templates
from .kernels_rl import (
    PRO_OBS_DIM_FULL,
    RL_OBS_DIM,
    WarpRlState,
    launch_post_frame,
    launch_rl_auto_reset,
    launch_rl_decision_end,
    launch_rl_decode,
    launch_rl_update_reward_weights,
)
from .kernels_substep import launch_substeps
from .lidar import WarpRayGridLidar
from .spatial import WarpScene
from .state import RouteGpuData, WarpSimState


# ---------------------------------------------------------------------------
# Warp Helper Kernels for RolloutGraphRunner (uniform block_dim=128)
# ---------------------------------------------------------------------------

@wp.kernel
def zero_rl_stats_kernel(
    stat_ep_count: wp.array(dtype=int),
    stat_outcomes: wp.array(dtype=int),
    stat_ep_m_sum: wp.array(dtype=float),
    stat_ep_s_sum: wp.array(dtype=float),
    t_base: wp.array(dtype=int),
):
    if wp.tid() == 0:
        stat_ep_count[0] = 0
        for i in range(6):
            stat_outcomes[i] = 0
        stat_ep_m_sum[0] = 0.0
        stat_ep_s_sum[0] = 0.0
        t_base[0] = 0


@wp.kernel
def rollout_store_pre_step_kernel(
    t_base: wp.array(dtype=int),
    k_offset: int,
    obs_cur: wp.array2d(dtype=float),
    act_cur: wp.array2d(dtype=wp.int64),
    logp_cur: wp.array(dtype=float),
    val_cur: wp.array(dtype=float),
    obs_buf: wp.array3d(dtype=float),
    act_buf: wp.array3d(dtype=wp.int64),
    logp_buf: wp.array2d(dtype=float),
    val_buf: wp.array2d(dtype=float),
):
    e = wp.tid()
    row = t_base[0] + k_offset
    for d in range(82):
        obs_buf[row, e, d] = obs_cur[e, d]
    for h in range(5):
        act_buf[row, e, h] = act_cur[e, h]
    logp_buf[row, e] = logp_cur[e]
    val_buf[row, e] = val_cur[e]


@wp.kernel
def pro_rollout_store_pre_step_kernel(
    t_base: wp.array(dtype=int),
    k_offset: int,
    obs_dim: int,
    win_len: int,
    dyn_dim: int,
    obs_cur: wp.array2d(dtype=float),
    win_cur: wp.array3d(dtype=float),
    act_cur: wp.array2d(dtype=wp.int64),
    logp_cur: wp.array(dtype=float),
    val_cur: wp.array2d(dtype=float),
    obs_buf: wp.array3d(dtype=float),
    win_buf: wp.array4d(dtype=wp.float16),
    act_buf: wp.array3d(dtype=wp.int64),
    logp_buf: wp.array2d(dtype=float),
    val_buf: wp.array3d(dtype=float),
):
    e = wp.tid()
    row = t_base[0] + k_offset
    for d in range(obs_dim):
        obs_buf[row, e, d] = obs_cur[e, d]
    for w in range(win_len):
        for c in range(dyn_dim):
            win_buf[row, e, w, c] = wp.float16(win_cur[e, w, c])
    for h in range(5):
        act_buf[row, e, h] = act_cur[e, h]
    logp_buf[row, e] = logp_cur[e]
    val_buf[row, e, 0] = val_cur[e, 0]
    val_buf[row, e, 1] = val_cur[e, 1]


@wp.kernel
def pro_rollout_store_post_step_kernel(
    t_base: wp.array(dtype=int),
    k_offset: int,
    rew: wp.array(dtype=float),
    done: wp.array(dtype=int),
    boot_val: wp.array2d(dtype=float),
    returns_acc: wp.array(dtype=wp.float64),
    ret_var: wp.array(dtype=wp.float64),
    rew_buf: wp.array2d(dtype=float),
    done_buf: wp.array2d(dtype=float),
    trunc_boot_buf: wp.array3d(dtype=float),
):
    """Scale reward, store separate Twin-Gamma done==2 bootstrap values, reset returns_acc[done!=0]."""
    e = wp.tid()
    row = t_base[0] + k_offset
    denom = wp.sqrt(ret_var[0]) + wp.float64(1.0e-8)
    scaled = float(wp.float64(rew[e]) / denom)
    d = done[e]
    if d == 2:
        trunc_boot_buf[row, e, 0] = boot_val[e, 0]
        trunc_boot_buf[row, e, 1] = boot_val[e, 1]
    else:
        trunc_boot_buf[row, e, 0] = 0.0
        trunc_boot_buf[row, e, 1] = 0.0
    if d != 0:
        returns_acc[e] = wp.float64(0.0)
        done_buf[row, e] = 1.0
    else:
        done_buf[row, e] = 0.0
    rew_buf[row, e] = scaled


@wp.kernel
def ret_var_update_f64_kernel(
    B: int,
    gamma: wp.float64,
    rew: wp.array(dtype=float),
    returns_acc: wp.array(dtype=wp.float64),
    ret_var: wp.array(dtype=wp.float64),
    ret_count: wp.array(dtype=wp.float64),
):
    """Exact float64 non-Welford return-variance update matching train.py:1237-1241."""
    if wp.tid() == 0:
        s = wp.float64(0.0)
        for e in range(B):
            v = returns_acc[e] * gamma + wp.float64(rew[e])
            returns_acc[e] = v
            s = s + v
        inv_b = wp.float64(1.0) / wp.float64(B)
        mean = s * inv_b
        ssq = wp.float64(0.0)
        for e in range(B):
            d = returns_acc[e] - mean
            ssq = ssq + d * d
        batch_var = ssq * inv_b
        n_f = wp.float64(B)
        old_cnt = ret_count[0]
        total = old_cnt + n_f
        ret_var[0] = (ret_var[0] * old_cnt + batch_var * n_f) / total
        ret_count[0] = total


@wp.kernel
def rollout_store_post_step_kernel(
    t_base: wp.array(dtype=int),
    k_offset: int,
    gamma_f32: float,
    rew: wp.array(dtype=float),
    done: wp.array(dtype=int),
    boot_val: wp.array(dtype=float),
    returns_acc: wp.array(dtype=wp.float64),
    ret_var: wp.array(dtype=wp.float64),
    rew_buf: wp.array2d(dtype=float),
    done_buf: wp.array2d(dtype=float),
):
    """Scale reward, apply done==2 truncation bootstrap, reset returns_acc[done!=0], write row."""
    e = wp.tid()
    row = t_base[0] + k_offset
    denom = wp.sqrt(ret_var[0]) + wp.float64(1.0e-8)
    scaled = float(wp.float64(rew[e]) / denom)
    d = done[e]
    if d == 2:
        scaled = scaled + gamma_f32 * boot_val[e]
    if d != 0:
        returns_acc[e] = wp.float64(0.0)
        done_buf[row, e] = 1.0
    else:
        done_buf[row, e] = 0.0
    rew_buf[row, e] = scaled


@wp.kernel
def advance_t_base_kernel(
    t_base: wp.array(dtype=int),
    k_steps: int,
    T: int,
):
    if wp.tid() == 0:
        nxt = t_base[0] + k_steps
        if nxt >= T:
            nxt = nxt - T
        t_base[0] = nxt


@wp.kernel
def pack_round_stats_kernel(
    stat_ep_count: wp.array(dtype=int),
    stat_outcomes: wp.array(dtype=int),
    stat_ep_m_sum: wp.array(dtype=float),
    stat_ep_s_sum: wp.array(dtype=float),
    ret_var: wp.array(dtype=wp.float64),
    ret_count: wp.array(dtype=wp.float64),
    out_f64: wp.array(dtype=wp.float64),
):
    if wp.tid() == 0:
        out_f64[0] = wp.float64(stat_ep_count[0])
        for i in range(6):
            out_f64[1 + i] = wp.float64(stat_outcomes[i])
        out_f64[7] = wp.float64(stat_ep_m_sum[0])
        out_f64[8] = wp.float64(stat_ep_s_sum[0])
        out_f64[9] = ret_var[0]
        out_f64[10] = ret_count[0]


# ---------------------------------------------------------------------------
# Action Encoding Helper (matches bench/action-space.ts & rl/action_space.py)
# ---------------------------------------------------------------------------

def _decode_encoded_actions_np(encoded: np.ndarray) -> np.ndarray:
    """Decode uint8 packed action IDs into `(B, 5)` int64 heads matching action-space.ts.

    Encoding in action-space.ts / rl/action_space.py:
      base (0..71): steer in {0,1,2} (stride 1), accel in {0,1,2} (stride 3),
                    drift in {0,1} (stride 9), boost in {0,1} (stride 18),
                    exceed in {0,1} (stride 36)
      steer == 3 (72..95): 72 + accel + 3*drift + 6*boost + 12*exceed
    """
    codes = np.asarray(encoded, dtype=np.int64).reshape(-1)
    B = codes.shape[0]
    out = np.empty((B, 5), dtype=np.int64)
    is_both = codes >= 72
    # Normal range 0..71
    c0 = np.where(is_both, 0, codes)
    out[:, 0] = c0 % 3
    out[:, 1] = (c0 // 3) % 3
    out[:, 2] = (c0 // 9) % 2
    out[:, 3] = (c0 // 18) % 2
    out[:, 4] = (c0 // 36) % 2
    # Both-steer range 72..95
    if np.any(is_both):
        c1 = codes[is_both] - 72
        out[is_both, 0] = 3
        out[is_both, 1] = c1 % 3
        out[is_both, 2] = (c1 // 3) % 2
        out[is_both, 3] = (c1 // 6) % 2
        out[is_both, 4] = (c1 // 12) % 2
    return out


# ---------------------------------------------------------------------------
# WarpKartVecEnv
# ---------------------------------------------------------------------------

class WarpKartVecEnv:
    """Single-process GPU-vectorized KartSim environment with zero-copy PyTorch I/O.

    Supports both:
    - GPU zero-copy API (`reset_gpu`, `step_gpu`, `step_gpu_wp`) for `RolloutGraphRunner`
    - CPU numpy `VecEnv`-compatible API (`reset`, `step`, `close`) for eval & tests
    """

    def __init__(
        self,
        track: str | Path,
        num_envs: int,
        seed: int = 1,
        mode: str = "train",
        repeat: int = 2,
        max_steps: int = 1000,
        official_prob: float = 0.25,
        laps: int = 2,
        *,
        gauge_reward: float = 0.0,
        flying_start: bool = False,
        wall_penalty: float = 0.4,
        start_section: int = -1,
        kart: int = 0,
        kart_build: str = "",
        flying_pet: int = 0,
        finish_aware: bool = True,
        finish_drift_guard: bool = True,
        local_wall_penalty: float = 0.0,
        local_section_start: int = -1,
        local_section_end: int = -1,
        equal_branch_progress: bool = False,
        wall_speed_penalty: float = 0.0,
        mini_boost_reward: float = 0.0,
        low_speed_exceed_reward: float = 0.0,
        reverse_start: bool = False,
        shortcut_reward: float = 0.0,
        shortcut_penalty: float = 0.0,
        shortcut_practice: float = 0.0,
        shortcut_walls: bool = False,
        race_booster: bool = False,
        race_speed: int = 7,
        race_version: str = "国服",
        ksv_reference: str = "",
        ksv_time_reward: float = 0.0,
        ksv_route_reward: float = 0.0,
        virtual_wall_file: str = "",
        dual_boost: str = "auto",
        min_repress_ticks: int = 0,
        pro_obs: bool = False,
        foundation_obs: bool = False,
        time_penalty: float = 0.0,
        kinetic_shaping: float = 0.0,
        nitro_shaping: float = 0.0,
        shaping_gamma: float = 0.9992,
        parity: str = "fast",
        device: str | torch.device = "cuda:0",
        assets: WarpTrackAssets | None = None,
    ):
        wp.init()
        self.torch_device = torch.device(device)
        if self.torch_device.type == "cuda":
            dev_idx = self.torch_device.index if self.torch_device.index is not None else 0
            self.wp_device = f"cuda:{dev_idx}"
        elif self.torch_device.type == "cpu":
            self.wp_device = "cpu"
        else:
            raise ValueError(f"WarpKartVecEnv requires a CUDA or CPU device, got {device}")

        self.mode = mode
        self.eval_mode = (mode == "eval")
        self.repeat = int(repeat)
        self.tick_ms = 16
        self.B = int(num_envs)
        self.n = self.B
        self.total = self.B
        self.foundation_obs = bool(foundation_obs)
        self.pro_obs = bool(pro_obs or self.foundation_obs)
        self.min_repress_ticks = max(0, int(min_repress_ticks))
        self.obs_dim = (
            FOUNDATION_NATIVE_OBS_DIM
            if self.foundation_obs
            else (PRO_OBS_DIM_FULL if self.pro_obs else RL_OBS_DIM)
        )
        self.workers: list[Any] = []  # VecEnv compatibility for train.py race() watchdog

        # Load / export authoritative track & vehicle assets
        track_str = str(track)
        if assets is None:
            assets = load_or_export_assets(
                track_str,
                kart_item_id=int(kart),
                kart_build=str(kart_build or ""),
                flying_pet=int(flying_pet or 0),
                laps=int(laps),
                shortcut_walls=bool(shortcut_walls and not self.eval_mode),
                booster=bool(race_booster),
                dual_boost=str(dual_boost or "auto"),
                speed_grade=int(race_speed),
                speed_version=str(race_version or "国服"),
                equal_branches=bool(equal_branch_progress),
                virtual_walls=str(virtual_wall_file or ""),
            )
        self.assets = assets
        self.scene = WarpScene(assets, device=self.wp_device, parity_mode=str(parity).lower())
        self.route = RouteGpuData(assets, device=self.wp_device)
        self.lap_length = float(self.route.lap_length)
        self.sim = WarpSimState(
            self.B, self.scene, self.route, assets,
            device=self.wp_device, min_repress_ticks=self.min_repress_ticks,
        )
        self.sim.seed_rng(int(seed))
        if self.sim.n_anim > 0:
            prepare_obstacle_templates(self.sim, tick_ms=self.tick_ms)
        self.lidar = WarpRayGridLidar(self.scene)

        rl_opts = {
            "repeat": int(repeat),
            "tick_ms": self.tick_ms,
            "max_steps": int(max_steps),
            "official_prob": 1.0 if self.eval_mode else float(official_prob),
            "laps": int(laps),
            "gauge_reward": float(gauge_reward),
            "flying_start": bool(flying_start),
            "wall_penalty": float(wall_penalty),
            "start_section": int(start_section),
            "local_wall_penalty": float(local_wall_penalty),
            "local_section_start": int(local_section_start),
            "local_section_end": int(local_section_end),
            "wall_speed_penalty": float(wall_speed_penalty),
            "finish_aware": bool(finish_aware),
            "finish_drift_guard": bool(finish_drift_guard),
            "mini_boost_reward": float(mini_boost_reward),
            "low_speed_exceed_reward": float(low_speed_exceed_reward),
            "reverse_start": bool(reverse_start),
            "shortcut_reward": float(shortcut_reward),
            "shortcut_penalty": float(shortcut_penalty),
            "shortcut_practice": float(shortcut_practice),
            "ksv_reference": str(ksv_reference or ""),
            "ksv_time_reward": float(ksv_time_reward),
            "ksv_route_reward": float(ksv_route_reward),
            "pro_obs": self.pro_obs,
            "min_repress_ticks": self.min_repress_ticks,
            "time_penalty": float(time_penalty),
            "kinetic_shaping": float(kinetic_shaping),
            "nitro_shaping": float(nitro_shaping),
            "shaping_gamma": float(shaping_gamma),
        }
        self.rl = WarpRlState(self.sim, rl_opts)

        # Optional 9464-dim native foundation sensors + 137-dim internal scratch
        if self.foundation_obs:
            self.fnd_sensors: WarpFoundationSensors | None = WarpFoundationSensors(
                self.sim, self.scene, self.route,
            )
            self.pro_scratch_t: torch.Tensor | None = torch.zeros(
                (self.B, PRO_OBS_DIM_FULL), dtype=torch.float32, device=self.torch_device,
            )
            self.pro_final_scratch_t: torch.Tensor | None = torch.zeros(
                (self.B, PRO_OBS_DIM_FULL), dtype=torch.float32, device=self.torch_device,
            )
            self.pro_scratch_wp: wp.array | None = wp.from_torch(self.pro_scratch_t, requires_grad=False)
            self.pro_final_scratch_wp: wp.array | None = wp.from_torch(self.pro_final_scratch_t, requires_grad=False)
        else:
            self.fnd_sensors = None
            self.pro_scratch_t = None
            self.pro_final_scratch_t = None
            self.pro_scratch_wp = None
            self.pro_final_scratch_wp = None

        # Persistent zero-copy tensors shared with Warp (created ONCE)
        self.obs_t = torch.zeros((self.B, self.obs_dim), dtype=torch.float32, device=self.torch_device)
        self.final_obs_t = torch.zeros((self.B, self.obs_dim), dtype=torch.float32, device=self.torch_device)
        self.rew_t = torch.zeros((self.B,), dtype=torch.float32, device=self.torch_device)
        self.done_t = torch.zeros((self.B,), dtype=torch.int32, device=self.torch_device)
        self.tail_t = torch.zeros((self.B, 6), dtype=torch.float32, device=self.torch_device)
        self.act_5h_t = torch.zeros((self.B, 5), dtype=torch.int64, device=self.torch_device)

        self.obs_wp = wp.from_torch(self.obs_t, requires_grad=False)
        self.final_obs_wp = wp.from_torch(self.final_obs_t, requires_grad=False)
        self.rew_wp = wp.from_torch(self.rew_t, requires_grad=False)
        self.done_wp = wp.from_torch(self.done_t, requires_grad=False)
        self.tail_wp = wp.from_torch(self.tail_t, requires_grad=False)
        self.act_5h_wp = wp.from_torch(self.act_5h_t, requires_grad=False)

    def _default_wp_stream(self, stream=None):
        if stream is not None:
            return stream
        if self.torch_device.type == "cuda":
            return wp.stream_from_torch(torch.cuda.current_stream(self.torch_device))
        return None

    def update_reward_weights(
        self,
        gauge_reward: float,
        time_penalty: float,
        kinetic_shaping: float,
        nitro_shaping: float,
        stream=None,
    ) -> None:
        """Update live curriculum reward weights & recompute PBRS potentials in-place on GPU."""
        wp_stream = self._default_wp_stream(stream)
        launch_rl_update_reward_weights(
            self.rl, gauge_reward, time_penalty, kinetic_shaping, nitro_shaping, stream=wp_stream,
        )

    def reset_gpu(self, force_mode: int | None = None, stream=None) -> torch.Tensor:
        """Reset all B environments in-place on GPU and return zero-copy `obs_t`."""
        if force_mode is None:
            force_mode = 2 if self.eval_mode else 1
        wp_stream = self._default_wp_stream(stream)
        if self.fnd_sensors is not None and self.pro_scratch_wp is not None:
            launch_rl_auto_reset(
                self.rl, self.lidar, self.pro_scratch_wp, force_mode=int(force_mode), stream=wp_stream,
            )
            self.fnd_sensors.launch_masked_reset_obs(
                self.rl, self.pro_scratch_wp, self.obs_wp, stream=wp_stream,
            )
        else:
            launch_rl_auto_reset(self.rl, self.lidar, self.obs_wp, force_mode=int(force_mode), stream=wp_stream)
        return self.obs_t

    def step_gpu_wp(self, act_5h_wp: wp.array, stream=None) -> None:
        """Advance all B environments by one RL decision (`repeat` physics frames)
        using a pre-bound Warp view of `(B, 5)` int64 actions. 100% CUDA-Graph safe.
        """
        wp_stream = self._default_wp_stream(stream)
        base_obs_wp = self.pro_scratch_wp if self.pro_scratch_wp is not None else self.obs_wp
        base_final_obs_wp = self.pro_final_scratch_wp if self.pro_final_scratch_wp is not None else self.final_obs_wp

        launch_rl_decode(self.rl, act_5h_wp, base_obs_wp, stream=wp_stream)
        for _ in range(self.repeat):
            launch_frame_begin(self.sim, self.rl.keys_mask, tick_ms=self.tick_ms, stream=wp_stream)
            launch_substeps(self.sim, tick_ms=self.tick_ms, stream=wp_stream)
            launch_frame_end(self.sim, stream=wp_stream)
            launch_post_frame(self.rl, run_rl_follow=1, stream=wp_stream)
        launch_rl_decision_end(
            self.rl, self.lidar,
            base_obs_wp, base_final_obs_wp, self.rew_wp, self.done_wp, self.tail_wp,
            stream=wp_stream,
        )
        if self.fnd_sensors is not None:
            self.fnd_sensors.launch_decision_end(
                self.rl, base_obs_wp, self.obs_wp, self.final_obs_wp, stream=wp_stream,
            )
        launch_rl_auto_reset(self.rl, self.lidar, base_obs_wp, force_mode=0, stream=wp_stream)
        if self.fnd_sensors is not None:
            self.fnd_sensors.launch_masked_reset_obs(
                self.rl, base_obs_wp, self.obs_wp, stream=wp_stream,
            )

    def step_gpu(
        self,
        act_5h: torch.Tensor,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all B environments on GPU from a `(B, 5)` CUDA int64 tensor."""
        if act_5h.data_ptr() == self.act_5h_t.data_ptr():
            act_wp = self.act_5h_wp
        else:
            if act_5h.dtype != torch.int64 or not act_5h.is_contiguous():
                act_5h = act_5h.to(dtype=torch.int64, device=self.torch_device).contiguous()
            act_wp = wp.from_torch(act_5h, requires_grad=False)
        self.step_gpu_wp(act_wp, stream=stream)
        return self.obs_t, self.final_obs_t, self.rew_t, self.done_t

    # ---- CPU numpy VecEnv compatibility API (eval / warmup / parity tests) ----

    def reset(self, force_mode: int | None = None) -> np.ndarray:
        self.reset_gpu(force_mode=force_mode)
        if self.torch_device.type == "cuda":
            torch.cuda.current_stream(self.torch_device).synchronize()
        else:
            wp.synchronize()
        return self.obs_t.cpu().numpy().copy()

    def step(self, encoded_actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        heads_np = _decode_encoded_actions_np(encoded_actions)
        self.act_5h_t.copy_(torch.from_numpy(heads_np), non_blocking=False)
        self.step_gpu_wp(self.act_5h_wp)
        if self.torch_device.type == "cuda":
            torch.cuda.current_stream(self.torch_device).synchronize()
        else:
            wp.synchronize()
        return (
            self.obs_t.cpu().numpy().copy(),
            self.final_obs_t.cpu().numpy().copy(),
            self.tail_t.cpu().numpy().copy(),
        )

    def close(self) -> None:
        pass

    # ---- Snapshot / restore for clean CUDA Graph warmup isolation ----

    def _mutable_wp_arrays(self) -> list[wp.array]:
        """All mutable Warp arrays in sim + rl that evolve across steps."""
        arrays: list[wp.array] = []
        skip_prefixes = ("tpl_", "off_", "pra_")
        for obj in (self.sim, self.rl):
            for name, val in obj.__dict__.items():
                if name.startswith(skip_prefixes):
                    continue
                if isinstance(val, wp.array):
                    arrays.append(val)
        return arrays

    def snapshot_state(self) -> dict[str, Any]:
        wp.synchronize()
        snap = {
            "wp": [a.numpy().copy() for a in self._mutable_wp_arrays()],
            "obs": self.obs_t.clone(),
            "final_obs": self.final_obs_t.clone(),
            "rew": self.rew_t.clone(),
            "done": self.done_t.clone(),
            "tail": self.tail_t.clone(),
            "act": self.act_5h_t.clone(),
        }
        if self.pro_scratch_t is not None and self.pro_final_scratch_t is not None:
            snap["pro_scratch"] = self.pro_scratch_t.clone()
            snap["pro_final_scratch"] = self.pro_final_scratch_t.clone()
        return snap

    def restore_state(self, snap: dict[str, Any]) -> None:
        wp.synchronize()
        for dst, src_np in zip(self._mutable_wp_arrays(), snap["wp"]):
            wp.copy(dst, wp.array(src_np, dtype=dst.dtype, device=self.wp_device))
        self.obs_t.copy_(snap["obs"])
        self.final_obs_t.copy_(snap["final_obs"])
        self.rew_t.copy_(snap["rew"])
        self.done_t.copy_(snap["done"])
        self.tail_t.copy_(snap["tail"])
        self.act_5h_t.copy_(snap["act"])
        if self.pro_scratch_t is not None and "pro_scratch" in snap:
            self.pro_scratch_t.copy_(snap["pro_scratch"])
        if self.pro_final_scratch_t is not None and "pro_final_scratch" in snap:
            self.pro_final_scratch_t.copy_(snap["pro_final_scratch"])
        wp.synchronize()


# ---------------------------------------------------------------------------
# RolloutGraphRunner
# ---------------------------------------------------------------------------

class RolloutGraphRunner:
    """Zero-copy, zero-sync GPU rollout driver with CUDA Graph chunk capture.

    Parameters
    ----------
    env : WarpKartVecEnv
        GPU vectorized KartSim environment.
    policy : nn.Module
        PyTorch `Policy` on the same CUDA device. Its parameter/buffer addresses
        remain fixed across PPO updates (in-place Adam & `update_norm`), so the
        captured CUDA Graph automatically uses updated weights every round.
    T : int
        Rollout horizon (decisions per round per env, e.g. 256).
    gamma : float
        Discount factor for return-variance scaling and truncation bootstrap.
    graph_steps : int
        Number of rollout decisions `K` captured per CUDA Graph replay.
        `0` disables CUDA Graph capture and runs eager on the dedicated stream.
        When `K > 0`, `T % K == 0` is required.
    ret_var : float
        Initial running return variance (from state / checkpoint).
    ret_count : float
        Initial running return count (from state / checkpoint).
    """

    def __init__(
        self,
        env: WarpKartVecEnv,
        policy: torch.nn.Module,
        T: int,
        gamma: float,
        *,
        graph_steps: int = 32,
        ret_var: float = 1.0,
        ret_count: float = 1e-4,
    ):
        self.env = env
        self.policy = policy
        self.T = int(T)
        self.B = env.B
        self.D = env.obs_dim
        self.gamma = float(gamma)
        self.graph_steps = int(graph_steps)
        if self.graph_steps < 0:
            raise ValueError(f"graph_steps must be >= 0, got {graph_steps}")
        if self.graph_steps > 0 and self.T % self.graph_steps != 0:
            raise ValueError(f"rollout length T={self.T} must be divisible by graph_steps={self.graph_steps}")

        self.device = env.torch_device
        self.wp_device = env.wp_device

        # Dedicated CUDA stream for rollout & CUDA Graph capture/replay
        self.stream = torch.cuda.Stream(device=self.device)
        self.wp_stream = wp.stream_from_torch(self.stream)

        # Pre-allocated GPU rollout buffers (zero allocations during steady state)
        self.obs_buf = torch.empty((self.T, self.B, self.D), dtype=torch.float32, device=self.device)
        self.act_buf = torch.empty((self.T, self.B, 5), dtype=torch.int64, device=self.device)
        self.logp_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.rew_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.done_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.val_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.last_value = torch.empty((self.B,), dtype=torch.float32, device=self.device)

        # Fixed-address per-step scratch tensors (pre-bound to Warp before capture)
        self.cur_logp_t = torch.empty((self.B,), dtype=torch.float32, device=self.device)
        self.cur_val_t = torch.empty((self.B,), dtype=torch.float32, device=self.device)
        self.boot_val_t = torch.empty((self.B,), dtype=torch.float32, device=self.device)
        self.t_base_t = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Exact float64 return-variance state on GPU
        self.returns_acc_t = torch.zeros((self.B,), dtype=torch.float64, device=self.device)
        self.ret_var_t = torch.tensor([float(ret_var)], dtype=torch.float64, device=self.device)
        self.ret_count_t = torch.tensor([float(ret_count)], dtype=torch.float64, device=self.device)

        # Single round-end pinned D2H buffer (11 float64 = 88 bytes once per round)
        self.stats_gpu_t = torch.zeros((11,), dtype=torch.float64, device=self.device)
        self.stats_pin_t = torch.empty((11,), dtype=torch.float64, pin_memory=True)

        # Persistent zero-copy Warp views (created ONCE before capture!)
        self.obs_buf_wp = wp.from_torch(self.obs_buf, requires_grad=False)
        self.act_buf_wp = wp.from_torch(self.act_buf, requires_grad=False)
        self.logp_buf_wp = wp.from_torch(self.logp_buf, requires_grad=False)
        self.rew_buf_wp = wp.from_torch(self.rew_buf, requires_grad=False)
        self.done_buf_wp = wp.from_torch(self.done_buf, requires_grad=False)
        self.val_buf_wp = wp.from_torch(self.val_buf, requires_grad=False)
        self.cur_logp_wp = wp.from_torch(self.cur_logp_t, requires_grad=False)
        self.cur_val_wp = wp.from_torch(self.cur_val_t, requires_grad=False)
        self.boot_val_wp = wp.from_torch(self.boot_val_t, requires_grad=False)
        self.t_base_wp = wp.from_torch(self.t_base_t, requires_grad=False)
        self.returns_acc_wp = wp.from_torch(self.returns_acc_t, requires_grad=False)
        self.ret_var_wp = wp.from_torch(self.ret_var_t, requires_grad=False)
        self.ret_count_wp = wp.from_torch(self.ret_count_t, requires_grad=False)
        self.stats_gpu_wp = wp.from_torch(self.stats_gpu_t, requires_grad=False)

        # CUDA timing events (zero-sync wall-free GPU timing)
        self.ev_rollout_start = torch.cuda.Event(enable_timing=True)
        self.ev_rollout_end = torch.cuda.Event(enable_timing=True)

        self.graph: torch.cuda.CUDAGraph | None = None
        if self.graph_steps > 0:
            self._capture_chunk_graph()

    def set_return_stats(self, ret_var: float, ret_count: float, reset_acc: bool = False) -> None:
        """Update GPU return-variance tensors (e.g. on init/resume/ROLLBACK)."""
        with torch.cuda.stream(self.stream):
            self.ret_var_t.fill_(float(ret_var))
            self.ret_count_t.fill_(float(ret_count))
            if reset_acc:
                self.returns_acc_t.zero_()

    def _run_chunk_ops(self, k_steps: int) -> None:
        """Issue `k_steps` rollout steps on `self.stream` using only pre-bound buffers."""
        env = self.env
        wp_stream = self.wp_stream
        wp_dev = self.wp_device
        B = self.B
        gamma_f64 = float(self.gamma)
        gamma_f32 = float(self.gamma)

        with torch.no_grad():
            for k in range(k_steps):
                act, logp, val = self.policy.act(env.obs_t)
                env.act_5h_t.copy_(act)
                self.cur_logp_t.copy_(logp)
                self.cur_val_t.copy_(val)

                wp.launch(
                    rollout_store_pre_step_kernel,
                    dim=B,
                    block_dim=128,
                    inputs=[
                        self.t_base_wp, k,
                        env.obs_wp, env.act_5h_wp, self.cur_logp_wp, self.cur_val_wp,
                        self.obs_buf_wp, self.act_buf_wp, self.logp_buf_wp, self.val_buf_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )

                env.step_gpu_wp(env.act_5h_wp, stream=wp_stream)

                # Unconditional critic eval on final_obs avoids host branch on `done == 2`
                boot_val = self.policy.value(env.final_obs_t)
                self.boot_val_t.copy_(boot_val)

                wp.launch(
                    ret_var_update_f64_kernel,
                    dim=1,
                    block_dim=128,
                    inputs=[
                        B, gamma_f64, env.rew_wp,
                        self.returns_acc_wp, self.ret_var_wp, self.ret_count_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )
                wp.launch(
                    rollout_store_post_step_kernel,
                    dim=B,
                    block_dim=128,
                    inputs=[
                        self.t_base_wp, k, gamma_f32,
                        env.rew_wp, env.done_wp, self.boot_val_wp,
                        self.returns_acc_wp, self.ret_var_wp,
                        self.rew_buf_wp, self.done_buf_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )

            wp.launch(
                advance_t_base_kernel,
                dim=1,
                block_dim=128,
                inputs=[self.t_base_wp, k_steps, self.T],
                device=wp_dev,
                stream=wp_stream,
            )

    def _capture_chunk_graph(self) -> None:
        """Warmup & capture `K` rollout steps into a reusable `torch.cuda.CUDAGraph`.

        Snapshots and restores environment, RL, RNG, and return-variance state so
        capture warmup leaves the training state untouched.
        """
        K = self.graph_steps
        # Snapshot sim + RL + runner return state before warmup
        snap = self.env.snapshot_state()
        ret_acc_snap = self.returns_acc_t.clone()
        ret_var_snap = self.ret_var_t.clone()
        ret_cnt_snap = self.ret_count_t.clone()
        torch_rng_snap = torch.cuda.get_rng_state(self.device)

        # Ensure env has valid initial state for warmup if not yet reset
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            # Warmup 2 chunks so PyTorch cuBLAS/allocator & Warp modules are fully initialized
            for _ in range(2):
                self.t_base_t.zero_()
                self._run_chunk_ops(K)
        self.stream.synchronize()

        # Restore clean state before capture
        self.env.restore_state(snap)
        self.returns_acc_t.copy_(ret_acc_snap)
        self.ret_var_t.copy_(ret_var_snap)
        self.ret_count_t.copy_(ret_cnt_snap)
        self.t_base_t.zero_()
        torch.cuda.set_rng_state(torch_rng_snap, self.device)
        torch.cuda.synchronize(self.device)

        # Capture the K-step chunk into a CUDA Graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream):
            self._run_chunk_ops(K)
        self.stream.synchronize()

        # Restore again so post-capture state matches pre-capture identically
        self.env.restore_state(snap)
        self.returns_acc_t.copy_(ret_acc_snap)
        self.ret_var_t.copy_(ret_var_snap)
        self.ret_count_t.copy_(ret_cnt_snap)
        self.t_base_t.zero_()
        torch.cuda.set_rng_state(torch_rng_snap, self.device)
        torch.cuda.synchronize(self.device)
        self.graph = g

    def run_round_async(self) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        """Execute a full `T`-decision rollout on GPU with ZERO host syncs and ZERO PCIe traffic.

        Returns `(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value)`
        all resident in VRAM and ordered for immediate consumption on the default CUDA stream.
        """
        default_stream = torch.cuda.current_stream(self.device)
        # Ensure rollout waits for previous round's PPO weight updates on default stream
        self.stream.wait_stream(default_stream)

        with torch.cuda.stream(self.stream):
            self.ev_rollout_start.record(self.stream)
            wp.launch(
                zero_rl_stats_kernel,
                dim=1,
                block_dim=128,
                inputs=[
                    self.env.rl.stat_ep_count,
                    self.env.rl.stat_outcomes,
                    self.env.rl.stat_ep_m_sum,
                    self.env.rl.stat_ep_s_sum,
                    self.t_base_wp,
                ],
                device=self.wp_device,
                stream=self.wp_stream,
            )
            if self.graph is not None:
                n_chunks = self.T // self.graph_steps
                for _ in range(n_chunks):
                    self.graph.replay()
            else:
                self._run_chunk_ops(self.T)

            with torch.no_grad():
                self.last_value.copy_(self.policy.value(self.env.obs_t))

            # Pack 11 round-end scalars into GPU scratch & queue single 88-byte pinned D2H
            wp.launch(
                pack_round_stats_kernel,
                dim=1,
                block_dim=128,
                inputs=[
                    self.env.rl.stat_ep_count,
                    self.env.rl.stat_outcomes,
                    self.env.rl.stat_ep_m_sum,
                    self.env.rl.stat_ep_s_sum,
                    self.ret_var_wp,
                    self.ret_count_wp,
                    self.stats_gpu_wp,
                ],
                device=self.wp_device,
                stream=self.wp_stream,
            )
            self.stats_pin_t.copy_(self.stats_gpu_t, non_blocking=True)
            self.ev_rollout_end.record(self.stream)

        # Default stream waits on rollout stream (GPU-side event wait, 0 CPU sync)
        default_stream.wait_stream(self.stream)
        return (
            self.obs_buf, self.act_buf, self.logp_buf,
            self.rew_buf, self.done_buf, self.val_buf, self.last_value,
        )

    def read_round_stats_after_sync(self) -> dict[str, Any]:
        """Read the 88-byte pinned round summary (call AFTER stream synchronize)."""
        arr = self.stats_pin_t.numpy()
        ep_count = int(round(float(arr[0])))
        outcomes = np.array([int(round(float(arr[1 + i]))) for i in range(6)], dtype=np.int64)
        ep_m_sum = float(arr[7])
        ep_s_sum = float(arr[8])
        ret_var = float(arr[9])
        ret_count = float(arr[10])
        sim_s = float(self.ev_rollout_start.elapsed_time(self.ev_rollout_end)) / 1000.0
        return {
            "ep_count": ep_count,
            "outcomes": outcomes,
            "ep_m_sum": ep_m_sum,
            "ep_s_sum": ep_s_sum,
            "ret_var": ret_var,
            "ret_count": ret_count,
            "sim_s": sim_s,
        }


class ProRolloutGraphRunner:
    """Zero-copy, zero-sync GPU rollout driver for `ProPolicy` (137-dim + 16x53 window + Twin-Gamma).

    Captures `K` consecutive `(policy.act(obs, win) -> Warp step -> Twin-Gamma done==2 bootstrap ->
    branchless window roll/reset -> float64 return-variance scaling -> rollout buffer write)` steps
    into a single `torch.cuda.CUDAGraph` on a dedicated CUDA stream.
    """

    def __init__(
        self,
        env: WarpKartVecEnv,
        policy: torch.nn.Module,
        T: int,
        gamma_long: float,
        dyn_indices: list[int] | tuple[int, ...],
        *,
        window: int = 16,
        graph_steps: int = 32,
        ret_var: float = 1.0,
        ret_count: float = 1e-4,
    ):
        self.env = env
        self.policy = policy
        self.T = int(T)
        self.B = env.B
        self.D = env.obs_dim
        self.W = int(window)
        self.dyn_dim = len(dyn_indices)
        self.gamma_long = float(gamma_long)
        self.graph_steps = int(graph_steps)
        if self.graph_steps < 0:
            raise ValueError(f"graph_steps must be >= 0, got {graph_steps}")
        if self.graph_steps > 0 and self.T % self.graph_steps != 0:
            raise ValueError(f"rollout length T={self.T} must be divisible by graph_steps={self.graph_steps}")

        self.device = env.torch_device
        if self.device.type != "cuda":
            raise ValueError("ProRolloutGraphRunner requires a CUDA WarpKartVecEnv")
        self.wp_device = env.wp_device

        self.stream = torch.cuda.Stream(device=self.device)
        self.wp_stream = wp.stream_from_torch(self.stream)

        self.dyn_idx = torch.tensor(list(dyn_indices), dtype=torch.long, device=self.device)
        self.win_t = torch.zeros((self.B, self.W, self.dyn_dim), dtype=torch.float32, device=self.device)
        init_dyn = env.obs_t.index_select(-1, self.dyn_idx)
        self.win_t.copy_(init_dyn.unsqueeze(1).expand(self.B, self.W, self.dyn_dim))

        # Pre-allocated GPU rollout buffers (win_buf stored in fp16 matching train_pro.py)
        self.obs_buf = torch.empty((self.T, self.B, self.D), dtype=torch.float32, device=self.device)
        self.win_buf = torch.empty((self.T, self.B, self.W, self.dyn_dim), dtype=torch.float16, device=self.device)
        self.act_buf = torch.empty((self.T, self.B, 5), dtype=torch.int64, device=self.device)
        self.logp_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.rew_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.done_buf = torch.empty((self.T, self.B), dtype=torch.float32, device=self.device)
        self.val_buf = torch.empty((self.T, self.B, 2), dtype=torch.float32, device=self.device)
        self.trunc_boot_buf = torch.zeros((self.T, self.B, 2), dtype=torch.float32, device=self.device)
        self.last_value = torch.empty((self.B, 2), dtype=torch.float32, device=self.device)

        # Fixed-address per-step scratch tensors
        self.cur_logp_t = torch.empty((self.B,), dtype=torch.float32, device=self.device)
        self.cur_val_t = torch.empty((self.B, 2), dtype=torch.float32, device=self.device)
        self.boot_val_t = torch.empty((self.B, 2), dtype=torch.float32, device=self.device)
        self.t_base_t = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Exact float64 return-variance state on GPU (discounting at gamma_long)
        self.returns_acc_t = torch.zeros((self.B,), dtype=torch.float64, device=self.device)
        self.ret_var_t = torch.tensor([float(ret_var)], dtype=torch.float64, device=self.device)
        self.ret_count_t = torch.tensor([float(ret_count)], dtype=torch.float64, device=self.device)

        # Single round-end pinned D2H buffer (11 float64 = 88 bytes once per round)
        self.stats_gpu_t = torch.zeros((11,), dtype=torch.float64, device=self.device)
        self.stats_pin_t = torch.empty((11,), dtype=torch.float64, pin_memory=True)

        # Persistent zero-copy Warp views (created ONCE before capture)
        self.win_wp = wp.from_torch(self.win_t, requires_grad=False)
        self.obs_buf_wp = wp.from_torch(self.obs_buf, requires_grad=False)
        self.win_buf_wp = wp.from_torch(self.win_buf, requires_grad=False, dtype=wp.float16)
        self.act_buf_wp = wp.from_torch(self.act_buf, requires_grad=False)
        self.logp_buf_wp = wp.from_torch(self.logp_buf, requires_grad=False)
        self.rew_buf_wp = wp.from_torch(self.rew_buf, requires_grad=False)
        self.done_buf_wp = wp.from_torch(self.done_buf, requires_grad=False)
        self.val_buf_wp = wp.from_torch(self.val_buf, requires_grad=False)
        self.trunc_boot_buf_wp = wp.from_torch(self.trunc_boot_buf, requires_grad=False)
        self.cur_logp_wp = wp.from_torch(self.cur_logp_t, requires_grad=False)
        self.cur_val_wp = wp.from_torch(self.cur_val_t, requires_grad=False)
        self.boot_val_wp = wp.from_torch(self.boot_val_t, requires_grad=False)
        self.t_base_wp = wp.from_torch(self.t_base_t, requires_grad=False)
        self.returns_acc_wp = wp.from_torch(self.returns_acc_t, requires_grad=False)
        self.ret_var_wp = wp.from_torch(self.ret_var_t, requires_grad=False)
        self.ret_count_wp = wp.from_torch(self.ret_count_t, requires_grad=False)
        self.stats_gpu_wp = wp.from_torch(self.stats_gpu_t, requires_grad=False)

        self.ev_rollout_start = torch.cuda.Event(enable_timing=True)
        self.ev_rollout_end = torch.cuda.Event(enable_timing=True)

        self.graph: torch.cuda.CUDAGraph | None = None
        if self.graph_steps > 0:
            self._capture_chunk_graph()

    def set_return_stats(self, ret_var: float, ret_count: float, reset_acc: bool = False) -> None:
        with torch.cuda.stream(self.stream):
            self.ret_var_t.fill_(float(ret_var))
            self.ret_count_t.fill_(float(ret_count))
            if reset_acc:
                self.returns_acc_t.zero_()

    def update_reward_weights(
        self,
        gauge_reward: float,
        time_penalty: float,
        kinetic_shaping: float,
        nitro_shaping: float,
    ) -> None:
        default_stream = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(default_stream)
        with torch.cuda.stream(self.stream):
            self.env.update_reward_weights(
                gauge_reward, time_penalty, kinetic_shaping, nitro_shaping, stream=self.wp_stream,
            )

    def _run_chunk_ops(self, k_steps: int) -> None:
        env = self.env
        wp_stream = self.wp_stream
        wp_dev = self.wp_device
        B = self.B
        gamma_f64 = float(self.gamma_long)

        with torch.no_grad():
            for k in range(k_steps):
                act, logp, val = self.policy.act(env.obs_t, self.win_t, deterministic=False)
                env.act_5h_t.copy_(act)
                self.cur_logp_t.copy_(logp)
                self.cur_val_t.copy_(val)

                wp.launch(
                    pro_rollout_store_pre_step_kernel,
                    dim=B,
                    block_dim=128,
                    inputs=[
                        self.t_base_wp, k, self.D, self.W, self.dyn_dim,
                        env.obs_wp, self.win_wp, env.act_5h_wp, self.cur_logp_wp, self.cur_val_wp,
                        self.obs_buf_wp, self.win_buf_wp, self.act_buf_wp, self.logp_buf_wp, self.val_buf_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )

                env.step_gpu_wp(env.act_5h_wp, stream=wp_stream)

                # Compute Twin-Gamma truncation bootstrap on pre-reset final_obs & pre-reset history
                f_dyn = env.final_obs_t.index_select(-1, self.dyn_idx)
                f_win = torch.cat([self.win_t[:, 1:, :], f_dyn.unsqueeze(1)], dim=1)
                boot_val = self.policy.value(env.final_obs_t, f_win)
                self.boot_val_t.copy_(boot_val)

                # Branchless causal window update from post-reset obs_t (0 host syncs)
                nxt_dyn = env.obs_t.index_select(-1, self.dyn_idx)
                rolled = torch.cat([self.win_t[:, 1:, :], nxt_dyn.unsqueeze(1)], dim=1)
                fresh = nxt_dyn.unsqueeze(1).expand_as(rolled)
                rst = (env.done_t != 0).view(-1, 1, 1)
                self.win_t.copy_(torch.where(rst, fresh, rolled))

                wp.launch(
                    ret_var_update_f64_kernel,
                    dim=1,
                    block_dim=128,
                    inputs=[
                        B, gamma_f64, env.rew_wp,
                        self.returns_acc_wp, self.ret_var_wp, self.ret_count_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )
                wp.launch(
                    pro_rollout_store_post_step_kernel,
                    dim=B,
                    block_dim=128,
                    inputs=[
                        self.t_base_wp, k,
                        env.rew_wp, env.done_wp, self.boot_val_wp,
                        self.returns_acc_wp, self.ret_var_wp,
                        self.rew_buf_wp, self.done_buf_wp, self.trunc_boot_buf_wp,
                    ],
                    device=wp_dev,
                    stream=wp_stream,
                )

            wp.launch(
                advance_t_base_kernel,
                dim=1,
                block_dim=128,
                inputs=[self.t_base_wp, k_steps, self.T],
                device=wp_dev,
                stream=wp_stream,
            )

    def _capture_chunk_graph(self) -> None:
        K = self.graph_steps
        snap = self.env.snapshot_state()
        win_snap = self.win_t.clone()
        ret_acc_snap = self.returns_acc_t.clone()
        ret_var_snap = self.ret_var_t.clone()
        ret_cnt_snap = self.ret_count_t.clone()
        torch_rng_snap = torch.cuda.get_rng_state(self.device)

        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.t_base_t.zero_()
                self._run_chunk_ops(K)
        self.stream.synchronize()

        self.env.restore_state(snap)
        self.win_t.copy_(win_snap)
        self.returns_acc_t.copy_(ret_acc_snap)
        self.ret_var_t.copy_(ret_var_snap)
        self.ret_count_t.copy_(ret_cnt_snap)
        self.t_base_t.zero_()
        torch.cuda.set_rng_state(torch_rng_snap, self.device)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream):
            self._run_chunk_ops(K)
        self.stream.synchronize()

        self.env.restore_state(snap)
        self.win_t.copy_(win_snap)
        self.returns_acc_t.copy_(ret_acc_snap)
        self.ret_var_t.copy_(ret_var_snap)
        self.ret_count_t.copy_(ret_cnt_snap)
        self.t_base_t.zero_()
        torch.cuda.set_rng_state(torch_rng_snap, self.device)
        torch.cuda.synchronize(self.device)
        self.graph = g

    def run_round_async(self) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        default_stream = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(default_stream)

        with torch.cuda.stream(self.stream):
            self.ev_rollout_start.record(self.stream)
            wp.launch(
                zero_rl_stats_kernel,
                dim=1,
                block_dim=128,
                inputs=[
                    self.env.rl.stat_ep_count,
                    self.env.rl.stat_outcomes,
                    self.env.rl.stat_ep_m_sum,
                    self.env.rl.stat_ep_s_sum,
                    self.t_base_wp,
                ],
                device=self.wp_device,
                stream=self.wp_stream,
            )
            if self.graph is not None:
                n_chunks = self.T // self.graph_steps
                for _ in range(n_chunks):
                    self.graph.replay()
            else:
                self._run_chunk_ops(self.T)

            with torch.no_grad():
                self.last_value.copy_(self.policy.value(self.env.obs_t, self.win_t))

            wp.launch(
                pack_round_stats_kernel,
                dim=1,
                block_dim=128,
                inputs=[
                    self.env.rl.stat_ep_count,
                    self.env.rl.stat_outcomes,
                    self.env.rl.stat_ep_m_sum,
                    self.env.rl.stat_ep_s_sum,
                    self.ret_var_wp,
                    self.ret_count_wp,
                    self.stats_gpu_wp,
                ],
                device=self.wp_device,
                stream=self.wp_stream,
            )
            self.stats_pin_t.copy_(self.stats_gpu_t, non_blocking=True)
            self.ev_rollout_end.record(self.stream)

        default_stream.wait_stream(self.stream)
        return (
            self.obs_buf, self.win_buf, self.act_buf, self.logp_buf,
            self.rew_buf, self.done_buf, self.val_buf, self.trunc_boot_buf, self.last_value,
        )

    def read_round_stats_after_sync(self) -> dict[str, Any]:
        arr = self.stats_pin_t.numpy()
        ep_count = int(round(float(arr[0])))
        outcomes = np.array([int(round(float(arr[1 + i]))) for i in range(6)], dtype=np.int64)
        ep_m_sum = float(arr[7])
        ep_s_sum = float(arr[8])
        ret_var = float(arr[9])
        ret_count = float(arr[10])
        sim_s = float(self.ev_rollout_start.elapsed_time(self.ev_rollout_end)) / 1000.0
        return {
            "ep_count": ep_count,
            "outcomes": outcomes,
            "ep_m_sum": ep_m_sum,
            "ep_s_sum": ep_s_sum,
            "ret_var": ret_var,
            "ret_count": ret_count,
            "sim_s": sim_s,
        }

