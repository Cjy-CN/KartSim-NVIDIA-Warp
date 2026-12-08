"""Shared dual-engine parity harness comparing GPU Warp against Node `behavioral-oracle.mjs`."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

WEBCLONE_DIR = Path(__file__).resolve().parents[2]
if str(WEBCLONE_DIR) not in sys.path:
    sys.path.insert(0, str(WEBCLONE_DIR))

BENCH_DIR = WEBCLONE_DIR / "bench"
CLIENT_DIR = WEBCLONE_DIR / "KartSim-src" / "client"

from warp_env.asset_cache import load_or_export_assets
from warp_env.kernels_input_frame import launch_frame_begin, launch_frame_end
from warp_env.kernels_obstacles_rail import prepare_obstacle_templates
from warp_env.kernels_rl import (
    WarpRlState,
    launch_post_frame,
    launch_rl_auto_reset,
    launch_rl_decision_end,
    launch_rl_decode,
    rl_obs_reset_kernel,
    rl_write_obs_masked_kernel,
)
from warp_env.kernels_substep import launch_substeps
from warp_env.lidar import WarpRayGridLidar
from warp_env.spatial import WarpScene
from warp_env.state import (
    F_CHARGER_ACTIVE,
    F_CHARGER_ENABLED,
    F_INSTANT_ACCEL_ACTIVE,
    I_CHARGER_EXPIRY_MS,
    I_CURRENT_UPDATE_MS,
    I_DUAL_STATE,
    I_MOTION_MODE,
    I_PHYSICS_STATE,
    I_STATE_REM_MS,
    N_CACHED_DISPLAY_KMH,
    N_CHARGER_DUR_SCALE,
    N_COMMITTED_GAUGE,
    N_DUAL_READY_REM_MS,
    N_INSTANT_GAUGE,
    N_PENDING_GAUGE,
    RouteGpuData,
    WarpSimState,
)
from warp_env.vec_env import WarpKartVecEnv


def ensure_oracle_bundle() -> Path:
    src = BENCH_DIR / "behavioral-oracle.ts"
    dst = CLIENT_DIR / "behavioral-oracle.ts"
    out = CLIENT_DIR / "behavioral-oracle.mjs"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
    if not out.exists() or out.stat().st_mtime < dst.stat().st_mtime:
        res = subprocess.run(
            ["node", "esbuild-bench.mjs", "behavioral-oracle.ts", "behavioral-oracle.mjs"],
            cwd=CLIENT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed to bundle behavioral-oracle.mjs:\n{res.stdout}\n{res.stderr}")
    return out


def run_node_oracle_batch(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """Run a batch of scenarios through authoritative Node.js `behavioral-oracle.mjs`."""
    ensure_oracle_bundle()
    with tempfile.TemporaryDirectory(prefix="kart-oracle-") as tmp:
        in_path = Path(tmp) / "scenarios.json"
        out_path = Path(tmp) / "results.json"
        in_path.write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")
        res = subprocess.run(
            ["node", "behavioral-oracle.mjs", str(in_path), str(out_path)],
            cwd=CLIENT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"behavioral-oracle.mjs failed (code={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        data = json.loads(out_path.read_text(encoding="utf-8"))
        return data["results"]


def _basis_from_forward_up(fwd_in: list[float], up_in: list[float] | None = None):
    """Exact match of client resetFromRouteFrame basis construction."""
    f = np.array(fwd_in, dtype=np.float32)
    flen = float(np.linalg.norm(f))
    if flen < 1e-6:
        f = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        f = (f / np.float32(flen)).astype(np.float32)
    if up_in is None:
        u = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        u = np.array(up_in, dtype=np.float32)
        ulen = float(np.linalg.norm(u))
        u = (u / np.float32(ulen)).astype(np.float32) if ulen > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # Client: right = normalize(cross(forward, up)) or (up x forward)?
    # Check orientation-math: in right-handed KartSim route basis, right = normalize(forward x up) or (up x forward)?
    # From kernels_rl.py:_reset_vehicle_basis_from_forward: r = normalize(vec3(f.z, 0, -f.x)), u = normalize(cross(r, f))
    r = np.cross(u, f).astype(np.float32)
    # Wait: cross([0,1,0], [fx,0,fz]) = [fz, 0, -fx]! Matches (f.z, 0, -f.x) identically!
    rlen = float(np.linalg.norm(r))
    if rlen < 1e-6:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r = (r / np.float32(rlen)).astype(np.float32)
    u2 = np.cross(f, r).astype(np.float32)
    # Wait: cross([fx,0,fz], [fz,0,-fx]) = [0, fx^2+fz^2, 0] = [0, +1, 0]!
    u2len = float(np.linalg.norm(u2))
    u2 = (u2 / np.float32(u2len)).astype(np.float32) if u2len > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return r, f, u2


def _set_wp_vec3(arr: wp.array, idx: int, vals: list[float] | np.ndarray) -> None:
    host = arr.numpy()
    host[idx] = np.array(vals, dtype=np.float32)
    wp.copy(arr, wp.array(host, dtype=wp.vec3, device=arr.device))


def _set_wp_scalar(arr: wp.array, idx: int, val: Any) -> None:
    host = arr.numpy()
    host[idx] = val
    wp.copy(arr, wp.array(host, dtype=arr.dtype, device=arr.device))


def _set_wp_2d(arr: wp.array, r: int, c: int, val: Any) -> None:
    host = arr.numpy()
    host[r, c] = val
    wp.copy(arr, wp.array(host, dtype=arr.dtype, device=arr.device))


def _apply_practice_pose_warp(sim: WarpSimState, rl: WarpRlState, sec: int, pose: dict[str, Any]) -> None:
    """Place env 0 at exact practice pose matching `KartEnv.resetAt(sec, pose)`."""
    dev = sim.device
    # Start from practice template via auto_reset(force_mode=3), then overwrite exact pose & route
    p = np.array(pose["position"], dtype=np.float32)
    r, f, u = _basis_from_forward_up(pose["forward"], pose.get("up"))

    _set_wp_vec3(sim.pos, 0, p)
    _set_wp_vec3(sim.prev_pos, 0, p)
    _set_wp_vec3(sim.vel, 0, [0.0, 0.0, 0.0])
    _set_wp_vec3(sim.ang, 0, [0.0, 0.0, 0.0])
    _set_wp_vec3(sim.right, 0, r)
    _set_wp_vec3(sim.fwd, 0, f)
    _set_wp_vec3(sim.up, 0, u)
    wc_h = sim.wheel_comp.numpy()
    wc_h[:, 0] = 0.5
    wp.copy(sim.wheel_comp, wp.array(wc_h, dtype=wp.float32, device=dev))

    # Restore exact practice runtime numbers/i32/flags/speedSlots & clock (10000 + 5*16 = 10080)
    num_h = sim.num.numpy()
    num_h[:, 0] = sim.tpl_pra_num.numpy()
    wp.copy(sim.num, wp.array(num_h, dtype=wp.float32, device=dev))
    i32_h = sim.i32.numpy()
    i32_h[:, 0] = sim.tpl_pra_i32.numpy()
    i32_h[I_CURRENT_UPDATE_MS, 0] = 10080
    wp.copy(sim.i32, wp.array(i32_h, dtype=wp.int32, device=dev))
    flg_h = sim.flg.numpy()
    flg_h[:, 0] = sim.tpl_pra_flg.numpy()
    wp.copy(sim.flg, wp.array(flg_h, dtype=wp.int32, device=dev))
    ss_h = sim.speed_slots.numpy()
    ss_h[:, 0] = sim.pra_speed_slots.numpy()
    wp.copy(sim.speed_slots, wp.array(ss_h, dtype=wp.int32, device=dev))
    _set_wp_scalar(sim.nitro, 0, 0)
    _set_wp_scalar(sim.clock_now_ms, 0, 10080)
    _set_wp_scalar(sim.start_at_ms, 0, 10080 - 60000)

    # Reset route to section `sec`, lap 1 (matches warpRouteToSection + lap=1)
    last_len = float(sim.route.sec_length.numpy()[sim.route.last_section])
    _set_wp_scalar(sim.route_sec, 0, int(sec))
    _set_wp_scalar(sim.route_lap, 0, 1)
    _set_wp_scalar(sim.route_local_d, 0, 0.0)
    _set_wp_scalar(sim.route_comp_d, 0, -last_len)
    _set_wp_scalar(sim.route_dist, 0, -last_len)
    _set_wp_scalar(sim.last_lap, 0, 1)
    _set_wp_scalar(sim.last_lap_at_ms, 0, 10080)
    _set_wp_scalar(rl.rl_official, 0, 0)
    _set_wp_scalar(rl.rl_section, 0, int(sec))

    # Reset moving obstacles to practice template (10016) if present
    if sim.n_anim > 0:
        _set_wp_scalar(rl.reset_mask, 0, 1)
        _set_wp_scalar(rl.reset_is_official, 0, 0)
        wp.launch(
            rl_obs_reset_kernel,
            dim=sim.B,
            block_dim=128,
            inputs=[
                sim.n_anim, sim.n_nodes, sim.n_obs_tris,
                rl.reset_mask, rl.reset_is_official,
                sim.tpl_off_obs_node_mat, sim.tpl_off_obs_prs_anchor,
                sim.tpl_off_obs_prs_prev_cycle, sim.tpl_off_obs_prs_rev_half,
                sim.tpl_off_obs_paired, sim.tpl_off_obs_last_ms, sim.tpl_off_obs_reg_center,
                sim.tpl_off_obs_radius, sim.tpl_off_obs_has_prev, sim.tpl_off_obs_cur_mat,
                sim.tpl_off_obs_prev_center, sim.tpl_off_obs_cur_norm, sim.tpl_off_obs_cur_motion,
                sim.tpl_off_obs_active_cnt, sim.tpl_off_obs_active_anim,
                sim.tpl_off_obs_snap_mat, sim.tpl_off_obs_snap_inv,
                sim.tpl_off_obs_snap_norm, sim.tpl_off_obs_snap_motion,
                sim.tpl_pra_obs_node_mat, sim.tpl_pra_obs_prs_anchor,
                sim.tpl_pra_obs_prs_prev_cycle, sim.tpl_pra_obs_prs_rev_half,
                sim.obs_node_mat, sim.obs_prs_anchor, sim.obs_prs_prev_cycle, sim.obs_prs_rev_half,
                sim.obs_anim_paired, sim.obs_anim_last_ms, sim.obs_anim_reg_center, sim.obs_anim_radius,
                sim.obs_has_prev, sim.obs_cur_mat, sim.obs_prev_center, sim.obs_cur_norm, sim.obs_cur_motion,
                sim.obs_active_count, sim.obs_active_anim, sim.obs_snap_mat, sim.obs_snap_inv_mat,
                sim.obs_snap_norm, sim.obs_snap_motion,
            ],
            device=dev,
        )


def apply_warp_overrides(sim: WarpSimState, rl: WarpRlState, ov: dict[str, Any] | None) -> None:
    """Apply scenario `initialOverrides` to env 0 matching `behavioral-oracle.ts`."""
    if not ov:
        return
    if "posOffset" in ov:
        p = sim.pos.numpy()[0] + np.array(ov["posOffset"], dtype=np.float32)
        _set_wp_vec3(sim.pos, 0, p)
        _set_wp_vec3(sim.prev_pos, 0, p)
    if "pos" in ov:
        _set_wp_vec3(sim.pos, 0, ov["pos"])
        _set_wp_vec3(sim.prev_pos, 0, ov["pos"])
    if "vel" in ov:
        _set_wp_vec3(sim.vel, 0, ov["vel"])
    if "ang" in ov:
        _set_wp_vec3(sim.ang, 0, ov["ang"])
    if "committedGauge" in ov:
        _set_wp_2d(sim.num, N_COMMITTED_GAUGE, 0, np.float32(ov["committedGauge"]))
    if "instantGauge" in ov:
        _set_wp_2d(sim.num, N_INSTANT_GAUGE, 0, np.float32(ov["instantGauge"]))
    if "speedSlots" in ov:
        ss = sim.speed_slots.numpy()
        slots = ov["speedSlots"]
        cnt = 0
        for i in range(4):
            val = int(slots[i]) if i < len(slots) else -1
            ss[i, 0] = val
            if i < sim.tuning.speed_slot_count and val == 6:
                cnt += 1
        wp.copy(sim.speed_slots, wp.array(ss, dtype=wp.int32, device=sim.device))
        _set_wp_scalar(sim.nitro, 0, cnt)
    if "physicsState" in ov:
        _set_wp_2d(sim.i32, I_PHYSICS_STATE, 0, int(ov["physicsState"]))
    if "stateRemainingMs" in ov:
        _set_wp_2d(sim.i32, I_STATE_REM_MS, 0, int(ov["stateRemainingMs"]))
    if "dualBoosterState" in ov:
        _set_wp_2d(sim.i32, I_DUAL_STATE, 0, int(ov["dualBoosterState"]))
    if "dualReadyRemainingMs" in ov:
        _set_wp_2d(sim.num, N_DUAL_READY_REM_MS, 0, np.float32(ov["dualReadyRemainingMs"]))
    if "chargerEnabled" in ov:
        _set_wp_2d(sim.flg, F_CHARGER_ENABLED, 0, 1 if ov["chargerEnabled"] else 0)
    if "chargerActive" in ov:
        _set_wp_2d(sim.flg, F_CHARGER_ACTIVE, 0, 1 if ov["chargerActive"] else 0)
    if "chargerExpiryMs" in ov:
        _set_wp_2d(sim.i32, I_CHARGER_EXPIRY_MS, 0, int(ov["chargerExpiryMs"]))
    if "chargerDurationScale" in ov:
        _set_wp_2d(sim.num, N_CHARGER_DUR_SCALE, 0, np.float32(ov["chargerDurationScale"]))
    if "cachedDisplaySpeedKmh" in ov:
        _set_wp_2d(sim.num, N_CACHED_DISPLAY_KMH, 0, np.float32(ov["cachedDisplaySpeedKmh"]))
    if "section" in ov:
        sec = int(ov["section"])
        last_len = float(sim.route.sec_length.numpy()[sim.route.last_section])
        _set_wp_scalar(sim.route_sec, 0, sec)
        _set_wp_scalar(sim.route_local_d, 0, 0.0)
        _set_wp_scalar(sim.route_comp_d, 0, -last_len)
        _set_wp_scalar(sim.route_dist, 0, -last_len)
        _set_wp_scalar(rl.rl_section, 0, sec)
    if "lap" in ov:
        _set_wp_scalar(sim.route_lap, 0, int(ov["lap"]))
        _set_wp_scalar(sim.last_lap, 0, int(ov["lap"]))


def _reanchor_rl_after_overrides(env: WarpKartVecEnv) -> None:
    """Re-sync RL episode tracking scalars and obs0 after custom pose/override injection."""
    sim, rl, rt = env.sim, env.rl, env.route
    wp.synchronize()
    sec = int(sim.route_sec.numpy()[0])
    lap = int(sim.route_lap.numpy()[0])
    rdist = float(sim.route_dist.numpy()[0])
    pos = sim.pos.numpy()[0]

    # Compute local potential on host matching _local_potential
    gi_c = rt.gate_in_c.numpy()[sec]
    gi_n = rt.gate_in_n.numpy()[sec]
    go_c = rt.gate_out_c.numpy()[sec]
    go_n = rt.gate_out_n.numpy()[sec]
    d_in = float(np.dot(pos - gi_c, gi_n))
    d_out = float(np.dot(pos - go_c, go_n))
    denom = max(d_in - d_out, 1e-3)
    frac = max(-0.5, min(1.5, d_in / denom))
    metres = float(rt.branch_metres.numpy()[sec]) if rl.cfg.equal_branches else float(rt.chord.numpy()[sec])
    pot0 = frac * metres

    gmax = max(float(sim.tuning.drift_max_gauge), 1.0)
    num0 = sim.num.numpy()[:, 0]
    i32_0 = sim.i32.numpy()[:, 0]
    flg0 = sim.flg.numpy()[:, 0]
    bg = min(1.0, min(gmax, float(num0[N_COMMITTED_GAUGE]) + float(num0[N_PENDING_GAUGE])) / gmax)
    ex = 1 if int(flg0[F_INSTANT_ACCEL_ACTIVE]) != 0 else 0

    _set_wp_scalar(rl.rl_section, 0, sec)
    _set_wp_scalar(rl.rl_base, 0, 0.0)
    _set_wp_scalar(rl.rl_steps, 0, 0)
    _set_wp_scalar(rl.rl_outcome, 0, 0)
    _set_wp_scalar(rl.rl_race_ms, 0, 0)
    _set_wp_scalar(rl.rl_wall, 0, 0)
    _set_wp_scalar(rl.rl_ended, 0, 0)
    _set_wp_scalar(rl.rl_missing_ground, 0, 0)
    _set_wp_scalar(rl.rl_shortcut_bonus, 0, 0.0)
    _set_wp_scalar(rl.rl_rescues_seen, 0, int(sim.rescues.numpy()[0]))
    _set_wp_scalar(rl.rl_rescues, 0, 0)
    _set_wp_scalar(rl.rl_rescue_grace, 0, 0)
    _set_wp_scalar(rl.rl_creep_step, 0, 0)
    _set_wp_scalar(rl.rl_creep_progress, 0, 0.0)
    _set_wp_scalar(rl.rl_gauge, 0, np.float32(bg))
    _set_wp_scalar(rl.rl_boosters, 0, int(sim.nitro.numpy()[0]))
    _set_wp_scalar(rl.rl_mini_boost_act, 0, 1 if int(i32_0[I_PHYSICS_STATE]) == 2 else 0)
    _set_wp_scalar(rl.rl_exceeding, 0, ex)
    _set_wp_scalar(rl.exc_active, 0, ex)
    _set_wp_scalar(rl.exc_win, 0, 0)
    _set_wp_scalar(rl.exc_cd, 0, 0)
    _set_wp_scalar(rl.rl_potential, 0, np.float32(pot0))
    _set_wp_scalar(rl.rl_start, 0, np.float32(pot0))
    _set_wp_scalar(rl.rl_best, 0, np.float32(pot0))
    _set_wp_scalar(rl.rl_best_step, 0, 0)
    _set_wp_scalar(rl.rl_progress, 0, 0.0)
    _set_wp_scalar(rl.rl_last_route_dist, 0, np.float32(rdist))
    _set_wp_scalar(rl.rl_best_dist, 0, np.float32(rdist))
    _set_wp_scalar(rl.rl_guard_lap, 0, lap)
    now_ms = int(sim.clock_now_ms.numpy()[0])
    start_ms = int(sim.start_at_ms.numpy()[0])
    _set_wp_scalar(rl.rl_last_race_ms, 0, now_ms - start_ms)

    # Recompute obs0 using lidar + rl_write_obs_masked_kernel
    _set_wp_scalar(rl.reset_mask, 0, 1)
    env.lidar.launch_ground_probe(sim.B, sim.pos, sim.below_frac, sim.ground_y, rl.reset_mask, use_mask=1)
    env.lidar.launch_lidar(sim.B, sim.pos, sim.fwd, sim.right, sim.ground_y, env.obs_wp, rl.reset_mask, use_mask=1)
    wp.launch(
        rl_write_obs_masked_kernel,
        dim=sim.B,
        block_dim=128,
        inputs=[
            rl.cfg, sim.tuning, rl.reset_mask,
            sim.pos, sim.vel, sim.ang, sim.right, sim.fwd, sim.ground_y,
            sim.num, sim.i32, sim.flg, sim.state_drifting, sim.drift_time, sim.drift_dir,
            sim.nitro, sim.boost_time, sim.clock_now_ms, sim.start_at_ms,
            sim.route_sec, sim.route_lap, sim.route_local_d,
            rl.rl_section, rl.rl_official, rl.rl_wall,
            rl.rl_prev_steer, rl.rl_prev_accel, rl.rl_prev_drift, rl.rl_prev_boost, rl.rl_prev_exceed,
            rl.rl_speed_kmh,
            rt.next_sec, rt.shortcut_pref, rt.gate_in_c, rt.gate_out_c, rt.gate_out_n,
            rt.jump_hint, rt.finish_reg, rt.finish_fin,
            sim.held_mask, sim.repress_cd,
            env.obs_wp,
        ],
        device=sim.device,
    )
    wp.synchronize()


def _snap_warp_physics(sim: WarpSimState, tick: int, record_obstacles: bool) -> dict[str, Any]:
    wp.synchronize()
    nums = sim.unpack_runtime_numbers_cpu(0)
    flgs = sim.flg.numpy()[:34, 0].astype(int).tolist()
    i32_0 = sim.i32.numpy()[:, 0]
    num0 = sim.num.numpy()[:, 0]
    done_map = {0: "", 1: "finished", 2: "fell", 3: "stuck"}
    gmax = max(float(sim.tuning.drift_max_gauge), 1.0)
    bgauge = min(gmax, float(num0[N_COMMITTED_GAUGE]) + float(num0[N_PENDING_GAUGE])) / gmax
    sc_cnt = int(sim.tuning.speed_slot_count)
    out: dict[str, Any] = {
        "tick": tick,
        "now": int(sim.clock_now_ms.numpy()[0]),
        "raceMs": int(sim.race_ms.numpy()[0]),
        "rescues": int(sim.rescues.numpy()[0]),
        "done": done_map.get(int(sim.done_code.numpy()[0]), ""),
        "pos": sim.pos.numpy()[0].tolist(),
        "vel": sim.vel.numpy()[0].tolist(),
        "ang": sim.ang.numpy()[0].tolist(),
        "right": sim.right.numpy()[0].tolist(),
        "fwd": sim.fwd.numpy()[0].tolist(),
        "up": sim.up.numpy()[0].tolist(),
        "kmh": float(num0[N_CACHED_DISPLAY_KMH]),
        "grounded": int(sim.wheel_grounded.numpy()[0]),
        "wheelHits": sim.wheel_hit.numpy()[:, 0].astype(int).tolist(),
        "wheelComp": sim.wheel_comp.numpy()[:, 0].astype(float).tolist(),
        "surfaceCode": int(sim.wheel_surf_code.numpy()[0]),
        "roadFactor": float(sim.wheel_road_factor.numpy()[0]),
        "railId": int(sim.wheel_rail_id.numpy()[0]),
        "surfaceVel": sim.wheel_surf_vel.numpy()[0].tolist(),
        "physicsState": int(i32_0[I_PHYSICS_STATE]),
        "motionMode": int(i32_0[I_MOTION_MODE]),
        "dualBoosterState": int(i32_0[I_DUAL_STATE]),
        "stateRemainingMs": int(i32_0[I_STATE_REM_MS]),
        "speedSlots": sim.speed_slots.numpy()[:sc_cnt, 0].astype(int).tolist(),
        "nitro": int(sim.nitro.numpy()[0]),
        "boostGauge": float(bgauge),
        "boostTime": float(sim.boost_time.numpy()[0]),
        "drifting": int(sim.state_drifting.numpy()[0]),
        "driftTime": float(sim.drift_time.numpy()[0]),
        "driftDir": int(sim.drift_dir.numpy()[0]),
        "instantGauge": float(num0[N_INSTANT_GAUGE]),
        "instantActive": int(flgs[F_INSTANT_ACCEL_ACTIVE]),
        "animState": int(sim.anim_state.numpy()[0]),
        "route": {
            "section": int(sim.route_sec.numpy()[0]),
            "lap": int(sim.route_lap.numpy()[0]),
            "localDistance": float(sim.route_local_d.numpy()[0]),
            "completedDistance": float(sim.route_comp_d.numpy()[0]),
            "distance": float(sim.route_dist.numpy()[0]),
        },
        "numbers": nums.tolist(),
        "flags": flgs,
    }
    if record_obstacles and sim.n_anim > 0:
        m0 = sim.obs_node_mat.numpy()[0, 0]
        out["obstacles"] = {
            "activeCount": int(sim.obs_active_count.numpy()[0]),
            "anim0Pos": [float(m0[12]), float(m0[13]), float(m0[14])],
            "anim0Mat": [float(x) for x in m0],
        }
    return out


_ASSET_CACHE: dict[tuple, Any] = {}
_SCENE_CACHE: dict[tuple, tuple[WarpScene, RouteGpuData]] = {}


def _get_warp_scene(sc: dict[str, Any], parity: str = "fast"):
    key = (
        str(sc["track"]),
        int(sc.get("laps", 2)),
        int(sc.get("kartItemId", 0)),
        str(sc.get("kartBuild", "")),
        str(sc.get("speedVersion", "国服")),
        int(sc.get("speedGrade", 7)),
        bool(sc.get("booster", False)),
        bool(sc.get("shortcutWalls", False)),
        bool(sc.get("equalBranches", False)),
        str(sc.get("virtualWalls", "")),
        str(sc.get("dualBoost", "auto")),
    )
    if key not in _ASSET_CACHE:
        _ASSET_CACHE[key] = load_or_export_assets(
            key[0], laps=key[1], kart_item_id=key[2], kart_build=key[3],
            speed_version=key[4], speed_grade=key[5], booster=key[6],
            shortcut_walls=key[7], equal_branches=key[8], virtual_walls=key[9],
            dual_boost=key[10],
        )
    assets = _ASSET_CACHE[key]
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    skey = (key, parity, dev)
    if skey not in _SCENE_CACHE:
        scene = WarpScene(assets, device=dev, parity_mode=parity)
        route = RouteGpuData(assets, device=dev)
        _SCENE_CACHE[skey] = (scene, route)
    return assets, _SCENE_CACHE[skey][0], _SCENE_CACHE[skey][1]


def run_warp_scenario(sc: dict[str, Any], parity: str = "fast") -> dict[str, Any]:
    """Execute one scenario on GPU/CPU Warp matching `behavioral-oracle.ts`."""
    wp.init()
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    assets, scene, route = _get_warp_scene(sc, parity=parity)

    if sc["mode"] == "physics":
        sim = WarpSimState(1, scene, route, assets, device=dev)
        if sim.n_anim > 0:
            prepare_obstacle_templates(sim, tick_ms=16)
        lidar = WarpRayGridLidar(scene)
        rl = WarpRlState(sim, {"repeat": 1, "max_steps": 10000, "official_prob": 1.0, "laps": int(sc.get("laps", 2))})
        obs_wp = wp.zeros((1, 82), dtype=wp.float32, device=dev)

        if sc.get("startType") == "practice":
            launch_rl_auto_reset(rl, lidar, obs_wp, force_mode=3)
            sec = int(sc.get("startSection", 0))
            pose = sc.get("pose")
            if pose is None:
                fo = assets.arrays["frame_offsets"][sec]
                pose = {
                    "position": assets.arrays["frame_pos"][fo].tolist(),
                    "forward": assets.arrays["frame_fwd"][fo].tolist(),
                    "up": assets.arrays["frame_up"][fo].tolist(),
                }
            _apply_practice_pose_warp(sim, rl, sec, pose)
        else:
            launch_rl_auto_reset(rl, lidar, obs_wp, force_mode=2)

        apply_warp_overrides(sim, rl, sc.get("initialOverrides"))
        _set_wp_scalar(sim.active_in_decision, 0, 1)

        record_every = max(1, int(sc.get("recordEvery", 1)))
        rec_obs = bool(sc.get("recordObstacles", False))
        frames = [_snap_warp_physics(sim, 0, rec_obs)]
        keys_wp = wp.zeros(1, dtype=wp.int32, device=dev)
        keys_list: list[int] = sc.get("keys", [])
        for i, mask in enumerate(keys_list):
            _set_wp_scalar(keys_wp, 0, int(mask))
            _set_wp_scalar(sim.active_in_decision, 0, 1)
            launch_frame_begin(sim, keys_wp, tick_ms=16)
            launch_substeps(sim, tick_ms=16)
            launch_frame_end(sim)
            launch_post_frame(rl, run_rl_follow=0)
            tick = i + 1
            if tick % record_every == 0 or tick == len(keys_list):
                frames.append(_snap_warp_physics(sim, tick, rec_obs))
        return {"mode": "physics", "track": sc["track"], "frames": frames}

    elif sc["mode"] == "rl":
        opts = sc.get("rlOptions", {})
        env = WarpKartVecEnv(
            sc["track"],
            num_envs=1,
            seed=int(opts.get("seed", 1)),
            mode="train",
            repeat=int(opts.get("repeat", 2)),
            max_steps=int(opts.get("maxSteps", 1000)),
            official_prob=float(opts.get("officialProb", 1.0)),
            laps=int(sc.get("laps", 2)),
            gauge_reward=float(opts.get("gaugeReward", 0.0)),
            flying_start=bool(opts.get("flyingStart", False)),
            wall_penalty=float(opts.get("wallPenalty", 0.4)),
            start_section=int(opts.get("startSection", -1)),
            kart=int(sc.get("kartItemId", 0)),
            kart_build=str(sc.get("kartBuild", "")),
            finish_aware=opts.get("finishAware", True),
            finish_drift_guard=opts.get("finishDriftGuard", True),
            local_wall_penalty=float(opts.get("localWallPenalty", 0.0)),
            local_section_start=int(opts.get("localSectionStart", -1)),
            local_section_end=int(opts.get("localSectionEnd", -1)),
            equal_branch_progress=bool(sc.get("equalBranches", False)),
            wall_speed_penalty=float(opts.get("wallSpeedPenalty", 0.0)),
            mini_boost_reward=float(opts.get("miniBoostReward", 0.0)),
            low_speed_exceed_reward=float(opts.get("lowSpeedExceedReward", 0.0)),
            reverse_start=bool(opts.get("reverseStart", False)),
            shortcut_reward=float(opts.get("shortcutReward", 0.0)),
            shortcut_penalty=float(opts.get("shortcutPenalty", 0.0)),
            shortcut_practice=float(opts.get("shortcutPractice", 0.0)),
            shortcut_walls=bool(sc.get("shortcutWalls", False)),
            race_booster=bool(sc.get("booster", False)),
            race_speed=int(sc.get("speedGrade", 7)),
            race_version=str(sc.get("speedVersion", "国服")),
            ksv_reference=str(opts.get("ksvReference", "")),
            ksv_time_reward=float(opts.get("ksvTimeReward", 0.0)),
            ksv_route_reward=float(opts.get("ksvRouteReward", 0.0)),
            virtual_wall_file=str(sc.get("virtualWalls", "")),
            parity=parity,
            device=dev,
            assets=assets,
        )
        if sc.get("startType") == "practice" and sc.get("pose"):
            env.reset_gpu(force_mode=2)
            _apply_practice_pose_warp(env.sim, env.rl, int(sc.get("startSection", 0)), sc["pose"])
            apply_warp_overrides(env.sim, env.rl, sc.get("initialOverrides"))
            _reanchor_rl_after_overrides(env)
        else:
            env.reset_gpu(force_mode=2)
            if sc.get("initialOverrides"):
                apply_warp_overrides(env.sim, env.rl, sc.get("initialOverrides"))
                _reanchor_rl_after_overrides(env)
            if env.torch_device.type == "cuda":
                torch.cuda.synchronize()

        obs0 = env.obs_t[0].cpu().numpy().tolist()
        steps_out = []
        actions = sc.get("actions", [])
        auto_reset = sc.get("autoReset", True)
        for i, a in enumerate(actions):
            act_t = torch.tensor([a], dtype=torch.int64, device=env.torch_device)
            # Run decode + repeat frames + decision_end (defer auto_reset if autoReset=False)
            env.act_5h_t.copy_(act_t)
            launch_rl_decode(env.rl, env.act_5h_wp, env.obs_wp)
            for _ in range(env.repeat):
                launch_frame_begin(env.sim, env.rl.keys_mask, tick_ms=16)
                launch_substeps(env.sim, tick_ms=16)
                launch_frame_end(env.sim)
                launch_post_frame(env.rl, run_rl_follow=1)
            launch_rl_decision_end(
                env.rl, env.lidar,
                env.obs_wp, env.final_obs_wp, env.rew_wp, env.done_wp, env.tail_wp,
            )
            wp.synchronize()
            tail = env.tail_t[0].cpu().numpy()
            done = int(round(float(tail[1])))
            final_obs = (env.final_obs_t[0] if done != 0 else env.obs_t[0]).cpu().numpy().tolist()
            num0 = env.sim.num.numpy()[:, 0]
            i32_0 = env.sim.i32.numpy()[:, 0]
            gmax = max(float(env.sim.tuning.drift_max_gauge), 1.0)
            bgauge = min(gmax, float(num0[N_COMMITTED_GAUGE]) + float(num0[N_PENDING_GAUGE])) / gmax
            entry: dict[str, Any] = {
                "step": i + 1,
                "reward": float(tail[0]),
                "done": done,
                "outcome": int(round(float(tail[2]))),
                "progress": float(tail[3]),
                "steps": int(round(float(tail[4]))),
                "raceMs": int(round(float(tail[5]))),
                "rescues": int(env.sim.rescues.numpy()[0]),
                "wall": int(env.rl.rl_wall.numpy()[0]),
                "pos": env.sim.pos.numpy()[0].tolist(),
                "vel": env.sim.vel.numpy()[0].tolist(),
                "kmh": float(num0[N_CACHED_DISPLAY_KMH]),
                "physicsState": int(i32_0[I_PHYSICS_STATE]),
                "nitro": int(env.sim.nitro.numpy()[0]),
                "boostGauge": float(bgauge),
                "instantGauge": float(num0[N_INSTANT_GAUGE]),
                "section": int(env.sim.route_sec.numpy()[0]),
                "lap": int(env.sim.route_lap.numpy()[0]),
                "finalObs": final_obs,
            }
            if done and auto_reset:
                launch_rl_auto_reset(env.rl, env.lidar, env.obs_wp, force_mode=2)
                wp.synchronize()
                entry["obsAfterReset"] = env.obs_t[0].cpu().numpy().tolist()
            steps_out.append(entry)
            if done and not auto_reset:
                break
        return {"mode": "rl", "track": sc["track"], "obs0": obs0, "steps": steps_out}
    else:
        raise ValueError(f"Unknown mode: {sc['mode']}")


def compare_physics_traces(
    node_res: dict[str, Any],
    warp_res: dict[str, Any],
    *,
    pos_tol: float = 1e-2,
    vel_tol: float = 5e-2,
    kmh_tol: float = 0.2,
    gauge_tol: float = 2e-3,
    check_exact_ints: bool = True,
) -> dict[str, Any]:
    """Compare Node vs Warp physics frame traces and return rich summary metrics."""
    nf = node_res["frames"]
    wf = warp_res["frames"]
    assert len(nf) == len(wf), f"Frame count mismatch: node={len(nf)} warp={len(wf)}"
    max_pos = 0.0
    max_vel = 0.0
    max_kmh = 0.0
    max_gauge = 0.0
    first_err = None

    for a, b in zip(nf, wf):
        dp = float(np.linalg.norm(np.array(a["pos"]) - np.array(b["pos"])))
        dv = float(np.linalg.norm(np.array(a["vel"]) - np.array(b["vel"])))
        dk = abs(float(a["kmh"]) - float(b["kmh"]))
        dg = abs(float(a["boostGauge"]) - float(b["boostGauge"]))
        max_pos = max(max_pos, dp)
        max_vel = max(max_vel, dv)
        max_kmh = max(max_kmh, dk)
        max_gauge = max(max_gauge, dg)

        if first_err is None:
            if dp > pos_tol or dv > vel_tol or dk > kmh_tol or dg > gauge_tol:
                first_err = (
                    f"tick={a['tick']}: dp={dp:.5f}m (tol={pos_tol}) dv={dv:.5f} (tol={vel_tol}) "
                    f"dkmh={dk:.4f} (tol={kmh_tol}) dgauge={dg:.5f} (tol={gauge_tol})\n"
                    f"  node pos={a['pos']} vel={a['vel']} kmh={a['kmh']} ps={a['physicsState']} mm={a['motionMode']} "
                    f"surf={a['surfaceCode']} rf={a['roadFactor']} gr={a['grounded']} wh={a['wheelHits']}\n"
                    f"  warp pos={b['pos']} vel={b['vel']} kmh={b['kmh']} ps={b['physicsState']} mm={b['motionMode']} "
                    f"surf={b['surfaceCode']} rf={b['roadFactor']} gr={b['grounded']} wh={b['wheelHits']}"
                )
            elif check_exact_ints:
                for key in ("physicsState", "motionMode", "dualBoosterState", "nitro", "drifting", "rescues", "done", "animState"):
                    if a[key] != b[key]:
                        first_err = (
                            f"tick={a['tick']} int field `{key}` mismatch: node={a[key]} vs warp={b[key]} "
                            f"(node kmh={a['kmh']:.2f} ps={a['physicsState']} stateRem={a['stateRemainingMs']} "
                            f"gauge={a['boostGauge']:.4f} slots={a['speedSlots']} | "
                            f"warp kmh={b['kmh']:.2f} ps={b['physicsState']} stateRem={b['stateRemainingMs']} "
                            f"gauge={b['boostGauge']:.4f} slots={b['speedSlots']})"
                        )
                        break

    return {
        "ok": first_err is None,
        "frames": len(nf),
        "max_pos_m": max_pos,
        "max_vel_ms": max_vel,
        "max_kmh": max_kmh,
        "max_gauge": max_gauge,
        "first_err": first_err,
    }


def compare_rl_traces(
    node_res: dict[str, Any],
    warp_res: dict[str, Any],
    *,
    obs_tol: float = 2e-2,
    rew_tol: float = 2e-2,
    pos_tol: float = 5e-2,
) -> dict[str, Any]:
    """Compare Node vs Warp RL decision traces (obs0, obs, rewards, done, outcome, progress)."""
    max_obs = float(np.max(np.abs(np.array(node_res["obs0"]) - np.array(warp_res["obs0"]))))
    first_err = None
    if max_obs > obs_tol:
        diff = np.abs(np.array(node_res["obs0"]) - np.array(warp_res["obs0"]))
        bad_idx = int(np.argmax(diff))
        first_err = (
            f"obs0 mismatch at idx={bad_idx}: node={node_res['obs0'][bad_idx]:.6f} "
            f"warp={warp_res['obs0'][bad_idx]:.6f} (diff={diff[bad_idx]:.6f} > {obs_tol})"
        )

    ns = node_res["steps"]
    ws = warp_res["steps"]
    if len(ns) != len(ws) and first_err is None:
        first_err = f"Step count mismatch: node={len(ns)} warp={len(ws)}"

    max_rew = 0.0
    max_pos = 0.0
    for a, b in zip(ns, ws):
        dr = abs(float(a["reward"]) - float(b["reward"]))
        dp = float(np.linalg.norm(np.array(a["pos"]) - np.array(b["pos"])))
        obs_diff = np.abs(np.array(a["finalObs"]) - np.array(b["finalObs"]))
        do = float(np.max(obs_diff))
        max_rew = max(max_rew, dr)
        max_pos = max(max_pos, dp)
        max_obs = max(max_obs, do)
        if first_err is None:
            if a["done"] != b["done"] or a["outcome"] != b["outcome"] or a["rescues"] != b["rescues"]:
                first_err = (
                    f"step={a['step']} status mismatch: "
                    f"node(done={a['done']},out={a['outcome']},resc={a['rescues']},prog={a['progress']:.2f},sec={a['section']},lap={a['lap']}) vs "
                    f"warp(done={b['done']},out={b['outcome']},resc={b['rescues']},prog={b['progress']:.2f},sec={b['section']},lap={b['lap']})"
                )
            elif dr > rew_tol or dp > pos_tol or do > obs_tol:
                bad_i = int(np.argmax(obs_diff))
                first_err = (
                    f"step={a['step']}: drew={dr:.5f} (node={a['reward']:.5f}, warp={b['reward']:.5f}) "
                    f"dpos={dp:.5f} dobs={do:.5f} (idx={bad_i}: node={a['finalObs'][bad_i]:.5f} warp={b['finalObs'][bad_i]:.5f})"
                )
    return {
        "ok": first_err is None,
        "steps": len(ns),
        "max_obs": max_obs,
        "max_rew": max_rew,
        "max_pos_m": max_pos,
        "first_err": first_err,
    }
