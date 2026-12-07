"""Symmetrical CUDA-Graph-safe native multimodal sensors (`foundation_obs_v1`, 9464 floats) in NVIDIA Warp.

Matches `webclone/bench/foundation-sensors.ts` and `webclone/rl/foundation_model.py` bit-for-bit:
  - 0..63    (64):   Native 64-dim dynamics (car33 + pro20 + 4-wheel comp + 4-wheel hit + gauges + nitro budget)
  - 64..85   (22):   11-ray RayGrid boundary LiDAR (distance / 80, cliff drop {0,1})
  - 86..87   (2):    Finish context (last_lap, remaining_km)
  - 88..119  (32):   Wheel-contact 32-channel surface semantics
  - 120..122 (3):    Fork context (dist_to_fork / 100, saved_metres / 100, fork_known)
  - 123..206 (84):   Unit-standardized 84-dim post-build, post-tier, post-flying-pet `VehicleTuning`
  - 207      (1):    `veh_present` = 1.0
  - 208..463 (256):  16 metric main-route lookahead gates x 16 floats (12 continuous + 3 flags + 1 valid)
  - 464..655 (192):  12 alternate fork-branch gates x 16 floats
  - 656..727 (72):   6 nearest dynamic moving obstacles x 12 floats (rel_pos3, rel_vel3, half_ext3, age1, vel_known1, valid1)
  - 728..9463(8736): Dual-layer 24x13 BEV (Layer 0 connected support deck + Layer 1 cross-gap/drop landing surface) x 14 packed floats
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .kernels_obstacles_rail import _obs_tri_center, obs_transform_point
from .kernels_rl import RlConfig, WarpRlState, _finish_context
from .spatial import WarpScene, query_static_ray, query_static_ray_strict
from .state import (
    I_PHYSICS_STATE,
    I_STATE_REM_MS,
    N_COMMITTED_GAUGE,
    N_PENDING_GAUGE,
    RouteGpuData,
    VehicleTuning,
    WarpSimState,
)

FOUNDATION_NATIVE_OBS_DIM = 9464

NATIVE_OFF_DYN = wp.constant(0)
NATIVE_OFF_LIDAR = wp.constant(64)
NATIVE_OFF_FINISH = wp.constant(86)
NATIVE_OFF_WHEEL_SURF = wp.constant(88)
NATIVE_OFF_FORK_CTX = wp.constant(120)
NATIVE_OFF_VEH_PHYS = wp.constant(123)
NATIVE_OFF_VEH_PRESENT = wp.constant(207)
NATIVE_OFF_MAIN_ROUTE = wp.constant(208)
NATIVE_OFF_ALT_ROUTE = wp.constant(464)
NATIVE_OFF_OBSTACLES = wp.constant(656)
NATIVE_OFF_BEV = wp.constant(728)

BEV_ROWS = wp.constant(24)
BEV_COLS = wp.constant(13)
BEV_CELLS = wp.constant(312)
BEV_PACKED_STRIDE = wp.constant(14)
BEV_LAYER1_OFF = wp.constant(728 + 312 * 14)
BEV_X_START_M = wp.constant(-4.0)
BEV_X_STEP_M = wp.constant(2.5)
BEV_Z_STEP_M = wp.constant(2.0)
BEV_Z_CENTER_COL = wp.constant(6)

MAIN_GATE_TARGETS_NP = np.array(
    [4, 8, 13, 19, 26, 34, 44, 56, 70, 86, 104, 125, 148, 174, 204, 240],
    dtype=np.float32,
)

# Exact 84-field order matching `rl/foundation_model.py:VEHICLE_TUNING_84_FIELDS`
_VEH_TUNING_84_SPEC: tuple[tuple[str, str], ...] = (
    # CORE_64
    ("mass", "raw"),
    ("forward_accel", "raw"),
    ("backward_accel", "raw"),
    ("start_forward_accel_speed", "raw"),
    ("air_friction", "raw"),
    ("drag_factor", "raw"),
    ("grip_brake", "raw"),
    ("slip_brake", "raw"),
    ("max_steer_deg", "deg"),
    ("steer_constraint", "raw"),
    ("front_grip_factor", "raw"),
    ("rear_grip_factor", "raw"),
    ("steer_lean_factor", "raw"),
    ("drift_lean_factor", "raw"),
    ("wheel_position", "raw"),
    ("motorcycle_type", "bool"),
    ("raw_half_width", "raw"),
    ("raw_half_length", "raw"),
    ("raw_height", "raw"),
    ("scale_x", "raw"),
    ("scale_y", "raw"),
    ("suspension_spring", "raw"),
    ("suspension_pos_damp", "raw"),
    ("suspension_neg_damp", "raw"),
    ("drift_trig_factor", "raw"),
    ("drift_trig_time", "raw"),
    ("drift_slip_factor", "raw"),
    ("drift_escape_force", "raw"),
    ("corner_draw_factor", "raw"),
    ("drift_max_gauge", "raw"),
    ("drift_preserve_pct", "preserve"),
    ("drift_gauge_factor", "raw"),
    ("charge_boost_by_speed", "raw"),
    ("charge_boost_by_speed_added", "raw"),
    ("auto_charge_low_speed", "raw"),
    ("drift_gauge_reset", "bool"),
    ("normal_booster_time", "ms"),
    ("start_booster_time_speed", "ms"),
    ("boost_accel_factor", "raw"),
    ("trans_accel_factor", "raw"),
    ("drift_boost_mul_accel", "raw"),
    ("drift_boost_tick", "ms"),
    ("use_transform_booster", "bool"),
    ("transform_time", "ms"),
    ("is_transform_auto_charge", "bool"),
    ("dual_booster_enabled", "bool"),
    ("dual_tick_min", "pct100"),
    ("dual_tick_max", "pct100"),
    ("dual_mul_accel", "raw"),
    ("dual_trans_low_speed", "raw"),
    ("speed_slot_count", "raw"),
    ("charger_enabled", "bool"),
    ("charger_use_count", "raw"),
    ("charger_use_time", "ms"),
    ("inst_accel_factor", "raw"),
    ("inst_accel_cooldown_ms", "ms"),
    ("inst_accel_gauge_length", "raw"),
    ("inst_accel_min_usable", "raw"),
    ("charge_inst_by_boost", "raw"),
    ("charge_inst_by_grip", "raw"),
    ("charge_inst_by_wall", "raw"),
    ("wall_coll_cooldown_ms", "ms"),
    ("wall_coll_min_vel_loss", "raw"),
    ("wall_coll_max_vel_loss", "raw"),
    # EXTRA_20
    ("wall_coll_min_vel_bound", "raw"),
    ("charge_inst_by_boost_added", "raw"),
    ("charge_inst_by_wall_added", "raw"),
    ("inst_accel_min_vel_bound", "raw"),
    ("inst_accel_min_vel_loss", "raw"),
    ("team_booster_time", "ms"),
    ("speed_slot_capacity", "raw"),
    ("clip_ms_0", "clip"),
    ("clip_ms_1", "clip"),
    ("clip_ms_2", "clip"),
    ("clip_ms_3", "clip"),
    ("clip_ms_4", "clip"),
    ("clip_ms_5", "clip"),
    ("clip_ms_6", "clip"),
    ("team_booster", "bool"),
    ("team_booster_direct", "bool"),
    ("dual_boost_auto", "bool"),
    ("dual_boost_auto_arm", "bool"),
    ("dual_boost_assist", "bool"),
    ("grip_race_mode", "bool"),
)


def extract_veh_phys_84_np(tuning: VehicleTuning) -> np.ndarray:
    """Convert `VehicleTuning` into an 84-dim unit-standardized float32 numpy array."""
    out = np.zeros(84, dtype=np.float32)
    for idx, (name, kind) in enumerate(_VEH_TUNING_84_SPEC):
        raw = float(getattr(tuning, name))
        if kind == "bool":
            val = 1.0 if raw > 0.5 else 0.0
        elif kind == "clip":
            val = 0.0 if raw < 0.0 else (raw / 1000.0)
        elif kind == "ms":
            val = raw / 1000.0
        elif kind == "deg":
            val = raw * (math.pi / 180.0)
        elif kind == "pct100":
            val = raw / 100.0
        elif kind == "preserve":
            val = (raw / 100.0) if raw > 1.5 else raw
        else:
            val = raw
        out[idx] = np.float32(val)
    return out


@wp.func
def _write_cmd_params4(
    obs_out: wp.array2d(dtype=float),
    e: int,
    offset: int,
    ck: int,
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    qx: float,
    qy: float,
    qz: float,
    fx: float,
    fz: float,
    rx: float,
    rz: float,
):
    if ck == 1:
        obs_out[e, offset + 0] = p0 / 100000.0
        obs_out[e, offset + 1] = 0.0
        obs_out[e, offset + 2] = 0.0
        obs_out[e, offset + 3] = 0.0
    elif ck == 2:
        obs_out[e, offset + 0] = p0 / 50.0
        obs_out[e, offset + 1] = p1 / 50.0
        obs_out[e, offset + 2] = 0.0
        obs_out[e, offset + 3] = 0.0
    elif ck == 3:
        obs_out[e, offset + 0] = (p0 * fx + p2 * fz) / 50.0
        obs_out[e, offset + 1] = (p0 * rx + p2 * rz) / 50.0
        obs_out[e, offset + 2] = p1 / 50.0
        obs_out[e, offset + 3] = 0.0
    elif ck == 4 or ck == 5:
        dx = p1 - qx
        dz = p3 - qz
        obs_out[e, offset + 0] = p0 / 50.0
        obs_out[e, offset + 1] = wp.clamp((dx * fx + dz * fz) / 50.0, -4.0, 4.0)
        obs_out[e, offset + 2] = wp.clamp((dx * rx + dz * rz) / 50.0, -4.0, 4.0)
        obs_out[e, offset + 3] = wp.clamp((p2 - qy) / 30.0, -2.0, 2.0) if ck == 4 else 0.0
    else:
        obs_out[e, offset + 0] = 0.0
        obs_out[e, offset + 1] = 0.0
        obs_out[e, offset + 2] = 0.0
        obs_out[e, offset + 3] = 0.0


@wp.func
def _write_gate_16(
    obs_out: wp.array2d(dtype=float),
    e: int,
    offset: int,
    sec: int,
    fwd_arc_m: float,
    rem_finish_m: float,
    px: float,
    py: float,
    pz: float,
    fx: float,
    fz: float,
    rx: float,
    rz: float,
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    gate_w_left: wp.array(dtype=float),
    gate_w_right: wp.array(dtype=float),
    gate_bank: wp.array(dtype=float),
    gate_curv: wp.array(dtype=float),
    gate_is_rail: wp.array(dtype=float),
    jump_hint: wp.array(dtype=float),
    sec_out_deg: wp.array(dtype=int),
):
    gc = gate_out_c[sec]
    gn = gate_out_n[sec]
    dx = gc[0] - px
    dz = gc[2] - pz
    obs_out[e, offset + 0] = wp.clamp((dx * fx + dz * fz) / 100.0, -4.0, 4.0)
    obs_out[e, offset + 1] = wp.clamp((dx * rx + dz * rz) / 100.0, -4.0, 4.0)
    obs_out[e, offset + 2] = wp.clamp((gc[1] - py) / 30.0, -2.0, 2.0)
    obs_out[e, offset + 3] = gn[0] * fx + gn[2] * fz
    obs_out[e, offset + 4] = gn[0] * rx + gn[2] * rz
    obs_out[e, offset + 5] = gn[1]
    obs_out[e, offset + 6] = gate_w_left[sec] / 25.0
    obs_out[e, offset + 7] = gate_w_right[sec] / 25.0
    obs_out[e, offset + 8] = gate_bank[sec]
    obs_out[e, offset + 9] = gate_curv[sec]
    obs_out[e, offset + 10] = wp.clamp(fwd_arc_m / 250.0, 0.0, 2.0)
    obs_out[e, offset + 11] = wp.clamp(rem_finish_m / 1000.0, 0.0, 10.0)
    obs_out[e, offset + 12] = gate_is_rail[sec]
    obs_out[e, offset + 13] = jump_hint[sec]
    obs_out[e, offset + 14] = 1.0 if sec_out_deg[sec] >= 2 else 0.0
    obs_out[e, offset + 15] = 1.0


@wp.func
def _query_static_ray_bev(
    strict_mode: int,
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    origin: wp.vec3,
    movement: wp.vec3,
    include_walls: int,
) -> wp.vec2:
    res = query_static_ray(
        strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        origin, movement, include_walls,
    )
    if strict_mode == 0 and include_walls == 0 and not (res[0] <= 1.0):
        res = query_static_ray_strict(
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            origin, movement, include_walls,
        )
    return res


@wp.func
def _write_bev_hit_cell(
    obs_out: wp.array2d(dtype=float),
    e: int,
    off: int,
    tri: int,
    qx: float,
    hit_y: float,
    qz: float,
    kart_y: float,
    fx: float,
    fz: float,
    rx: float,
    rz: float,
    clearance_blocked: int,
    reach_known: int,
    reach_score: float,
    tri_normals: wp.array(dtype=wp.vec3),
    tri_aux: wp.array(dtype=wp.vec3),
    tri_surface_code: wp.array(dtype=int),
    tri_road_factor: wp.array(dtype=float),
    tri_road_cmd_kind: wp.array(dtype=int),
    tri_road_cmd_params: wp.array2d(dtype=float),
    tri_rail_id: wp.array(dtype=int),
):
    tn = tri_normals[tri]
    ta = tri_aux[tri]
    sc = tri_surface_code[tri] & 7
    rf = tri_road_factor[tri]
    ck = tri_road_cmd_kind[tri]

    obs_out[e, off + 0] = wp.clamp((hit_y - kart_y) / 10.0, -3.0, 3.0)
    obs_out[e, off + 1] = tn[0] * fx + tn[2] * fz
    obs_out[e, off + 2] = tn[0] * rx + tn[2] * rz
    obs_out[e, off + 3] = tn[1]
    obs_out[e, off + 4] = ta[0] * fx + ta[2] * fz
    obs_out[e, off + 5] = ta[0] * rx + ta[2] * rz
    obs_out[e, off + 6] = ta[1]
    obs_out[e, off + 7] = rf - 1.0
    _write_cmd_params4(
        obs_out, e, off + 8, ck,
        tri_road_cmd_params[tri, 0], tri_road_cmd_params[tri, 1],
        tri_road_cmd_params[tri, 2], tri_road_cmd_params[tri, 3],
        qx, hit_y, qz, fx, fz, rx, rz,
    )
    obs_out[e, off + 12] = reach_score
    rail_bit = 1 if tri_rail_id[tri] != 0 else 0
    # status bits: rail(1) | query_known(2) | face_valid(4) | clearance_blocked(8) | reach_known(16)
    status = rail_bit | 2 | 4 | (8 if clearance_blocked != 0 else 0) | (16 if reach_known != 0 else 0)
    obs_out[e, off + 13] = float(sc + 8 * ck + 64 * status)


@wp.kernel
def foundation_non_bev_kernel(
    cfg: RlConfig,
    tuning: VehicleTuning,
    use_mask: int,
    reset_mask: wp.array(dtype=int),
    pro_obs_in: wp.array2d(dtype=float),
    veh_phys_84: wp.array(dtype=float),
    main_gate_targets: wp.array(dtype=float),
    # Kart physics & wheel state
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_grounded: wp.array(dtype=int),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_rail_id: wp.array(dtype=int),
    wheel_cmd_kind: wp.array(dtype=int),
    wheel_cmd_params: wp.array2d(dtype=float),
    # Route & static gate geometry
    rl_section: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_in_n: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    chord: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    jump_hint: wp.array(dtype=float),
    sec_pref_next: wp.array(dtype=int),
    sec_alt_next: wp.array(dtype=int),
    sec_out_deg: wp.array(dtype=int),
    gate_is_rail: wp.array(dtype=float),
    gate_w_left: wp.array(dtype=float),
    gate_w_right: wp.array(dtype=float),
    gate_bank: wp.array(dtype=float),
    gate_curv: wp.array(dtype=float),
    # Dynamic moving obstacles
    num_anim: int,
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    obs_node_mat: wp.array3d(dtype=float),
    obs_cur_mat: wp.array3d(dtype=float),
    obs_anim_last_ms: wp.array2d(dtype=int),
    obs_anim_reg_center: wp.array2d(dtype=wp.vec3),
    obs_has_prev: wp.array2d(dtype=int),
    obs_cur_motion: wp.array2d(dtype=wp.vec3),
    top6_idx: wp.array2d(dtype=int),
    top6_d2: wp.array2d(dtype=float),
    obs_out: wp.array2d(dtype=float),
):
    e = wp.tid()
    if use_mask != 0 and reset_mask[e] == 0:
        return

    for d in range(NATIVE_OFF_BEV):
        obs_out[e, d] = 0.0

    p = pos[e]
    v = vel[e]
    fv = fwd[e]
    rv = right[e]
    fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
    if fh == 0.0:
        fh = 1.0
    fx = fv[0] / fh
    fz = fv[2] / fh
    rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
    if rh == 0.0:
        rh = 1.0
    rx = rv[0] / rh
    rz = rv[2] / rh

    # 1. Native 64-dim dynamics (0..63)
    for k in range(33):
        obs_out[e, NATIVE_OFF_DYN + k] = pro_obs_in[e, k]
    for k in range(20):
        obs_out[e, NATIVE_OFF_DYN + 33 + k] = pro_obs_in[e, 82 + k]
    for k in range(4):
        obs_out[e, NATIVE_OFF_DYN + 53 + k] = wp.clamp(wheel_comp[k, e], 0.0, 2.0)
        obs_out[e, NATIVE_OFF_DYN + 57 + k] = 1.0 if wheel_hit[k, e] != 0 else 0.0

    gmax = wp.max(1.0, tuning.drift_max_gauge)
    committed = num[N_COMMITTED_GAUGE, e]
    pending = num[N_PENDING_GAUGE, e]
    obs_out[e, NATIVE_OFF_DYN + 61] = wp.clamp(committed / gmax, 0.0, 1.5)
    obs_out[e, NATIVE_OFF_DYN + 62] = wp.clamp(pending / gmax, 0.0, 1.5)
    ps = i32[I_PHYSICS_STATE, e]
    nb_ms = float(tuning.normal_booster_time) if tuning.normal_booster_time > 0 else 3000.0
    if nb_ms < 1.0:
        nb_ms = 1.0
    act_boost_rem = (
        wp.clamp(float(i32[I_STATE_REM_MS, e]) / nb_ms, 0.0, 1.0)
        if (ps == 3 or ps == 4 or ps == 10)
        else 0.0
    )
    obs_out[e, NATIVE_OFF_DYN + 63] = (
        float(nitro[e]) + wp.min(1.0, wp.max(0.0, committed + pending) / gmax) + act_boost_rem
    ) / 4.0

    # 2. LiDAR (64..85) & Finish (86..87)
    for k in range(22):
        obs_out[e, NATIVE_OFF_LIDAR + k] = pro_obs_in[e, 58 + k]
    obs_out[e, NATIVE_OFF_FINISH + 0] = pro_obs_in[e, 80]
    obs_out[e, NATIVE_OFF_FINISH + 1] = pro_obs_in[e, 81]

    # 3. Wheel-contact 32-dim surface semantics (88..119)
    ws = NATIVE_OFF_WHEEL_SURF
    obs_out[e, ws + 27] = 1.0  # query_known = 1
    if wheel_grounded[e] != 0:
        wn = wheel_avg_norm[e]
        wa = wheel_aux[e]
        sc = wheel_surf_code[e]
        rf = wheel_road_factor[e]
        ck = wheel_cmd_kind[e]
        obs_out[e, ws + 0] = 0.0
        obs_out[e, ws + 1] = wn[0] * fx + wn[2] * fz
        obs_out[e, ws + 2] = wn[0] * rx + wn[2] * rz
        obs_out[e, ws + 3] = wn[1]
        obs_out[e, ws + 4] = wa[0] * fx + wa[2] * fz
        obs_out[e, ws + 5] = wa[0] * rx + wa[2] * rz
        obs_out[e, ws + 6] = wa[1]
        obs_out[e, ws + 7] = rf - 1.0
        _write_cmd_params4(
            obs_out, e, ws + 8, ck,
            wheel_cmd_params[e, 0], wheel_cmd_params[e, 1],
            wheel_cmd_params[e, 2], wheel_cmd_params[e, 3],
            p[0], p[1], p[2], fx, fz, rx, rz,
        )
        if sc >= 0 and sc < 8:
            obs_out[e, ws + 12 + sc] = 1.0
        if ck >= 0 and ck < 6:
            obs_out[e, ws + 20 + ck] = 1.0
        obs_out[e, ws + 26] = 1.0 if wheel_rail_id[e] != 0 else 0.0
        obs_out[e, ws + 28] = 1.0  # face_valid = 1
        obs_out[e, ws + 29] = 0.0
        obs_out[e, ws + 30] = 1.0  # reach_known = 1
        obs_out[e, ws + 31] = 1.0  # reach_score = 1

    # 4. Vehicle physics 84-dim + veh_present (123..207)
    for k in range(84):
        obs_out[e, NATIVE_OFF_VEH_PHYS + k] = veh_phys_84[k]
    obs_out[e, NATIVE_OFF_VEH_PRESENT] = 1.0

    # 5. Main Route 16 metric lookahead gates (208..463) + Fork Context (120..122) + Alt Route 12 gates (464..655)
    rsec = rl_section[e]
    cur_lap = route_lap[e]
    total_laps = cfg.laps
    fin_first = cfg.finish_first

    gic = gate_in_c[rsec]
    gin = gate_in_n[rsec]
    goc = gate_out_c[rsec]
    gon = gate_out_n[rsec]
    d_in = wp.max(0.0, (p[0] - gic[0]) * gin[0] + (p[1] - gic[1]) * gin[1] + (p[2] - gic[2]) * gin[2])
    d_out = wp.max(0.0, (goc[0] - p[0]) * gon[0] + (goc[1] - p[1]) * gon[1] + (goc[2] - p[2]) * gon[2])
    cur_chord = chord[rsec]
    local_chord_m = cur_chord * (d_in / (d_in + d_out)) if (d_in + d_out) > 1.0e-6 else 0.0
    rem_in_cur = wp.max(0.0, cur_chord - local_chord_m)

    cur_s = int(rsec)
    cur_walk_lap = int(cur_lap)
    acc_m = float(rem_in_cur)
    for g in range(16):
        target_m = main_gate_targets[g]
        guard = int(0)
        while acc_m < target_m and guard < 64:
            guard += 1
            nxt = sec_pref_next[cur_s]
            if nxt == cur_s:
                break
            if nxt == fin_first:
                cur_walk_lap += 1
            cur_s = nxt
            acc_m = acc_m + wp.max(0.5, chord[cur_s])
        rem_fc = _finish_context(
            cur_s, cur_walk_lap, sec_length[cur_s], total_laps, fin_first, finish_reg, finish_fin,
        )
        _write_gate_16(
            obs_out, e, NATIVE_OFF_MAIN_ROUTE + g * 16, cur_s, acc_m, wp.max(0.0, rem_fc[1]),
            p[0], p[1], p[2], fx, fz, rx, rz,
            gate_out_c, gate_out_n, gate_w_left, gate_w_right, gate_bank, gate_curv,
            gate_is_rail, jump_hint, sec_out_deg,
        )

    # Upcoming multi-exit fork within 180 m
    scan_s = int(rsec)
    scan_lap = int(cur_lap)
    scan_m = float(rem_in_cur)
    found_fork = int(-1)
    fork_lap = int(cur_lap)
    fork_dist_m = float(0.0)
    for _step in range(64):
        if scan_m > 180.0:
            break
        if sec_out_deg[scan_s] >= 2 and sec_alt_next[scan_s] >= 0:
            found_fork = scan_s
            fork_lap = scan_lap
            fork_dist_m = scan_m
            break
        nxt = sec_pref_next[scan_s]
        if nxt == scan_s:
            break
        if nxt == fin_first:
            scan_lap += 1
        scan_s = nxt
        scan_m = scan_m + wp.max(0.5, chord[scan_s])

    if found_fork >= 0:
        pref_b = sec_pref_next[found_fork]
        alt_b = sec_alt_next[found_fork]
        pref_lap = (fork_lap + 1) if pref_b == fin_first else fork_lap
        alt_lap = (fork_lap + 1) if alt_b == fin_first else fork_lap
        rem_pref = wp.max(
            0.0,
            _finish_context(pref_b, pref_lap, 0.0, total_laps, fin_first, finish_reg, finish_fin)[1],
        )
        rem_alt = wp.max(
            0.0,
            _finish_context(alt_b, alt_lap, 0.0, total_laps, fin_first, finish_reg, finish_fin)[1],
        )
        obs_out[e, NATIVE_OFF_FORK_CTX + 0] = wp.clamp(fork_dist_m / 100.0, -0.5, 2.0)
        obs_out[e, NATIVE_OFF_FORK_CTX + 1] = wp.clamp((rem_alt - rem_pref) / 100.0, -2.0, 2.0)
        obs_out[e, NATIVE_OFF_FORK_CTX + 2] = 1.0

        alt_s = int(alt_b)
        alt_walk_lap = int(alt_lap)
        alt_arc = float(fork_dist_m + wp.max(0.5, chord[alt_s]))
        for g in range(12):
            rem_alt_g = wp.max(
                0.0,
                _finish_context(alt_s, alt_walk_lap, sec_length[alt_s], total_laps, fin_first, finish_reg, finish_fin)[1],
            )
            _write_gate_16(
                obs_out, e, NATIVE_OFF_ALT_ROUTE + g * 16, alt_s, alt_arc, rem_alt_g,
                p[0], p[1], p[2], fx, fz, rx, rz,
                gate_out_c, gate_out_n, gate_w_left, gate_w_right, gate_bank, gate_curv,
                gate_is_rail, jump_hint, sec_out_deg,
            )
            nxt = sec_pref_next[alt_s]
            if nxt == alt_s:
                break
            if nxt == fin_first:
                alt_walk_lap += 1
            alt_s = nxt
            alt_arc = alt_arc + wp.max(0.5, chord[alt_s])

    # 6. Dynamic Moving Obstacles: top-6 nearest within 120 m (656..727)
    if num_anim > 0:
        for s in range(6):
            top6_idx[e, s] = -1
            top6_d2[e, s] = 1.0e30

        for a in range(num_anim):
            has_p = obs_has_prev[e, a]
            cx = float(0.0)
            cy = float(0.0)
            cz = float(0.0)
            if has_p != 0:
                rc = obs_anim_reg_center[e, a]
                cx = rc[0]
                cy = rc[1]
                cz = rc[2]
            else:
                m0 = anim_mesh_start[a]
                mc = anim_mesh_count[a]
                sx = float(0.0)
                sy = float(0.0)
                sz = float(0.0)
                nt = int(0)
                for mi in range(mc):
                    m = m0 + mi
                    gnd = obs_mesh_node_idx[m]
                    toff = obs_mesh_tri_off[m]
                    tcnt = obs_mesh_tri_cnt[m]
                    for ti in range(tcnt):
                        gt = toff + ti
                        va = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        vb = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        vc = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        ctr = _obs_tri_center(va, vb, vc)
                        sx = sx + ctr[0]
                        sy = sy + ctr[1]
                        sz = sz + ctr[2]
                        nt += 1
                if nt <= 0:
                    continue
                inv_nt = 1.0 / float(nt)
                cx = sx * inv_nt
                cy = sy * inv_nt
                cz = sz * inv_nt

            dx = cx - p[0]
            dy = cy - p[1]
            dz = cz - p[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > 14400.0:
                continue

            # Insert into sorted top-6 (strict `<` preserves ascending `a` tie-break)
            ins = int(-1)
            for s in range(6):
                if d2 < top6_d2[e, s]:
                    ins = s
                    break
            if ins >= 0:
                s_rev = int(5)
                while s_rev > ins:
                    top6_d2[e, s_rev] = top6_d2[e, s_rev - 1]
                    top6_idx[e, s_rev] = top6_idx[e, s_rev - 1]
                    s_rev -= 1
                top6_d2[e, ins] = d2
                top6_idx[e, ins] = a

        now_ms = clock_now_ms[e]
        for slot in range(6):
            a = top6_idx[e, slot]
            if a < 0:
                break
            has_p = obs_has_prev[e, a]
            m0 = anim_mesh_start[a]
            mc = anim_mesh_count[a]

            cx = float(0.0)
            cy = float(0.0)
            cz = float(0.0)
            if has_p != 0:
                rc = obs_anim_reg_center[e, a]
                cx = rc[0]
                cy = rc[1]
                cz = rc[2]
            else:
                sx = float(0.0)
                sy = float(0.0)
                sz = float(0.0)
                nt = int(0)
                for mi in range(mc):
                    m = m0 + mi
                    gnd = obs_mesh_node_idx[m]
                    toff = obs_mesh_tri_off[m]
                    tcnt = obs_mesh_tri_cnt[m]
                    for ti in range(tcnt):
                        gt = toff + ti
                        va = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        vb = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        vc = obs_transform_point(obs_node_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        ctr = _obs_tri_center(va, vb, vc)
                        sx = sx + ctr[0]
                        sy = sy + ctr[1]
                        sz = sz + ctr[2]
                        nt += 1
                if nt > 0:
                    inv_nt = 1.0 / float(nt)
                    cx = sx * inv_nt
                    cy = sy * inv_nt
                    cz = sz * inv_nt

            min_f = float(1.0e30)
            max_f = float(-1.0e30)
            min_r = float(1.0e30)
            max_r = float(-1.0e30)
            min_y = float(1.0e30)
            max_y = float(-1.0e30)
            vx_sum = float(0.0)
            vy_sum = float(0.0)
            vz_sum = float(0.0)
            tri_total = int(0)

            for mi in range(mc):
                m = m0 + mi
                gnd = obs_mesh_node_idx[m]
                toff = obs_mesh_tri_off[m]
                tcnt = obs_mesh_tri_cnt[m]
                for ti in range(tcnt):
                    gt = toff + ti
                    if has_p != 0:
                        mot = obs_cur_motion[e, gt]
                        vx_sum = vx_sum + mot[0]
                        vy_sum = vy_sum + mot[1]
                        vz_sum = vz_sum + mot[2]
                    tri_total += 1
                    for vi in range(3):
                        lv = obs_local_verts[gt * 3 + vi]
                        pt = (
                            obs_transform_point(obs_cur_mat, e, gnd, lv)
                            if has_p != 0
                            else obs_transform_point(obs_node_mat, e, gnd, lv)
                        )
                        df = (pt[0] - cx) * fx + (pt[2] - cz) * fz
                        dr = (pt[0] - cx) * rx + (pt[2] - cz) * rz
                        dy_v = pt[1] - cy
                        if df < min_f:
                            min_f = df
                        if df > max_f:
                            max_f = df
                        if dr < min_r:
                            min_r = dr
                        if dr > max_r:
                            max_r = dr
                        if dy_v < min_y:
                            min_y = dy_v
                        if dy_v > max_y:
                            max_y = dy_v

            inv_tri = (1.0 / float(tri_total)) if tri_total > 0 else 0.0
            vx = vx_sum * inv_tri
            vy = vy_sum * inv_tri
            vz = vz_sum * inv_tri

            hf = wp.clamp((max_f - min_f) * 0.5 / 10.0, 0.0, 4.0) if tri_total > 0 else 0.0
            hr = wp.clamp((max_r - min_r) * 0.5 / 10.0, 0.0, 4.0) if tri_total > 0 else 0.0
            hy = wp.clamp((max_y - min_y) * 0.5 / 10.0, 0.0, 4.0) if tri_total > 0 else 0.0
            last_ms = obs_anim_last_ms[e, a]
            age_s = wp.clamp(float(wp.max(0, now_ms - last_ms)) / 1000.0, 0.0, 2.0) if last_ms > 0 else 0.0
            vel_known = 1.0 if has_p >= 2 else 0.0

            ob_off = NATIVE_OFF_OBSTACLES + slot * 12
            dx = cx - p[0]
            dy = cy - p[1]
            dz = cz - p[2]
            obs_out[e, ob_off + 0] = wp.clamp((dx * fx + dz * fz) / 50.0, -3.0, 3.0)
            obs_out[e, ob_off + 1] = wp.clamp((dx * rx + dz * rz) / 50.0, -3.0, 3.0)
            obs_out[e, ob_off + 2] = wp.clamp(dy / 20.0, -3.0, 3.0)
            if vel_known > 0.5:
                rvx = vx - v[0]
                rvy = vy - v[1]
                rvz = vz - v[2]
                obs_out[e, ob_off + 3] = wp.clamp((rvx * fx + rvz * fz) / 30.0, -4.0, 4.0)
                obs_out[e, ob_off + 4] = wp.clamp((rvx * rx + rvz * rz) / 30.0, -4.0, 4.0)
                obs_out[e, ob_off + 5] = wp.clamp(rvy / 20.0, -4.0, 4.0)
            obs_out[e, ob_off + 6] = hf
            obs_out[e, ob_off + 7] = hr
            obs_out[e, ob_off + 8] = hy
            obs_out[e, ob_off + 9] = age_s
            obs_out[e, ob_off + 10] = vel_known
            obs_out[e, ob_off + 11] = 1.0


@wp.kernel
def foundation_bev_kernel(
    strict_mode: int,
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_aux: wp.array(dtype=wp.vec3),
    tri_surface_code: wp.array(dtype=int),
    tri_road_factor: wp.array(dtype=float),
    tri_road_cmd_kind: wp.array(dtype=int),
    tri_road_cmd_params: wp.array2d(dtype=float),
    tri_rail_id: wp.array(dtype=int),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    below_frac: wp.array(dtype=float),
    ground_y: wp.array(dtype=float),
    use_mask: int,
    reset_mask: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    e, cell_idx = wp.tid()
    if use_mask != 0 and reset_mask[e] == 0:
        return

    row = cell_idx // BEV_COLS
    col = cell_idx - row * BEV_COLS

    off0 = NATIVE_OFF_BEV + cell_idx * BEV_PACKED_STRIDE
    off1 = BEV_LAYER1_OFF + cell_idx * BEV_PACKED_STRIDE
    for k in range(BEV_PACKED_STRIDE):
        obs_out[e, off0 + k] = 0.0
        obs_out[e, off1 + k] = 0.0

    p = pos[e]
    v = vel[e]
    fv = fwd[e]
    rv = right[e]

    fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
    if fh == 0.0:
        fh = 1.0
    fx = fv[0] / fh
    fz = fv[2] / fh

    rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
    if rh == 0.0:
        rh = 1.0
    rx = rv[0] / rh
    rz = rv[2] / rh

    pitch_slope = wp.clamp(fv[1], -0.35, 0.35) if below_frac[e] <= 1.0 else 0.0
    v_horiz = wp.max(15.0, wp.sqrt(v[0] * v[0] + v[2] * v[2]))

    x_fwd = BEV_X_START_M + float(row) * BEV_X_STEP_M
    z_right = float(col - BEV_Z_CENTER_COL) * BEV_Z_STEP_M
    x_pos = wp.max(0.0, x_fwd)
    y_ref = ground_y[e] + pitch_slope * x_pos
    t_fly = x_pos / v_horiz
    y_ball = p[1] + v[1] * t_fly - 0.5 * 29.4 * t_fly * t_fly

    qx = p[0] + fx * x_fwd + rx * z_right
    qz = p[2] + fz * x_fwd + rz * z_right

    # ---- Layer 0: low deck-following window [y_ref + 3.2 -> y_ref - 6.8] ----
    res0 = _query_static_ray_bev(
        strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        wp.vec3(qx, y_ref + 3.2, qz),
        wp.vec3(0.0, -10.0, 0.0),
        0,
    )
    frac0 = res0[0]
    tri0 = int(res0[1])
    hit0 = int(0)
    hit_y0 = y_ref

    if frac0 <= 1.0 and tri0 >= 0:
        hit0 = 1
        hit_y0 = (y_ref + 3.2) - 10.0 * frac0
        clr0 = query_static_ray(
            strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            wp.vec3(qx, hit_y0 + 0.35, qz),
            wp.vec3(0.0, 2.4, 0.0),
            1,
        )
        clear_blocked0 = 1 if clr0[0] <= 1.0 else 0
        _write_bev_hit_cell(
            obs_out, e, off0, tri0, qx, hit_y0, qz, p[1], fx, fz, rx, rz,
            clear_blocked0, 1, 1.0,
            tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_road_cmd_kind, tri_road_cmd_params, tri_rail_id,
        )
    else:
        obs_out[e, off0 + 13] = float(2 * 64)

    # ---- Layer 1: drop-down lower deck (if hit0) OR across-gap ballistic landing surface (if !hit0) ----
    y_top1 = (hit_y0 - 1.5) if hit0 != 0 else wp.max(y_ref + 6.0, y_ball + 4.0)
    depth1 = -24.0 if hit0 != 0 else -32.0
    res1 = _query_static_ray_bev(
        strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        wp.vec3(qx, y_top1, qz),
        wp.vec3(0.0, depth1, 0.0),
        0,
    )
    frac1 = res1[0]
    tri1 = int(res1[1])

    if frac1 <= 1.0 and tri1 >= 0:
        hit_y1 = y_top1 + depth1 * frac1
        clr1 = query_static_ray(
            strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            wp.vec3(qx, hit_y1 + 0.35, qz),
            wp.vec3(0.0, 2.4, 0.0),
            1,
        )
        clear_blocked1 = 1 if clr1[0] <= 1.0 else 0
        reach_score1 = (
            1.0
            if hit_y1 <= (y_ball + 0.5)
            else wp.exp(-wp.min(10.0, (hit_y1 - (y_ball + 0.5)) / 2.5))
        )
        _write_bev_hit_cell(
            obs_out, e, off1, tri1, qx, hit_y1, qz, p[1], fx, fz, rx, rz,
            clear_blocked1, 1, reach_score1,
            tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_road_cmd_kind, tri_road_cmd_params, tri_rail_id,
        )
    else:
        status1 = 2 | (0 if hit0 != 0 else 16)
        obs_out[e, off1 + 13] = float(status1 * 64)


@wp.kernel
def foundation_copy_final_obs_kernel(
    reset_mask: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
    final_obs_out: wp.array2d(dtype=float),
):
    e, d = wp.tid()
    if reset_mask[e] != 0:
        final_obs_out[e, d] = obs_out[e, d]


class WarpFoundationSensors:
    """Persistent GPU tables & CUDA-Graph-safe launchers for `foundation_obs_v1` (9464 floats)."""

    def __init__(self, sim: WarpSimState, scene: WarpScene, route: RouteGpuData):
        self.sim = sim
        self.scene = scene
        self.route = route
        self.device = sim.device
        B = sim.B
        arr = sim.assets.arrays

        # 1. Precompute static section gate geometry matching `FoundationSensorContext` in TS
        S = int(route.num_sections)
        out_offsets = np.asarray(arr["out_offsets"], dtype=np.int32)
        out_target = np.asarray(arr["out_target"], dtype=np.int32)
        out_gate_tris = np.asarray(arr["out_gate_tris"], dtype=np.float32).reshape(-1, 2, 3, 3)
        in_offsets = np.asarray(arr["in_offsets"], dtype=np.int32)
        in_gate_tris = np.asarray(arr["in_gate_tris"], dtype=np.float32).reshape(-1, 2, 3, 3)
        next_sec = np.asarray(arr["next_sec"], dtype=np.int32)
        shortcut_pref = np.asarray(arr["shortcut_pref"], dtype=np.int32)
        sec_is_rail = np.asarray(arr["sec_is_rail"], dtype=np.uint8)
        gate_in_c = np.asarray(arr["gate_in_c"], dtype=np.float32).reshape(S, 3)
        gate_out_c = np.asarray(arr["gate_out_c"], dtype=np.float32).reshape(S, 3)
        gate_out_n = np.asarray(arr["gate_out_n"], dtype=np.float32).reshape(S, 3)
        chord_np = np.asarray(arr["chord"], dtype=np.float32)

        sec_pref_next_np = np.empty(S, dtype=np.int32)
        sec_alt_next_np = np.full(S, -1, dtype=np.int32)
        sec_out_deg_np = np.empty(S, dtype=np.int32)
        gate_is_rail_np = np.empty(S, dtype=np.float32)
        gate_w_left_np = np.empty(S, dtype=np.float32)
        gate_w_right_np = np.empty(S, dtype=np.float32)
        gate_bank_np = np.empty(S, dtype=np.float32)
        gate_curv_np = np.empty(S, dtype=np.float32)

        for s in range(S):
            o0 = int(out_offsets[s])
            o1 = int(out_offsets[s + 1])
            deg = o1 - o0
            sec_out_deg_np[s] = deg
            pref = int(shortcut_pref[s]) if int(shortcut_pref[s]) >= 0 else int(next_sec[s])
            sec_pref_next_np[s] = pref
            if deg >= 2:
                for ei in range(o0, o1):
                    tgt = int(out_target[ei])
                    if tgt != pref:
                        sec_alt_next_np[s] = tgt
                        break
            gate_is_rail_np[s] = 1.0 if int(sec_is_rail[s]) != 0 else 0.0

            go_cx = float(gate_out_c[s, 0])
            go_cy = float(gate_out_c[s, 1])
            go_cz = float(gate_out_c[s, 2])
            go_nx = float(gate_out_n[s, 0])
            go_nz = float(gate_out_n[s, 2])
            gh = math.hypot(go_nx, go_nz)
            grx = (-go_nz / gh) if gh > 1e-4 else 1.0
            grz = (go_nx / gh) if gh > 1e-4 else 0.0

            g_pts = None
            if o1 > o0:
                g_pts = out_gate_tris[o0].reshape(-1, 3)
            else:
                i0 = int(in_offsets[s])
                i1 = int(in_offsets[s + 1])
                if i1 > i0:
                    g_pts = in_gate_tris[i0].reshape(-1, 3)

            min_lat = 0.0
            max_lat = 0.0
            y_at_min = go_cy
            y_at_max = go_cy
            has_verts = False
            if g_pts is not None:
                for pt in g_pts:
                    lat = (float(pt[0]) - go_cx) * grx + (float(pt[2]) - go_cz) * grz
                    py = float(pt[1])
                    if not has_verts:
                        min_lat = max_lat = lat
                        y_at_min = y_at_max = py
                        has_verts = True
                    else:
                        if lat < min_lat:
                            min_lat = lat
                            y_at_min = py
                        if lat > max_lat:
                            max_lat = lat
                            y_at_max = py

            gate_w_left_np[s] = np.float32(min(50.0, max(1.0, -min(0.0, min_lat))))
            gate_w_right_np[s] = np.float32(min(50.0, max(1.0, max(0.0, max_lat))))
            span = max(1.0, max_lat - min_lat)
            gate_bank_np[s] = np.float32(min(1.0, max(-1.0, (y_at_max - y_at_min) / span))) if has_verts else np.float32(0.0)

        for s in range(S):
            sn = int(sec_pref_next_np[s])
            h0 = math.atan2(float(gate_out_c[s, 2]) - float(gate_in_c[s, 2]), float(gate_out_c[s, 0]) - float(gate_in_c[s, 0]))
            h1 = math.atan2(float(gate_out_c[sn, 2]) - float(gate_in_c[sn, 2]), float(gate_out_c[sn, 0]) - float(gate_in_c[sn, 0]))
            dh = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
            ch = max(2.0, float(chord_np[s]))
            gate_curv_np[s] = np.float32(min(2.0, max(-2.0, (dh / ch) * 20.0)))

        dev = self.device
        self.veh_phys_wp = wp.array(extract_veh_phys_84_np(sim.tuning), dtype=wp.float32, device=dev)
        self.main_gate_targets_wp = wp.array(MAIN_GATE_TARGETS_NP, dtype=wp.float32, device=dev)
        self.sec_pref_next_wp = wp.array(sec_pref_next_np, dtype=wp.int32, device=dev)
        self.sec_alt_next_wp = wp.array(sec_alt_next_np, dtype=wp.int32, device=dev)
        self.sec_out_deg_wp = wp.array(sec_out_deg_np, dtype=wp.int32, device=dev)
        self.gate_is_rail_wp = wp.array(gate_is_rail_np, dtype=wp.float32, device=dev)
        self.gate_w_left_wp = wp.array(gate_w_left_np, dtype=wp.float32, device=dev)
        self.gate_w_right_wp = wp.array(gate_w_right_np, dtype=wp.float32, device=dev)
        self.gate_bank_wp = wp.array(gate_bank_np, dtype=wp.float32, device=dev)
        self.gate_curv_wp = wp.array(gate_curv_np, dtype=wp.float32, device=dev)

        # Persistent per-env top-6 obstacle selection scratch (zero steady-state alloc)
        self.top6_idx_wp = wp.full((B, 6), -1, dtype=wp.int32, device=dev)
        self.top6_d2_wp = wp.full((B, 6), 1.0e30, dtype=wp.float32, device=dev)

    def _launch_fill(
        self,
        rl: WarpRlState,
        pro_obs_wp: wp.array,
        obs_wp: wp.array,
        use_mask: int,
        stream=None,
    ) -> None:
        st = self.sim
        sc = self.scene
        rt = self.route
        wp.launch(
            foundation_non_bev_kernel,
            dim=st.B,
            block_dim=128,
            inputs=[
                rl.cfg, st.tuning, int(use_mask), rl.reset_mask,
                pro_obs_wp, self.veh_phys_wp, self.main_gate_targets_wp,
                st.pos, st.vel, st.fwd, st.right, st.num, st.i32, st.nitro, st.clock_now_ms,
                st.wheel_hit, st.wheel_comp, st.wheel_grounded, st.wheel_avg_norm, st.wheel_aux,
                st.wheel_surf_code, st.wheel_road_factor, st.wheel_rail_id, st.wheel_cmd_kind, st.wheel_cmd_params,
                rl.rl_section, st.route_lap,
                rt.gate_in_c, rt.gate_in_n, rt.gate_out_c, rt.gate_out_n,
                rt.chord, rt.sec_length, rt.finish_reg, rt.finish_fin, rt.jump_hint,
                self.sec_pref_next_wp, self.sec_alt_next_wp, self.sec_out_deg_wp,
                self.gate_is_rail_wp, self.gate_w_left_wp, self.gate_w_right_wp,
                self.gate_bank_wp, self.gate_curv_wp,
                st.n_anim,
                sc.anim_mesh_start, sc.anim_mesh_count,
                sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx, sc.obs_local_verts,
                st.obs_node_mat, st.obs_cur_mat,
                st.obs_anim_last_ms, st.obs_anim_reg_center, st.obs_has_prev, st.obs_cur_motion,
                self.top6_idx_wp, self.top6_d2_wp,
                obs_wp,
            ],
            device=self.device,
            stream=stream,
        )
        wp.launch(
            foundation_bev_kernel,
            dim=(st.B, 312),
            block_dim=128,
            inputs=[
                sc.strict_mode, sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
                sc.wp_verts, sc.tri_normals, sc.tri_aux, sc.tri_surface_code, sc.tri_road_factor,
                sc.tri_road_cmd_kind, sc.tri_road_cmd_params, sc.tri_rail_id,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                st.pos, st.vel, st.fwd, st.right, st.below_frac, st.ground_y,
                int(use_mask), rl.reset_mask,
                obs_wp,
            ],
            device=self.device,
            stream=stream,
        )

    def launch_decision_end(
        self,
        rl: WarpRlState,
        pro_obs_wp: wp.array,
        obs_wp: wp.array,
        final_obs_wp: wp.array,
        stream=None,
    ) -> None:
        """Fill `obs_wp` (B, 9464) for all envs and copy reset envs into `final_obs_wp`."""
        self._launch_fill(rl, pro_obs_wp, obs_wp, use_mask=0, stream=stream)
        wp.launch(
            foundation_copy_final_obs_kernel,
            dim=(self.sim.B, FOUNDATION_NATIVE_OBS_DIM),
            block_dim=256,
            inputs=[rl.reset_mask, obs_wp, final_obs_wp],
            device=self.device,
            stream=stream,
        )

    def launch_masked_reset_obs(
        self,
        rl: WarpRlState,
        pro_obs_wp: wp.array,
        obs_wp: wp.array,
        stream=None,
    ) -> None:
        """Fill `obs_wp` (B, 9464) ONLY for envs where `rl.reset_mask[e] != 0`."""
        self._launch_fill(rl, pro_obs_wp, obs_wp, use_mask=1, stream=stream)
