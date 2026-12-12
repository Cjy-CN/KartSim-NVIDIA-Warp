"""NVIDIA Warp modular substep vehicle physics pipeline (8 slices per 16 ms frame).

Core kernels (always launched):
  - ``s1_timers_and_wheels_kernel``: timers, rebuildBodyState, 4-wheel probes
    (dynamic ``num_wheels=4`` bound prevents NVRTC 4x unroll), rail-mode entry,
    reset-surface check.
  - ``s2_pre_collision_dynamics_kernel``: pure-math suspension, longitudinal,
    steering/tires (dirt/slip/motorcycle/drift), road consumers (BS/JM/DJ/BH/MZ),
    airborne forces, drag, velocity integration, and gauges (0 BVH, block_dim=128).
  - ``s3_static_obb_kernel``: +surfaceVelocity, exact JS (row,col,slot) ordered
    static OBB collisions with 32-slot multi-pass overflow, primary auto-reset timers.
  - ``s3_wheel_recovery_and_slip_kernel``: supplemental 4-corner wheel recovery
    (+0.18 vy) and slip surface alignment.
  - ``s4_orientation_and_post_substep_kernel``: pure-math standard/full-3D
    orientation integration, collision gauge owners, -surfaceVelocity, drifting
    state & drift_time, landingShockAudioStrength (0 BVH, block_dim=128).

Optional feature kernels in ``kernels_obstacles_rail.py`` are launched ONLY when
the track actually has special roads (MR/HW), Full-3D rails, or moving obstacles.
"""

from __future__ import annotations

import warp as wp

from .kernels_input_frame import _advance_reset_refill, _boost_seconds
from .kernels_obstacles_rail import (
    RELEASE_PI,
    _apply_high_ang_inline,
    _apply_wall_ang_inline,
    _preserve_drift_gauge_inline,
    _visual_scale_mode_inline,
    ang_vel_route_basis,
    basis_forward,
    basis_right,
    basis_up,
    body_basis_matrix,
    commit_drift_gauge_inline,
    enter_rail_mode_gpu,
    integrate_orientation_f32,
    integrate_rail_orientation_gpu,
    launch_obstacle_obb,
    launch_rail_dynamics,
    launch_rail_transitions,
    launch_special_road,
    request_motion_mode_gpu,
    world_ray_query,
)
from .spatial import (
    PHYSICS_OPTIONS,
    collect_ordered_obb_window,
    k_cross,
    k_dot,
    k_len,
)
from .state import (
    CMD_BH,
    CMD_BS,
    CMD_DJ,
    CMD_JM,
    CMD_MZ,
    DONE_NONE,
    F_ACTIVE_DRIFT,
    F_AUTO_RESET_REQ,
    F_CHARGER_ACTIVE,
    F_CHARGER_ENABLED,
    F_COLL_MOTION_HIT,
    F_CONTACT_RISING_EDGE,
    F_CONTACT_WORKING,
    F_DELAYED_DRIFT_REQ,
    F_DRIFT_GAUGE_WINDOW,
    F_DRIFT_TAIL_LATCH,
    F_DRIVE_STEER_SUPP,
    F_FORWARD_ONE_SHOT,
    F_FREE_ORIENT_LATCH,
    F_FULL_PHYSICS_BYPASS,
    F_HW_CONTACT,
    F_INSTANT_ACCEL_ACTIVE,
    F_LANDING_TRIGGER,
    F_MR_CONTACT,
    F_ONE_SUBSTEP_DRIFT,
    F_PRESS_PROTECTED,
    F_RACE_MOTION_LOCKED,
    F_RAIL_RESET_REQ,
    F_SHOCK_WAVE_REQ,
    F_STRONG_LATERAL_COLL,
    F_TACH_INC_GAUGE,
    F_TRIGGER_PHASE,
    I_ANIMATION_SLOT,
    I_CURRENT_UPDATE_MS,
    I_INST_WALL_COLL_MS,
    I_INST_WALL_COOL_MS,
    I_MOTION_MODE,
    I_MOTO_DRIFT_MS,
    I_PHYSICS_STATE,
    I_RESET_REFILL_MS,
    I_RESULT_CRASH_CNT,
    I_RESULT_CRASH_MS,
    I_STATE_REM_MS,
    I_WALL_COLL_MS,
    N_AUTO_RESET_HIGH_TIME,
    N_AUTO_RESET_LOW_TIME,
    N_BODY_SPEED,
    N_CACHED_DISPLAY_KMH,
    N_CATCHUP_DRAG_SCALE,
    N_CATCHUP_STEER_SCALE,
    N_COLL_AUDIO_STRENGTH,
    N_COLL_MOTION_STRENGTH,
    N_COLL_RESP_MAG_B6C,
    N_COMMITTED_GAUGE,
    N_DRAFT_ACCEL_SCALE,
    N_DRAG_SCALE,
    N_DRIFT_B44,
    N_DRIFT_B50,
    N_DRIFT_DECAY,
    N_DRIFT_GAUGE_ELAPSED,
    N_DRIVE_SCALE,
    N_GRAVITY_DIVISOR,
    N_INSTANT_GAUGE,
    N_LANDING_SHOCK_STRENGTH,
    N_LIVE_DRAG_FACTOR,
    N_LIVE_FORWARD_ACCEL,
    N_LOCAL_FWD_SPEED,
    N_LOCAL_RIGHT_SPEED,
    N_LOCAL_UP_SPEED,
    N_MASS_GRAVITY_FORCE,
    N_MOTO_TRANSIENT_TORQUE,
    N_PENDING_GAUGE,
    N_REVERSE_ACCUM,
    N_ROAD_COOLDOWN,
    N_ROAD_TRANSIENT,
    N_STEERING_ANGLE,
    N_STEERING_ENVELOPE,
    N_STEERING_EXP_SCALE,
    N_STEER_COLL_AUDIO_GAIN,
    N_TIRE_ENVELOPE,
    N_TIRE_ENVELOPE_RATE,
    N_TIRE_TRANSIENT,
    N_TRIGGER_RAW_STEER,
    N_TRIGGER_TIMER,
    SURF_BCHARGE,
    SURF_DIRT,
    SURF_RESET,
    SURF_SLIP,
    VehicleTuning,
    WarpSimState,
)

wp.set_module_options(PHYSICS_OPTIONS)

PHYSICS_SUBSTEP = wp.constant(0.0020000000949949026)
HALF_WHEELBASE = wp.constant(0.5)
WHEEL_HEIGHT = wp.constant(0.5)
WIDTH_INSET = wp.constant(0.800000011920929)
JUMP_COOLDOWN = wp.constant(0.30000001192092896)
RESTORED_VY = wp.constant(0.18000000715255737)


@wp.func
def _cross_road_space(left: wp.vec3, right: wp.vec3) -> wp.vec3:
    lv = -left[2]
    rv = -right[2]
    x = lv * right[1] - left[1] * rv
    vert = left[1] * right[0] - left[0] * right[1]
    y = left[0] * rv - lv * right[0]
    return wp.vec3(x, y, -vert)


@wp.func
def _norm_fallback_ones(v: wp.vec3) -> wp.vec3:
    ln = k_len(v)
    if ln > 0.0:
        return wp.vec3(v[0] / ln, v[1] / ln, v[2] / ln)
    return wp.vec3(1.0, 1.0, 1.0)


@wp.func
def _wheel_side_sign(w: int) -> float:
    return 1.0 if (w == 0 or w == 2) else -1.0


@wp.func
def _wheel_fwd_sign(w: int) -> float:
    return 1.0 if (w == 0 or w == 1) else -1.0


@wp.func
def _begin_road_action(
    e: int,
    ps_target: int,
    ms: int,
    i32: wp.array2d(dtype=int),
    boost_time: wp.array(dtype=float),
):
    cur = i32[I_PHYSICS_STATE, e]
    if cur >= 13 and cur <= 16:
        return
    i32[I_PHYSICS_STATE, e] = ps_target
    i32[I_STATE_REM_MS, e] = ms
    boost_time[e] = 0.0


# ---------------------------------------------------------------------------
# S1a: Timers (runs BEFORE optional scanSpecialRoad so timers always tick first)
# ---------------------------------------------------------------------------

@wp.kernel
def s1a_timers_kernel(
    seconds: float,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    sub_full3d: wp.array(dtype=int),
    sub_low_hit: wp.array(dtype=int),
    sub_high_hit: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    boost_time: wp.array(dtype=float),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return

    mm = i32[I_MOTION_MODE, e]
    sub_full3d[e] = 1 if (mm == 2 or mm == 3) else 0
    sub_low_hit[e] = 0
    sub_high_hit[e] = 0

    # 1. updateStateTimer(seconds)
    slice_ms = int(wp.round(seconds * 1000.0))
    rem_ms = i32[I_STATE_REM_MS, e]
    if rem_ms <= 0:
        ps = i32[I_PHYSICS_STATE, e]
        if ps != 0 and ps != 2:
            i32[I_PHYSICS_STATE, e] = 0
    else:
        rem_ms = rem_ms - slice_ms
        if rem_ms <= 0:
            rem_ms = 0
            i32[I_PHYSICS_STATE, e] = 0
        i32[I_STATE_REM_MS, e] = rem_ms
        ps = i32[I_PHYSICS_STATE, e]
        boost_time[e] = _boost_seconds(rem_ms) if (ps >= 1 and ps <= 11) else 0.0

    # 2. updateDriftLifecycleTimers(seconds)
    b50 = num[N_DRIFT_B50, e]
    if b50 > 0.0:
        rem = b50 - seconds
        num[N_DRIFT_B50, e] = rem if rem > 0.0 else 0.0
    b44 = num[N_DRIFT_B44, e]
    if b44 > 0.0 or i32[I_PHYSICS_STATE, e] == 2:
        b44 = b44 - seconds
        if b44 <= 0.0:
            b44 = 0.0
            if i32[I_PHYSICS_STATE, e] == 2:
                i32[I_PHYSICS_STATE, e] = 0
        num[N_DRIFT_B44, e] = b44


# ---------------------------------------------------------------------------
# S1b: rebuildBodyState + 4-wheel probes + rail-mode entry + reset surface
# ---------------------------------------------------------------------------

@wp.kernel
def s1b_wheels_kernel(
    num_wheels: int,
    tuning: VehicleTuning,
    has_obstacles: int,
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
    tri_rail_id: wp.array(dtype=int),
    tri_road_cmd_kind: wp.array(dtype=int),
    tri_road_cmd_params: wp.array2d(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_ids: wp.array(dtype=wp.uint64),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    staged_t: wp.array(dtype=wp.vec3),
    sub_force: wp.array(dtype=wp.vec3),
    sub_torque: wp.array(dtype=wp.vec3),
    sub_full3d: wp.array(dtype=int),
    vis_scale_a: wp.array(dtype=wp.vec3),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_delta: wp.array2d(dtype=float),
    wheel_norm: wp.array2d(dtype=wp.vec3),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_rail_id: wp.array(dtype=int),
    wheel_cmd_kind: wp.array(dtype=int),
    wheel_cmd_params: wp.array2d(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return

    full3d = sub_full3d[e]

    # rebuildBodyState(force, torque)
    sub_force[e] = staged_f[e]
    sub_torque[e] = staged_t[e]
    staged_f[e] = wp.vec3(0.0, 0.0, 0.0)
    staged_t[e] = wp.vec3(0.0, 0.0, 0.0)
    wheel_surf_vel[e] = wp.vec3(0.0, 0.0, 0.0)
    v = vel[e]
    num[N_LOCAL_FWD_SPEED, e] = k_dot(v, fwd[e])
    num[N_LOCAL_RIGHT_SPEED, e] = k_dot(v, right[e])
    num[N_LOCAL_UP_SPEED, e] = k_dot(v, up[e])
    num[N_BODY_SPEED, e] = k_len(v)

    # probeWheels(track, full3d)
    was_working = flg[F_CONTACT_WORKING, e]
    flg[F_CONTACT_WORKING, e] = 0
    wheel_grounded[e] = 0
    avg_n = wp.vec3(0.0, 0.0, 0.0)
    has_road_desc = int(0)
    has_rail_desc = int(0)
    wheel_surf_code[e] = 0
    wheel_road_factor[e] = 1.0
    wheel_rail_id[e] = 0
    wheel_cmd_kind[e] = 0
    wheel_aux[e] = wp.vec3(0.0, 1.0, 0.0)
    wheel_obs_hit[e] = 0

    contacts = int(0)
    unscaled = (tuning.scale_x == 1.0 and tuning.scale_y == 1.0 and tuning.raw_height == 1.0)
    wpos = tuning.wheel_position if unscaled else (tuning.wheel_position * tuning.scale_y)
    r = right[e]
    f = fwd[e]
    u = up[e]
    p = pos[e]
    side = wp.vec3((r[0] * tuning.raw_half_width) * wpos, (r[1] * tuning.raw_half_width) * wpos, (r[2] * tuning.raw_half_width) * wpos)
    fvec = wp.vec3((f[0] * tuning.raw_half_length) * wpos, (f[1] * tuning.raw_half_length) * wpos, (f[2] * tuning.raw_half_length) * wpos)
    wdir = wp.vec3(u[0] * (-2.0 * WHEEL_HEIGHT), u[1] * (-2.0 * WHEEL_HEIGHT), u[2] * (-2.0 * WHEEL_HEIGHT))
    special_contact = 1 if (flg[F_MR_CONTACT, e] != 0 or flg[F_HW_CONTACT, e] != 0) else 0
    inc_walls = (1 - full3d) if special_contact != 0 else full3d
    vsm = _visual_scale_mode_inline(vis_scale_a[e])
    base_pos_up = k_dot(p, u) - WHEEL_HEIGHT

    for w in range(num_wheels):
        old_c = wheel_comp[w, e]
        ss = _wheel_side_sign(w)
        fs = _wheel_fwd_sign(w)
        orig = p + wp.vec3(u[0] * WHEEL_HEIGHT, u[1] * WHEEL_HEIGHT, u[2] * WHEEL_HEIGHT)
        orig = orig + wp.vec3(side[0] * ss, side[1] * ss, side[2] * ss)
        orig = orig + wp.vec3(fvec[0] * fs, fvec[1] * fs, fvec[2] * fs)
        wh = world_ray_query(
            e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            orig, wdir, inc_walls,
        )
        if wh.hit == 0:
            wheel_hit[w, e] = 0
            wheel_comp[w, e] = 0.0
            wheel_delta[w, e] = 0.0
            wheel_norm[w, e] = wp.vec3(0.0, 0.0, 0.0)
            continue
        wheel_hit[w, e] = 1
        wheel_grounded[e] = 1
        flg[F_CONTACT_WORKING, e] = 1
        wheel_obs_hit[e] = wh.obs_source
        contacts += 1
        wheel_norm[w, e] = wh.normal
        avg_n = avg_n + wh.normal
        if has_rail_desc == 0 and wh.obs_source == 0 and wh.rail_id != 0:
            has_rail_desc = 1
            wheel_rail_id[e] = wh.rail_id
        if has_road_desc == 0 and wh.obs_source == 0:
            has_road_desc = 1
            wheel_surf_code[e] = wh.surf_code
            wheel_road_factor[e] = wh.road_factor
            wheel_cmd_kind[e] = wh.cmd_kind
            wheel_cmd_params[e, 0] = wh.cmd_p0
            wheel_cmd_params[e, 1] = wh.cmd_p1
            wheel_cmd_params[e, 2] = wh.cmd_p2
            wheel_cmd_params[e, 3] = wh.cmd_p3
            wheel_aux[e] = wh.aux
        pen = k_dot(wh.point, u) - base_pos_up
        adj = (pen + 0.0010000000474974513) if vsm == 1 else pen
        comp = wp.min(2.0 * WHEEL_HEIGHT, wp.max(0.0, adj))
        wheel_comp[w, e] = comp
        wheel_delta[w, e] = comp - old_c
        if w == 0:
            wheel_surf_vel[e] = wheel_surf_vel[e] + wh.surf_vel

    if contacts > 0:
        fc = float(contacts)
        avg_n = wp.vec3(avg_n[0] / fc, avg_n[1] / fc, avg_n[2] / fc)
    wheel_avg_norm[e] = avg_n
    rising = 1 if (wheel_grounded[e] != 0 and was_working == 0) else 0
    flg[F_CONTACT_RISING_EDGE, e] = rising
    if rising != 0:
        flg[F_LANDING_TRIGGER, e] = 1
        flg[F_SHOCK_WAVE_REQ, e] = 1
    if contacts > 2:
        flg[F_FREE_ORIENT_LATCH, e] = 0

    if i32[I_MOTION_MODE, e] == 0 and wheel_rail_id[e] != 0:
        enter_rail_mode_gpu(e, num, i32, rail_rel_0, rail_rel_1, rail_rel_2)
    if wheel_surf_code[e] == SURF_RESET:
        flg[F_RAIL_RESET_REQ, e] = 1


# ---------------------------------------------------------------------------
# S2: Pure-Math Pre-Collision Dynamics, Drag, Velocity Integration & Gauges
# ---------------------------------------------------------------------------

@wp.kernel
def s2_pre_collision_dynamics_kernel(
    seconds: float,
    tuning: VehicleTuning,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    snap_forward: wp.array(dtype=float),
    snap_reverse: wp.array(dtype=float),
    snap_raw_steer: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    extra_f: wp.array(dtype=wp.vec3),
    sub_force: wp.array(dtype=wp.vec3),
    sub_torque: wp.array(dtype=wp.vec3),
    sub_full3d: wp.array(dtype=int),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_delta: wp.array2d(dtype=float),
    wheel_norm: wp.array2d(dtype=wp.vec3),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_cmd_kind: wp.array(dtype=int),
    wheel_cmd_params: wp.array2d(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    boost_time: wp.array(dtype=float),
    moto_pres: wp.array(dtype=float),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return

    full3d = sub_full3d[e]
    force = sub_force[e]
    torque = sub_torque[e]
    grounded = wheel_grounded[e]
    mr = flg[F_MR_CONTACT, e]
    hw = flg[F_HW_CONTACT, e]
    in_fwd = snap_forward[e]
    in_rev = snap_reverse[e]
    raw_steer = snap_raw_steer[e]
    r = right[e]
    f = fwd[e]
    u = up[e]
    v = vel[e]
    av = ang[e]

    if grounded != 0 or mr != 0 or hw != 0:
        if full3d == 0:
            if hw != 0 and grounded == 0:
                sn = special_n[e]
                hf = wp.vec3(sn[0] * (-10.0), sn[1] * (-10.0), sn[2] * (-10.0))
                lfa = num[N_LIVE_FORWARD_ACCEL, e]
                ds = num[N_DRIVE_SCALE, e]
                hf = wp.vec3(((hf[0] * lfa) * ds) * 1.5, ((hf[1] * lfa) * ds) * 1.5, ((hf[2] * lfa) * ds) * 1.5)
                force = force + hf

            # 1. applySuspensionForce
            wf = wp.vec3(force[0], -force[2], force[1])
            wt = wp.vec3(torque[0], -torque[2], torque[1])
            wu = wp.vec3(u[0], -u[2], u[1])
            spring = tuning.suspension_spring
            pos_d = tuning.suspension_pos_damp
            neg_d = tuning.suspension_neg_damp
            for w in range(4):
                sf = float(0.0)
                if wheel_hit[w, e] != 0:
                    cd = wheel_delta[w, e]
                    dmp = pos_d if cd > 0.0 else neg_d
                    sf = (spring * wheel_comp[w, e]) + ((cd / seconds) * dmp)
                vf = float(0.0)
                if sf > 0.0:
                    wn = wheel_norm[w, e]
                    wn_w = wp.vec3(wn[0], -wn[2], wn[1])
                    d = (wn_w[0] * wu[0] + wn_w[1] * wu[1]) + wn_w[2] * wu[2]
                    vf = d * sf
                wf = wf + wp.vec3(wu[0] * vf, wu[1] * vf, wu[2] * vf)
                wox = tuning.raw_half_width * _wheel_side_sign(w)
                woy = (-tuning.raw_half_length) * _wheel_fwd_sign(w)
                tcx = (woy * vf) * 0.10000000149011612
                tcy = ((-wox) * vf) * 0.10000000149011612
                wt = wp.vec3(wt[0] + tcx, wt[1] + tcy, wt[2])
            gv = gravity[e]
            wf = wp.vec3(wf[0] + gv[0] * tuning.mass, wf[1] + (-gv[2]) * tuning.mass, wf[2] + gv[1] * tuning.mass)
            force = wp.vec3(wf[0], wf[2], -wf[1])
            torque = wp.vec3(wt[0], wt[2], -wt[1])

            # 2. applyLongitudinalForce
            if flg[F_DRIVE_STEER_SUPP, e] == 0:
                lfs = num[N_LOCAL_FWD_SPEED, e]
                lrs = num[N_LOCAL_RIGHT_SPEED, e]
                fwd_ax = wp.vec3(0.0, 0.0, 0.0)
                if hw != 0 and grounded == 0:
                    sn = special_n[e]
                    fwd_ax = wp.vec3(sn[0] * (-10.0), sn[1] * (-10.0), sn[2] * (-10.0))
                else:
                    fwd_ax = _cross_road_space(r, wheel_avg_norm[e])
                locked = 1 if (flg[F_RACE_MOTION_LOCKED, e] != 0 or flg[F_PRESS_PROTECTED, e] != 0) else 0
                if in_fwd > 0.0 and locked == 0:
                    df = num[N_LIVE_FORWARD_ACCEL, e] * num[N_DRIVE_SCALE, e]
                    ps = i32[I_PHYSICS_STATE, e]
                    if ps == 1:
                        df = tuning.start_forward_accel_speed
                    bf = float(1.0)
                    if ps >= 1 and ps <= 11:
                        slot = i32[I_ANIMATION_SLOT, e]
                        trans = (ps != 2) and (slot == 2 or slot == 4 or slot == 5 or slot == 6)
                        bf = tuning.trans_accel_factor if (tuning.use_transform_booster != 0 and trans) else tuning.boost_accel_factor
                    if ps == 2 and tuning.grip_race_mode == 0:
                        bf = bf * tuning.drift_boost_mul_accel
                    bf = bf * num[N_DRAFT_ACCEL_SCALE, e]
                    if ps == 10:
                        bf = bf * tuning.dual_mul_accel
                    if flg[F_INSTANT_ACCEL_ACTIVE, e] != 0:
                        ifac = tuning.inst_accel_factor
                        if tuning.wall_coll_min_vel_bound > num[N_CACHED_DISPLAY_KMH, e]:
                            ifac = ifac * 2.0
                        bf = bf * ifac
                    if flg[F_ONE_SUBSTEP_DRIFT, e] != 0:
                        df = tuning.drift_escape_force
                    dv = wp.vec3(((fwd_ax[0] * df) * in_fwd) * bf, ((fwd_ax[1] * df) * in_fwd) * bf, ((fwd_ax[2] * df) * in_fwd) * bf)
                    force = force + dv
                    if lfs < 0.0:
                        rec_s = num[N_BODY_SPEED, e] if (flg[F_ACTIVE_DRIFT, e] != 0 or flg[F_ONE_SUBSTEP_DRIFT, e] != 0) else wp.min(5.0, num[N_BODY_SPEED, e])
                        mgf = num[N_MASS_GRAVITY_FORCE, e]
                        force = force + wp.vec3((f[0] * rec_s) * mgf, (f[1] * rec_s) * mgf, (f[2] * rec_s) * mgf)
                    num[N_REVERSE_ACCUM, e] = 0.0
                else:
                    braking = locked
                    if in_rev > 0.0 or locked != 0:
                        braking = 1
                        if lfs < 0.5:
                            ra = num[N_REVERSE_ACCUM, e] + seconds
                            if lfs < -0.5:
                                ra = 1.0
                            num[N_REVERSE_ACCUM, e] = ra
                            if ra > 0.2 and locked == 0:
                                bf_rev = -(tuning.backward_accel * num[N_DRIVE_SCALE, e])
                                force = force + wp.vec3((fwd_ax[0] * bf_rev) * in_rev, (fwd_ax[1] * bf_rev) * in_rev, (fwd_ax[2] * bf_rev) * in_rev)
                                braking = 0
                            rev_ready = 1 if ra > 0.2 else 0
                            if braking != 0 and ((rev_ready == 0 and wp.abs(lrs) < 0.2) or (rev_ready != 0 and locked != 0 and lfs >= -0.5)):
                                v = wp.vec3(0.0, 0.0, 0.0)
                                vel[e] = v
                                braking = 0
                    elif lfs >= -0.5 and lfs <= 0.5:
                        num[N_REVERSE_ACCUM, e] = num[N_REVERSE_ACCUM, e] + seconds
                    if braking != 0:
                        td = _norm_fallback_ones(v)
                        td = td - u * k_dot(td, u)
                        bk = tuning.grip_brake if k_dot(td, fwd_ax) > WIDTH_INSET else tuning.slip_brake
                        force = force - wp.vec3(td[0] * bk, td[1] * bk, td[2] * bk)

            # 3. Delayed drift request
            if flg[F_DELAYED_DRIFT_REQ, e] != 0 and tuning.grip_race_mode == 0:
                flg[F_DELAYED_DRIFT_REQ, e] = 0
                if num[N_DRIFT_DECAY, e] <= 0.0:
                    flg[F_ACTIVE_DRIFT, e] = 1
                    flg[F_TRIGGER_PHASE, e] = 1
                    flg[F_DRIFT_TAIL_LATCH, e] = 1 if num[N_LOCAL_FWD_SPEED, e] > 0.0 else 0

            # 4. applySteeringTireForces
            if flg[F_DRIVE_STEER_SUPP, e] == 0:
                moto = tuning.motorcycle_type
                gf = num[N_MASS_GRAVITY_FORCE, e]
                lfs = num[N_LOCAL_FWD_SPEED, e]
                lrs = num[N_LOCAL_RIGHT_SPEED, e]
                gspd = wp.sqrt(lfs * lfs + lrs * lrs)
                dir_s = 1.0 if lfs > 0.0 else -1.0
                steer = raw_steer
                max_sr = (RELEASE_PI * tuning.max_steer_deg) / 180.0
                sang = steer * max_sr
                scon = wp.abs(((lfs / tuning.steer_constraint) * num[N_STEERING_EXP_SCALE, e]) * num[N_CATCHUP_STEER_SCALE, e])
                # steering-tires.ts rounds Math.exp (double) to float32 before
                # multiplying. CUDA expf can differ by one ULP at this boundary.
                sang = wp.float32(wp.exp(wp.float64(-scon))) * sang
                senv = num[N_STEERING_ENVELOPE, e]
                if in_fwd != 0.0 and (senv * sang) > 0.0 and wp.abs(senv) < wp.abs(sang):
                    sang = senv
                else:
                    num[N_STEERING_ENVELOPE, e] = sang
                num[N_STEERING_ANGLE, e] = sang

                fg = float(0.0)
                rg = float(0.0)
                lean = float(0.0)
                ord_turn = int(0)
                sc = wheel_surf_code[e]
                road = 1 if sc == SURF_DIRT else (2 if sc == SURF_SLIP else 0)
                first_ds = flg[F_ONE_SUBSTEP_DRIFT, e]
                drifting_entry = 1 if (flg[F_ACTIVE_DRIFT, e] != 0 or first_ds != 0) else 0
                flg[F_ONE_SUBSTEP_DRIFT, e] = 0

                if gspd > 5.0:
                    fyaw = (av[1] * HALF_WHEELBASE) / gspd
                    ryaw = (av[1] * HALF_WHEELBASE) / gspd
                    lrat = lrs / gspd
                    if moto != 0:
                        tt = wp.abs(num[N_TIRE_TRANSIENT, e]) * 2.0
                        tr = tt if tt < 0.9900000095367432 else 0.9900000095367432
                        lrat = lrat / (0.9000000357627869 * tr + 1.1399999856948853)
                    if road > 0 and flg[F_FORWARD_ONE_SHOT, e] != 0:
                        if wp.abs(lrat) > 0.6000000238418579 and not (num[N_DRIFT_B44, e] > 0.0) and tuning.grip_race_mode == 0:
                            road = 0
                            num[N_DRIFT_B50, e] = 0.0
                            num[N_DRIFT_B44, e] = 0.5
                            i32[I_PHYSICS_STATE, e] = 2
                            i32[I_STATE_REM_MS, e] = 0
                    if flg[F_ACTIVE_DRIFT, e] == 0 and flg[F_TRIGGER_PHASE, e] == 0 and wp.abs(lrs) > (wp.abs(lfs) * 1.2000000476837158) and gspd > 15.0:
                        flg[F_ONE_SUBSTEP_DRIFT, e] = 1

                    if flg[F_TRIGGER_PHASE, e] != 0:
                        num[N_TIRE_ENVELOPE, e] = 0.0
                        num[N_TIRE_ENVELOPE_RATE, e] = 0.0
                        fg = 0.0
                        # CN client product order (client/src/driving/steering-tires.ts, 0x3ed4a22-0x3ed4ab7)
                        rg = ((-gf) * tuning.front_grip_factor) * (tuning.drift_trig_factor * (steer * max_sr))
                        if moto != 0:
                            rg = rg * 1.0800000429153442
                        ttim = num[N_TRIGGER_TIMER, e]
                        t_act = 1 if ttim > 0.0 else 0
                        if t_act != 0:
                            ttim = ttim - seconds
                            if not (ttim > 0.0):
                                ttim = 0.0
                                flg[F_TRIGGER_PHASE, e] = 0
                                if flg[F_DRIFT_GAUGE_WINDOW, e] == 0:
                                    flg[F_DRIFT_GAUGE_WINDOW, e] = 1
                                    num[N_DRIFT_GAUGE_ELAPSED, e] = 0.0
                                    num[N_PENDING_GAUGE, e] = 0.0
                            num[N_TRIGGER_TIMER, e] = ttim
                        else:
                            num[N_TRIGGER_TIMER, e] = tuning.drift_trig_time
                            num[N_DRIFT_DECAY, e] = tuning.drift_trig_time * 2.0
                            num[N_TRIGGER_RAW_STEER, e] = raw_steer
                        if moto != 0 and t_act != 0 and wp.abs(num[N_TIRE_TRANSIENT, e]) < (6.0 * 0.10999999940395355):
                            num[N_TIRE_TRANSIENT, e] = num[N_TIRE_TRANSIENT, e] + PHYSICS_SUBSTEP * num[N_TRIGGER_RAW_STEER, e]
                    elif flg[F_ACTIVE_DRIFT, e] != 0 or num[N_DRIFT_DECAY, e] > 0.0 or flg[F_ONE_SUBSTEP_DRIFT, e] != 0 or num[N_ROAD_TRANSIENT, e] > 0.0:
                        i32[I_MOTO_DRIFT_MS, e] = i32[I_CURRENT_UPDATE_MS, e]
                        if road == 1:
                            sfrac = gspd / 120.0
                            bl = sfrac * sfrac
                            if bl > 1.0:
                                bl = 1.0
                            if flg[F_ACTIVE_DRIFT, e] != 0:
                                te = (((1.0 - num[N_TIRE_ENVELOPE, e]) * 1.0e-6) * bl) + num[N_TIRE_ENVELOPE, e]
                                ter = ((1.0 - num[N_TIRE_ENVELOPE_RATE, e]) * 0.004999999888241291) + num[N_TIRE_ENVELOPE_RATE, e]
                                num[N_TIRE_ENVELOPE_RATE, e] = ter
                                s_inv = 1.0 - ter
                                force = wp.vec3(force[0] * s_inv, force[1] * s_inv, force[2] * s_inv)
                                if te > 1.0:
                                    te = 1.0
                                num[N_TIRE_ENVELOPE, e] = te
                                fa = steer * max_sr
                                fg = (gf * tuning.front_grip_factor) * ((fa * dir_s - lrat) - fyaw)
                                rg = (gf * (tuning.rear_grip_factor - ter)) * ((-lrat) + ryaw)
                                fg = (tuning.drift_slip_factor * te) * fg
                                rg = (tuning.drift_slip_factor * te) * rg
                            else:
                                te = ((1.0 - num[N_TIRE_ENVELOPE, e]) * 0.0010000000474974513) + num[N_TIRE_ENVELOPE, e]
                                num[N_TIRE_ENVELOPE, e] = te
                                num[N_TIRE_ENVELOPE_RATE, e] = 0.0
                                fg = (gf * tuning.front_grip_factor) * ((sang * dir_s - lrat) - fyaw)
                                rg = (gf * tuning.rear_grip_factor) * ((-lrat) + ryaw)
                                fg = tuning.drift_slip_factor * fg
                                rg = tuning.drift_slip_factor * rg
                            rt_next = num[N_ROAD_TRANSIENT, e] - seconds
                            num[N_ROAD_TRANSIENT, e] = rt_next if rt_next > 0.0 else 0.0
                        elif flg[F_ACTIVE_DRIFT, e] != 0:
                            r_off = -2.0 if road == 2 else 0.0
                            fg = (gf * (tuning.front_grip_factor + r_off)) * (((steer * max_sr) * dir_s - lrat) - fyaw)
                            rg = (gf * (tuning.rear_grip_factor + r_off)) * ((-lrat) + ryaw)
                            fg = tuning.drift_slip_factor * fg
                            rg = tuning.drift_slip_factor * rg
                        else:
                            fg = (gf * tuning.front_grip_factor) * ((sang * dir_s - lrat) - fyaw)
                            rg = (gf * tuning.rear_grip_factor) * ((-lrat) + ryaw)
                            fg = tuning.drift_slip_factor * fg
                            rg = tuning.drift_slip_factor * rg
                        lean = (-(fg + rg)) * tuning.drift_lean_factor
                        if not (num[N_BODY_SPEED, e] > 10.0):
                            lean = lean * 0.5
                        if moto != 0:
                            if wp.abs(num[N_TIRE_TRANSIENT, e]) < (6.0 * 0.10999999940395355):
                                num[N_TIRE_TRANSIENT, e] = num[N_TIRE_TRANSIENT, e] + PHYSICS_SUBSTEP * num[N_TRIGGER_RAW_STEER, e]
                            lean = lean * (-0.3499999940395355)
                            num[N_MOTO_TRANSIENT_TORQUE, e] = wp.abs(lean)
                        dd = num[N_DRIFT_DECAY, e] - seconds
                        num[N_DRIFT_DECAY, e] = dd if dd > 0.0 else 0.0
                    else:
                        ord_turn = 1
                        tt_v = num[N_TIRE_TRANSIENT, e]
                        if tt_v > 0.0:
                            tt_v = tt_v - 0.0020000000949949026
                            num[N_TIRE_TRANSIENT, e] = tt_v if tt_v > 0.0 else 0.0
                        elif tt_v < 0.0:
                            tt_v = tt_v + 0.0020000000949949026
                            num[N_TIRE_TRANSIENT, e] = tt_v if tt_v < 0.0 else 0.0
                        if road > 0:
                            rv0 = 340.0 if road == 1 else 180.0
                            rv3 = 1.0 if road == 1 else 0.5
                            sfrac = gspd / rv0
                            bl = ((2.0 * sfrac) * sfrac) + 0.5
                            if bl > 1.0:
                                bl = 1.0
                            surf_ang = ((steer * max_sr) * bl) if road == 2 else ((1.0 + bl) * sang)
                            fg = (gf * tuning.front_grip_factor) * ((surf_ang * dir_s - lrat) - fyaw)
                            rg = (gf * tuning.rear_grip_factor) * ((-lrat) + ryaw)
                            fg = (tuning.drift_slip_factor * rv3) * fg
                            rg = (tuning.drift_slip_factor * rv3) * rg
                        else:
                            fg = (gf * tuning.front_grip_factor) * ((sang * dir_s - lrat) - fyaw)
                            rg = (gf * tuning.rear_grip_factor) * ((-lrat) + ryaw)
                        lean = (-(fg + rg)) * tuning.steer_lean_factor
                        if moto != 0:
                            el_m = wp.uint32(i32[I_CURRENT_UPDATE_MS, e]) - wp.uint32(i32[I_MOTO_DRIFT_MS, e])
                            lean = (lean * (-4.0)) if el_m > wp.uint32(700) else 0.0
                            num[N_MOTO_TRANSIENT_TORQUE, e] = 0.0
                        if flg[F_DRIFT_GAUGE_WINDOW, e] != 0:
                            commit_drift_gauge_inline(e, tuning, num, flg)
                else:
                    tt_v = num[N_TIRE_TRANSIENT, e]
                    if tt_v > 0.0:
                        tt_v = tt_v - 0.004000000189989805
                        num[N_TIRE_TRANSIENT, e] = tt_v if tt_v > 0.0 else 0.0
                    elif tt_v < 0.0:
                        tt_v = tt_v + 0.004000000189989805
                        num[N_TIRE_TRANSIENT, e] = tt_v if tt_v < 0.0 else 0.0
                    flg[F_ACTIVE_DRIFT, e] = 0
                    num[N_TRIGGER_TIMER, e] = 0.0
                    num[N_DRIFT_DECAY, e] = 0.0
                    flg[F_TRIGGER_PHASE, e] = 0
                    flg[F_DRIFT_TAIL_LATCH, e] = 0
                    num[N_MOTO_TRANSIENT_TORQUE, e] = 0.0
                    if flg[F_DRIFT_GAUGE_WINDOW, e] != 0:
                        commit_drift_gauge_inline(e, tuning, num, flg)
                    fyaw = (av[1] * HALF_WHEELBASE) / 5.0
                    ryaw = (av[1] * HALF_WHEELBASE) / 5.0
                    lrat = lrs / 5.0
                    nsa = 0.0 if gspd < 0.5 else (sang * dir_s)
                    fg = (gf * tuning.front_grip_factor) * ((nsa - lrat) - fyaw)
                    rg = (gf * tuning.rear_grip_factor) * ((-lrat) + ryaw)

                tg = fg + rg
                yt = (HALF_WHEELBASE * fg) - (HALF_WHEELBASE * rg)
                cdrag = ((-wp.abs(tg)) * tuning.corner_draw_factor) if ord_turn != 0 else 0.0
                force = wp.vec3(
                    force[0] + (r[0] * tg + (-f[0]) * cdrag),
                    force[1] + (r[1] * tg + (-f[1]) * cdrag),
                    force[2] + (r[2] * tg + (-f[2]) * cdrag),
                )
                torque = wp.vec3(torque[0], torque[1] + yt, torque[2] - lean)
                if moto != 0:
                    moto_pres[e] = (num[N_TIRE_TRANSIENT, e] * (-0.5)) * 6.0
                if flg[F_DRIFT_TAIL_LATCH, e] != 0 and drifting_entry != 0 and flg[F_ACTIVE_DRIFT, e] == 0 and flg[F_ONE_SUBSTEP_DRIFT, e] == 0 and num[N_DRIFT_B50, e] == 0.0:
                    flg[F_DRIFT_TAIL_LATCH, e] = 1 if lfs > 0.0 else 0
                    num[N_DRIFT_B50, e] = 0.5

        # 5. applyRoadSurfaceConsumers
        ck = wheel_cmd_kind[e]
        if ck == CMD_BH:
            str_v = wheel_cmd_params[e, 0]
            tgt = wp.vec3(wheel_cmd_params[e, 1], wheel_cmd_params[e, 2], wheel_cmd_params[e, 3])
            off = tgt - pos[e]
            dist = k_len(off)
            uv = wp.vec3(off[0] / dist, off[1] / dist, off[2] / dist) if dist != 0.0 else off
            idv = wp.vec3(uv[0] / dist, uv[1] / dist, uv[2] / dist)
            v = v + wp.vec3(idv[0] * (str_v * 25.0), 0.0, idv[2] * (str_v * 25.0))
            vel[e] = v
        elif ck == CMD_MZ:
            str_v = wheel_cmd_params[e, 0]
            v = wp.vec3((wheel_cmd_params[e, 1] - pos[e][0]) * str_v, 0.0, (wheel_cmd_params[e, 3] - pos[e][2]) * str_v)
            vel[e] = v
            _begin_road_action(e, 16, 3000, i32, boost_time)
        elif ck == CMD_BS:
            str_v = wheel_cmd_params[e, 0]
            spd = k_len(v)
            cdir = wp.vec3(v[0] / spd, v[1] / spd, v[2] / spd) if spd > 0.0 else wp.vec3(0.0, 0.0, 0.0)
            wa = wheel_aux[e]
            wanted = wp.vec3(wa[0] * str_v, wa[1] * str_v, wa[2] * str_v)
            cur = wp.vec3((cdir[0] * str_v) * 0.699999988079071, (cdir[1] * str_v) * 0.699999988079071, (cdir[2] * str_v) * 0.699999988079071)
            force = wanted - cur
            _begin_road_action(e, 13, 1000, i32, boost_time)

        rc = num[N_ROAD_COOLDOWN, e]
        rc = (rc - seconds) if seconds <= rc else 0.0
        num[N_ROAD_COOLDOWN, e] = rc
        if rc == 0.0:
            if ck == CMD_JM:
                vert = wheel_cmd_params[e, 0]
                dir_m = wheel_cmd_params[e, 1]
                wa = wheel_aux[e]
                v = v + wp.vec3(wa[0] * dir_m, vert + wa[1] * dir_m, wa[2] * dir_m)
                vel[e] = v
                num[N_ROAD_COOLDOWN, e] = JUMP_COOLDOWN
                _begin_road_action(e, 14, 1000, i32, boost_time)
                request_motion_mode_gpu(e, 0, 6, up, staged_f, num, i32)
            elif ck == CMD_DJ:
                v = wp.vec3(wheel_cmd_params[e, 0], wheel_cmd_params[e, 1], wheel_cmd_params[e, 2])
                vel[e] = v
                num[N_ROAD_COOLDOWN, e] = JUMP_COOLDOWN
                _begin_road_action(e, 15, 1000, i32, boost_time)
                request_motion_mode_gpu(e, 0, 6, up, staged_f, num, i32)

        if wheel_surf_code[e] == SURF_BCHARGE:
            lim = wp.max(tuning.drift_max_gauge, 1.0)
            num[N_COMMITTED_GAUGE, e] = wp.min(lim, num[N_COMMITTED_GAUGE, e] + 1.600000023841858)

    elif full3d == 0:
        gd = num[N_GRAVITY_DIVISOR, e]
        gv = gravity[e]
        force = wp.vec3(
            force[0] + (gv[0] * tuning.mass) / gd,
            force[1] + (gv[1] * tuning.mass) / gd,
            force[2] + (gv[2] * tuning.mass) / gd,
        )
        torque = wp.vec3(torque[0] - av[0] * 30.0, torque[1] - av[1] * 30.0, torque[2] - av[2] * 30.0)
        mm = i32[I_MOTION_MODE, e]
        if flg[F_FREE_ORIENT_LATCH, e] != 0 or mm == 4 or mm == 6:
            if u[1] < 0.5:
                corr = (1.0 - u[1]) * (90.0 if r[1] > 0.0 else -90.0)
                torque = wp.vec3(torque[0], torque[1], torque[2] - corr)
            if f[1] > 0.5:
                torque = wp.vec3(torque[0] + (f[1] + 1.0) * 90.0, torque[1], torque[2])
            elif f[1] < -0.5:
                torque = wp.vec3(torque[0] - (1.0 - f[1]) * 90.0, torque[1], torque[2])
        flg[F_ACTIVE_DRIFT, e] = 0
        flg[F_ONE_SUBSTEP_DRIFT, e] = 0
        flg[F_TRIGGER_PHASE, e] = 0
        num[N_STEERING_ENVELOPE, e] = 0.0

    # 7. updateTachometerIncGauge
    gmax = wp.max(tuning.drift_max_gauge, 1.0)
    inc_g = (
        tuning.charge_boost_by_speed != 0.0
        and gmax != 1.0
        and (full3d != 0 or flg[F_CONTACT_WORKING, e] != 0)
        and i32[I_PHYSICS_STATE, e] == 0
        and flg[F_DRIFT_GAUGE_WINDOW, e] == 0
        and num[N_CACHED_DISPLAY_KMH, e] >= tuning.auto_charge_low_speed
    )
    flg[F_TACH_INC_GAUGE, e] = 1 if inc_g else 0

    # 8. applyVelocityDrag
    af = tuning.air_friction
    ld = wp.vec3(-v[0] * af, -v[1] * af, -v[2] * af)
    ad = wp.vec3(-av[0] * af, -av[1] * af, -av[2] * af)
    if full3d != 0 or grounded != 0:
        rf = wheel_road_factor[e]
        spd = k_len(v)
        l_df = num[N_LIVE_DRAG_FACTOR, e]
        ds = num[N_DRAG_SCALE, e]
        cds = num[N_CATCHUP_DRAG_SCALE, e]
        scx = ((((v[0] * spd) * l_df) * ds) * cds) * rf
        scy = ((((v[1] * spd) * l_df) * ds) * cds) * rf
        scz = ((((v[2] * spd) * l_df) * ds) * cds) * rf
        ld = wp.vec3(ld[0] - scx, ld[1] - scy, ld[2] - scz)
    force = force + ld
    torque = torque + ad

    # 9. integrateVehicleVelocity
    force = force + extra_f[e]
    if not (wp.isfinite(force[0]) and wp.isfinite(force[1]) and wp.isfinite(force[2])):
        v = wp.vec3(0.0, 0.0, 0.0)
    mass = tuning.mass
    v = wp.vec3(
        v[0] + (force[0] / mass) * seconds,
        v[1] + (force[1] / mass) * seconds,
        v[2] + (force[2] / mass) * seconds,
    )
    vel[e] = v
    inv_i = 12.0 / mass
    iv = wp.vec3(inv_i * av[0], inv_i * av[1], inv_i * av[2])
    gt = k_cross(av, iv)
    ac = wp.vec3((inv_i * (torque[0] - gt[0])) * seconds, (inv_i * (torque[1] - gt[1])) * seconds, (inv_i * (torque[2] - gt[2])) * seconds)
    ang[e] = av + ac
    sub_force[e] = force
    sub_torque[e] = torque

    # 10. updateInstantAccelerationCharge
    icap = tuning.inst_accel_gauge_length
    if icap > 0.0:
        if flg[F_INSTANT_ACCEL_ACTIVE, e] != 0:
            ig = wp.max(0.0, num[N_INSTANT_GAUGE, e] - 1000.0 * seconds)
            num[N_INSTANT_GAUGE, e] = ig
            if not (ig > 0.0):
                flg[F_INSTANT_ACCEL_ACTIVE, e] = 0
        elif num[N_CACHED_DISPLAY_KMH, e] >= tuning.auto_charge_low_speed:
            ps = i32[I_PHYSICS_STATE, e]
            rate = tuning.charge_inst_by_grip if ps == 0 else tuning.charge_inst_by_boost
            if ps != 0 and flg[F_CHARGER_ENABLED, e] != 0 and flg[F_CHARGER_ACTIVE, e] != 0:
                rate = rate + tuning.charge_inst_by_boost_added
            num[N_INSTANT_GAUGE, e] = wp.min(icap, num[N_INSTANT_GAUGE, e] + (rate * seconds) * icap)

    # 11. accumulateDriftCharge
    if tuning.grip_race_mode == 0 and (grounded != 0 or full3d != 0) and flg[F_DRIFT_GAUGE_WINDOW, e] != 0 and num[N_LOCAL_FWD_SPEED, e] >= 0.0:
        if tuning.drift_max_gauge == 1.0:
            num[N_PENDING_GAUGE, e] = 1.0
        else:
            lrs = num[N_LOCAL_RIGHT_SPEED, e]
            chg = (lrs * lrs) * seconds
            if full3d != 0:
                chg = chg * 2.0
            dge = num[N_DRIFT_GAUGE_ELAPSED, e] + seconds
            num[N_DRIFT_GAUGE_ELAPSED, e] = dge
            wchg = float(0.0)
            if dge < 0.2:
                wchg = 3.0 * chg
            elif dge < 0.5:
                wchg = 1.5 * chg
            else:
                wchg = chg / (2.0 * dge)
            if flg[F_CHARGER_ENABLED, e] != 0 and flg[F_CHARGER_ACTIVE, e] != 0:
                wchg = wchg * tuning.drift_gauge_factor
            num[N_PENDING_GAUGE, e] = num[N_PENDING_GAUGE, e] + wchg

    # 12. accumulateSpeedCharge
    if flg[F_TACH_INC_GAUGE, e] != 0:
        num[N_DRIFT_GAUGE_ELAPSED, e] = num[N_DRIFT_GAUGE_ELAPSED, e] + seconds
        cr = tuning.charge_boost_by_speed
        if flg[F_CHARGER_ENABLED, e] != 0 and flg[F_CHARGER_ACTIVE, e] != 0:
            cr = cr + tuning.charge_boost_by_speed_added
        gain = seconds * cr
        if full3d != 0:
            gain = gain * 2.0
        upd = num[N_COMMITTED_GAUGE, e] + gain
        num[N_COMMITTED_GAUGE, e] = gmax if upd >= gmax else upd

    # 13. advanceResetGaugeRefill
    _advance_reset_refill(e, seconds, i32[I_CURRENT_UPDATE_MS, e], tuning, num, i32)


# ---------------------------------------------------------------------------
# S3a: Ordered Static OBB Collision + Primary Auto-Reset Timers
# ---------------------------------------------------------------------------

@wp.kernel
def s3a_static_obb_kernel(
    seconds: float,
    tuning: VehicleTuning,
    mesh_all_id: wp.uint64,
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_obb_ignored: wp.array(dtype=wp.uint8),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    snap_forward: wp.array(dtype=float),
    snap_raw_steer: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    sub_full3d: wp.array(dtype=int),
    sub_high_hit: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    obb_win_tris: wp.array2d(dtype=int),
    obb_win_keys: wp.array2d(dtype=wp.uint64),
    overflow_counter: wp.array(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    if sub_full3d[e] != 0:
        return

    # vel += wheel_surf_vel (frame-pipeline.ts:183)
    vel[e] = vel[e] + wheel_surf_vel[e]

    voff = (0.4000000059604645 * tuning.raw_height) if tuning.raw_height > 1.0 else tuning.raw_height
    u = up[e]
    r = right[e]
    f = fwd[e]
    p = pos[e]
    box_c = p + wp.vec3(u[0] * voff, u[1] * voff, u[2] * voff)
    half_ext = wp.vec3(
        tuning.raw_half_width * tuning.scale_x,
        tuning.raw_half_length * tuning.scale_y,
        0.699999988079071 * voff,
    )

    resp_hit = int(0)
    low_hit = int(0)
    cursor_key = wp.uint64(0)
    has_cursor = int(0)
    more = int(1)
    in_fwd = snap_forward[e]
    raw_steer = snap_raw_steer[e]

    while more != 0:
        win = collect_ordered_obb_window(
            mesh_all_id, tri_verts, tri_obb_ignored,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris,
            box_c, r, f, u, half_ext,
            cursor_key, has_cursor, e, obb_win_tris, obb_win_keys, overflow_counter,
        )
        cnt = win[0]
        more = win[1]
        for idx in range(cnt):
            ti = obb_win_tris[e, idx]
            nrm = tri_normals[ti]
            v = vel[e]
            inc_spd = k_dot(nrm, v)
            if inc_spd >= 0.0:
                continue
            inc = nrm * inc_spd
            lat = v - inc
            resp_hit = 1
            num[N_STEERING_ENVELOPE, e] = 0.0
            if nrm[1] > 0.6499999761581421 or flg[F_MR_CONTACT, e] != 0 or flg[F_HW_CONTACT, e] != 0:
                reb = 0.699999988079071 * wp.abs(k_dot(fwd[e], nrm))
                vel[e] = lat - inc * reb
                num[N_COLL_RESP_MAG_B6C, e] = k_len(inc)
                _apply_high_ang_inline(e, nrm, up, right, fwd, ang)
                sub_high_hit[e] = 1
                continue

            low_hit = 1
            if flg[F_RACE_MOTION_LOCKED, e] == 0:
                now_u = wp.uint32(i32[I_CURRENT_UPDATE_MS, e])
                canc = i32[I_RESULT_CRASH_MS, e]
                if canc == -1 or (now_u - wp.uint32(canc)) > wp.uint32(2000):
                    i32[I_RESULT_CRASH_CNT, e] = i32[I_RESULT_CRASH_CNT, e] + 1
                    i32[I_RESULT_CRASH_MS, e] = i32[I_CURRENT_UPDATE_MS, e]
            _preserve_drift_gauge_inline(e, 1, tuning, num, flg)

            imp = k_len(inc)
            if imp > 10.0:
                flg[F_STRONG_LATERAL_COLL, e] = 1
            flg[F_COLL_MOTION_HIT, e] = 1
            num[N_COLL_MOTION_STRENGTH, e] = wp.max(num[N_COLL_MOTION_STRENGTH, e], imp)
            num[N_COLL_AUDIO_STRENGTH, e] = wp.max(num[N_COLL_AUDIO_STRENGTH, e], imp)

            sspd = k_len(lat)
            lrec = wp.min(1.5 * imp, 0.6000000238418579 * sspd)
            sdir = wp.vec3(lat[0] / sspd, lat[1] / sspd, lat[2] / sspd) if sspd > 0.0 else wp.vec3(0.0, 0.0, 0.0)
            recoil = inc * (-1.5) - sdir * lrec
            recoil = wp.vec3(recoil[0], 0.0, recoil[2])

            if (
                k_dot(v, v) < 100.0
                and flg[F_ACTIVE_DRIFT, e] == 0
                and wheel_grounded[e] != 0
                and in_fwd == 1.0
                and (raw_steer == 1.0 or raw_steer == -1.0)
            ):
                bw = wp.vec3(-fwd[e][0], -fwd[e][1], -fwd[e][2])
                bln = k_len(bw)
                bdir = wp.vec3(bw[0] / bln, bw[1] / bln, bw[2] / bln)
                align = k_dot(nrm, bdir)
                r_st = right[e] * raw_steer
                tamp = float(0.0)
                if k_dot(nrm, r_st) >= 0.0:
                    tamp = (align * align) * align
                else:
                    align = 2.0 - align
                    tamp = wp.max(align, 1.5)
                sscale = (3.0 * align) + 1.0
                idir = wp.vec3(inc[0] / imp, inc[1] / imp, inc[2] / imp)
                recoil = recoil - idir * sscale
                recoil = recoil + (right[e] * sscale) * raw_steer
                av = ang[e]
                ang[e] = wp.vec3(av[0], av[1] + ((6.0 * tamp) + 2.0) * raw_steer, av[2])
                num[N_STEER_COLL_AUDIO_GAIN, e] = (wp.max(align, 1.0) * 0.30000001192092896) + 0.10000000149011612

            vel[e] = v + recoil
            _apply_wall_ang_inline(e, nrm, vel, right, fwd, ang)

        if more != 0 and cnt > 0:
            cursor_key = obb_win_keys[e, cnt - 1]
            has_cursor = 1
        else:
            more = int(0)

    if resp_hit == 0 or low_hit == 0:
        num[N_AUTO_RESET_LOW_TIME, e] = 0.0
    else:
        lt = num[N_AUTO_RESET_LOW_TIME, e] + seconds
        if lt > 1.0:
            flg[F_AUTO_RESET_REQ, e] = 1
        num[N_AUTO_RESET_LOW_TIME, e] = lt
    if resp_hit == 0 or low_hit != 0:
        num[N_AUTO_RESET_HIGH_TIME, e] = 0.0
    else:
        ht = num[N_AUTO_RESET_HIGH_TIME, e] + seconds
        if ht > 1.0:
            flg[F_AUTO_RESET_REQ, e] = 1
        num[N_AUTO_RESET_HIGH_TIME, e] = ht


# ---------------------------------------------------------------------------
# S3b: Supplemental 4-Corner Wheel Recovery + Slip Alignment
# ---------------------------------------------------------------------------

@wp.kernel
def s3b_wheel_recovery_and_slip_kernel(
    num_wheels: int,
    tuning: VehicleTuning,
    has_obstacles: int,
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
    tri_rail_id: wp.array(dtype=int),
    tri_road_cmd_kind: wp.array(dtype=int),
    tri_road_cmd_params: wp.array2d(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_ids: wp.array(dtype=wp.uint64),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    sub_full3d: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    wheel_hit: wp.array2d(dtype=int),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    if sub_full3d[e] != 0:
        return

    if wheel_grounded[e] != 0:
        contacts = wheel_hit[0, e] + wheel_hit[1, e] + wheel_hit[2, e] + wheel_hit[3, e]
        if contacts > 0 and contacts < 4:
            p = pos[e]
            r = right[e]
            f = fwd[e]
            u = up[e]
            down2 = wp.vec3(0.0, -2.0, 0.0)
            for w in range(num_wheels):
                if wheel_hit[w, e] != 0:
                    continue
                ws = _wheel_side_sign(w)
                fs = _wheel_fwd_sign(w)
                ro = p + wp.vec3(
                    ((r[0] * tuning.raw_half_width) * ws) * WIDTH_INSET,
                    ((r[1] * tuning.raw_half_width) * ws) * WIDTH_INSET,
                    ((r[2] * tuning.raw_half_width) * ws) * WIDTH_INSET,
                )
                ro = ro + wp.vec3(
                    ((f[0] * tuning.raw_half_length) * fs) * WIDTH_INSET,
                    ((f[1] * tuning.raw_half_length) * fs) * WIDTH_INSET,
                    ((f[2] * tuning.raw_half_length) * fs) * WIDTH_INSET,
                )
                ro = ro + wp.vec3(u[0] * WHEEL_HEIGHT, u[1] * WHEEL_HEIGHT, u[2] * WHEEL_HEIGHT)
                ro = wp.vec3(ro[0], ro[1] + 1.0, ro[2])
                rh = world_ray_query(
                    e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                    tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
                    tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
                    cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
                    has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
                    obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
                    obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
                    ro, down2, 0,
                )
                if rh.hit != 0:
                    contacts += 1
            if contacts == 4:
                v = vel[e]
                vel[e] = wp.vec3(v[0], v[1] + RESTORED_VY, v[2])

    if flg[F_FORWARD_ONE_SHOT, e] != 0 and wheel_surf_code[e] == SURF_SLIP and num[N_DRIFT_B44, e] > 0.0:
        tang = _cross_road_space(right[e], wheel_avg_norm[e])
        v = vel[e]
        mag = k_len(v)
        vel[e] = wp.vec3(
            v[0] * 0.5 + (tang[0] * mag) * 0.5,
            v[1] * 0.5 + (tang[1] * mag) * 0.5,
            v[2] * 0.5 + (tang[2] * mag) * 0.5,
        )
    flg[F_FORWARD_ONE_SHOT, e] = 0


# ---------------------------------------------------------------------------
# S4: Orientation Integration, Collision Gauge Owners, -surfaceVelocity, Drift
# ---------------------------------------------------------------------------

@wp.kernel
def s4_orientation_and_post_substep_kernel(
    seconds: float,
    tuning: VehicleTuning,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    sub_full3d: wp.array(dtype=int),
    sub_low_hit: wp.array(dtype=int),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return

    if sub_full3d[e] != 0:
        integrate_rail_orientation_gpu(
            e, seconds, pos, vel, ang, right, fwd, up, i32,
            rail_frame_0, rail_frame_1, rail_frame_2, rail_rel_0, rail_rel_1, rail_rel_2,
        )
    else:
        p = pos[e]
        v = vel[e]
        pos[e] = wp.vec3(p[0] + v[0] * seconds, p[1] + v[1] * seconds, p[2] + v[2] * seconds)
        av = ang[e]
        if _visual_scale_mode_inline(vis_scale_a[e]) == 1:
            av = wp.vec3(0.0, av[1], 0.0)
            ang[e] = av
        mm = i32[I_MOTION_MODE, e]
        free_o = 1 if (flg[F_FREE_ORIENT_LATCH, e] != 0 or mm == 4 or mm == 6) else 0
        orig_m = body_basis_matrix(right[e], fwd[e], up[e])
        for attempt in range(5):
            cand = integrate_orientation_f32(orig_m, ang_vel_route_basis(av), seconds)
            if free_o != 0 or cand[2, 2] >= 0.5 or attempt == 4:
                right[e] = basis_right(cand)
                fwd[e] = basis_forward(cand)
                up[e] = basis_up(cand)
                break
            if attempt < 3:
                av = wp.vec3(av[0] * 0.10000000149011612, av[1], av[2] * 0.10000000149011612)
            else:
                av = wp.vec3(0.0, av[1], 0.0)
            ang[e] = av

        if flg[F_COLL_MOTION_HIT, e] != 0 or sub_low_hit[e] != 0:
            now = i32[I_CURRENT_UPDATE_MS, e]
            now_u = wp.uint32(now)
            kmh = num[N_CACHED_DISPLAY_KMH, e]
            wcd = tuning.wall_coll_cooldown_ms
            cap = wp.max(tuning.drift_max_gauge, 1.0)
            if (
                wcd != 0
                and kmh >= tuning.wall_coll_min_vel_bound
                and cap != 1.0
                and i32[I_WALL_COLL_MS, e] == 0
                and now_u > (wp.uint32(i32[I_RESET_REFILL_MS, e]) + wp.uint32(wcd))
            ):
                i32[I_RESET_REFILL_MS, e] = 0
                i32[I_WALL_COLL_MS, e] = now
            icd = tuning.inst_accel_cooldown_ms
            if (
                icd != 0
                and tuning.inst_accel_gauge_length > 0.0
                and kmh >= tuning.inst_accel_min_vel_bound
                and i32[I_INST_WALL_COLL_MS, e] == 0
                and now_u > (wp.uint32(i32[I_INST_WALL_COOL_MS, e]) + wp.uint32(icd))
            ):
                i32[I_INST_WALL_COOL_MS, e] = 0
                i32[I_INST_WALL_COLL_MS, e] = now

        vel[e] = vel[e] - wheel_surf_vel[e]

    drifting = 1 if (flg[F_ACTIVE_DRIFT, e] != 0 or num[N_DRIFT_DECAY, e] > 0.0 or flg[F_ONE_SUBSTEP_DRIFT, e] != 0) else 0
    state_drifting[e] = drifting
    drift_time[e] = (drift_time[e] + seconds) if drifting != 0 else 0.0
    if drifting == 0:
        drift_dir[e] = 0
    num[N_LANDING_SHOCK_STRENGTH, e] = wp.max(num[N_LANDING_SHOCK_STRENGTH, e], num[N_COLL_RESP_MAG_B6C, e])


# ---------------------------------------------------------------------------
# Substep Launcher (runs all 8 slices of a 16ms tick; skips unused feature kernels)
# ---------------------------------------------------------------------------

def launch_substeps(state: WarpSimState, tick_ms: int = 16, stream=None) -> None:
    sc = state.scene
    has_obs = 1 if state.n_anim > 0 else 0
    has_spec = sc.has_special
    has_rails = sc.has_rails
    n_slices = max(1, int(tick_ms) // 2)
    sec = float(0.0020000000949949026)

    for _ in range(n_slices):
        wp.launch(
            s1a_timers_kernel,
            dim=state.B,
            block_dim=128,
            inputs=[
                sec, state.active_in_decision, state.done_code,
                state.sub_full3d, state.sub_low_hit, state.sub_high_hit,
                state.num, state.i32, state.flg, state.boost_time,
            ],
            device=state.device,
            stream=stream,
        )
        if has_spec:
            launch_special_road(state, stream=stream)
        wp.launch(
            s1b_wheels_kernel,
            dim=state.B,
            block_dim=64,
            inputs=[
                4, state.tuning, has_obs, sc.physics_ray_mode,
                sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
                sc.wp_verts, sc.tri_normals, sc.tri_aux, sc.tri_surface_code, sc.tri_road_factor,
                sc.tri_rail_id, sc.tri_road_cmd_kind, sc.tri_road_cmd_params,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                state.obs_active_count, state.obs_active_anim, sc.anim_mesh_start, sc.anim_mesh_count,
                sc.obs_mesh_ids, sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx,
                sc.obs_local_verts, state.obs_snap_mat, state.obs_snap_inv_mat,
                state.obs_snap_norm, state.obs_snap_motion,
                state.active_in_decision, state.done_code,
                state.pos, state.vel, state.right, state.fwd, state.up,
                state.staged_f, state.staged_t, state.sub_force, state.sub_torque,
                state.sub_full3d, state.vis_scale_a,
                state.wheel_hit, state.wheel_comp, state.wheel_delta, state.wheel_norm,
                state.wheel_avg_norm, state.wheel_surf_vel, state.wheel_aux,
                state.wheel_grounded, state.wheel_obs_hit, state.wheel_surf_code,
                state.wheel_road_factor, state.wheel_rail_id, state.wheel_cmd_kind, state.wheel_cmd_params,
                state.num, state.i32, state.flg,
                state.rail_rel_0, state.rail_rel_1, state.rail_rel_2,
            ],
            device=state.device,
            stream=stream,
        )
        if has_rails:
            launch_rail_dynamics(state, sec, stream=stream)
        wp.launch(
            s2_pre_collision_dynamics_kernel,
            dim=state.B,
            block_dim=128,
            inputs=[
                sec, state.tuning, state.active_in_decision, state.done_code,
                state.snap_forward, state.snap_reverse, state.snap_raw_steer,
                state.pos, state.vel, state.ang, state.right, state.fwd, state.up,
                state.gravity, state.special_n, state.staged_f, state.extra_f,
                state.sub_force, state.sub_torque, state.sub_full3d,
                state.wheel_hit, state.wheel_comp, state.wheel_delta, state.wheel_norm,
                state.wheel_avg_norm, state.wheel_aux, state.wheel_grounded,
                state.wheel_surf_code, state.wheel_road_factor, state.wheel_cmd_kind, state.wheel_cmd_params,
                state.num, state.i32, state.flg, state.boost_time, state.moto_pres,
            ],
            device=state.device,
            stream=stream,
        )
        if has_rails:
            launch_rail_transitions(state, sec, high_hit_only=0, stream=stream)
        wp.launch(
            s3a_static_obb_kernel,
            dim=state.B,
            block_dim=64,
            inputs=[
                sec, state.tuning,
                sc.mesh_all.id, sc.wp_verts, sc.tri_normals, sc.tri_obb_ignored,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h, sc.cell_offsets, sc.cell_tris,
                state.active_in_decision, state.done_code, state.snap_forward, state.snap_raw_steer,
                state.pos, state.vel, state.ang, state.right, state.fwd, state.up,
                state.wheel_surf_vel, state.wheel_grounded, state.sub_full3d, state.sub_high_hit,
                state.num, state.i32, state.flg,
                state.obb_win_tris, state.obb_win_keys, state.overflow_counter,
            ],
            device=state.device,
            stream=stream,
        )
        if has_obs != 0:
            launch_obstacle_obb(state, sec, stream=stream)
        if has_rails:
            launch_rail_transitions(state, sec, high_hit_only=1, stream=stream)
        wp.launch(
            s3b_wheel_recovery_and_slip_kernel,
            dim=state.B,
            block_dim=64,
            inputs=[
                4, state.tuning, has_obs, sc.physics_ray_mode,
                sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
                sc.wp_verts, sc.tri_normals, sc.tri_aux, sc.tri_surface_code, sc.tri_road_factor,
                sc.tri_rail_id, sc.tri_road_cmd_kind, sc.tri_road_cmd_params,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                state.obs_active_count, state.obs_active_anim, sc.anim_mesh_start, sc.anim_mesh_count,
                sc.obs_mesh_ids, sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx,
                sc.obs_local_verts, state.obs_snap_mat, state.obs_snap_inv_mat,
                state.obs_snap_norm, state.obs_snap_motion,
                state.active_in_decision, state.done_code, state.sub_full3d,
                state.pos, state.vel, state.right, state.fwd, state.up,
                state.wheel_hit, state.wheel_avg_norm, state.wheel_grounded, state.wheel_surf_code,
                state.num, state.flg,
            ],
            device=state.device,
            stream=stream,
        )
        wp.launch(
            s4_orientation_and_post_substep_kernel,
            dim=state.B,
            block_dim=128,
            inputs=[
                sec, state.tuning, state.active_in_decision, state.done_code,
                state.pos, state.vel, state.ang, state.right, state.fwd, state.up,
                state.vis_scale_a, state.wheel_surf_vel, state.sub_full3d, state.sub_low_hit,
                state.rail_frame_0, state.rail_frame_1, state.rail_frame_2,
                state.rail_rel_0, state.rail_rel_1, state.rail_rel_2,
                state.num, state.i32, state.flg,
                state.state_drifting, state.drift_time, state.drift_dir,
            ],
            device=state.device,
            stream=stream,
        )
