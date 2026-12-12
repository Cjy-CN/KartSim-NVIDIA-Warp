"""NVIDIA Warp frame-begin (k0) and frame-end (k4) kernels:
  - 7-key digital edge dispatch (DrivingInputAccumulator + tapDualBooster assist)
  - Driving commands (drift-start/stop, normal/team/dual/race/instant boost, exceed)
  - Frame pre/post lifecycle (jump surface tuning, event gravity/scale, visual squash,
    charger, dual booster, team gauge, wall collision settlement, nitro card minting,
    and KartAnimation transformation clip state machine).
"""

from __future__ import annotations

import warp as wp

from .spatial import PHYSICS_OPTIONS, k_dot
from .state import (
    DONE_NONE,
    F_ACTIVE_DRIFT,
    F_CHARGER_ACTIVE,
    F_CHARGER_ENABLED,
    F_COLL_MOTION_HIT,
    F_CONTACT_WORKING,
    F_DELAYED_DRIFT_REQ,
    F_DRIFT_TAIL_LATCH,
    F_DUAL_ACTIVE_LOCKED,
    F_DUAL_BOOSTER_TEAM,
    F_FORWARD_ONE_SHOT,
    F_FULL_PHYSICS_BYPASS,
    F_INSTANT_ACCEL_ACTIVE,
    F_LANDING_TRIGGER,
    F_OBS_SUPPRESS_LATCH,
    F_PRESS_PROTECTED,
    F_RACE_MOTION_LOCKED,
    F_TEAM_FULL_PENDING,
    F_TRIGGER_PHASE,
    F_VIS_SCALE_RESTORE,
    I_ANIMATION_SLOT,
    I_CHARGER_ACTIVATIONS,
    I_CHARGER_EXPIRY_MS,
    I_CHARGER_PENDING,
    I_CHARGER_USES,
    I_CURRENT_UPDATE_MS,
    I_DUAL_MODE,
    I_DUAL_STATE,
    I_EVENT_SCALE_DUR,
    I_EVENT_SCALE_MODE,
    I_EVENT_SCALE_MS,
    I_GRAVITY_ANCHOR_MS,
    I_INST_WALL_COLL_MS,
    I_INST_WALL_COOL_MS,
    I_OBS_SUPPRESS_MS,
    I_PHYSICS_STATE,
    I_PRESS_STATE,
    I_RESET_REFILL_MS,
    I_RESULT_BOOST_CNT,
    I_STATE_REM_MS,
    I_TEAM_GAUGE_TICK_MS,
    I_TEAM_SETTLED_MS,
    I_TEAM_SLOT_END_MS,
    I_VIS_SCALE_MS,
    I_WALL_COLL_MS,
    KEY_BOOST,
    KEY_DOWN,
    KEY_DRIFT,
    KEY_EXCEED,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_UP,
    N_BODY_SPEED,
    N_CACHED_DISPLAY_KMH,
    N_CHARGER_DUR_SCALE,
    N_COLL_MOTION_STRENGTH,
    N_COMMITTED_GAUGE,
    N_CURRENT_REVERSE_SNAP,
    N_DRIFT_B44,
    N_DRIFT_B50,
    N_DRIFT_DECAY,
    N_DUAL_READY_REM_MS,
    N_GRAVITY_DIVISOR,
    N_INSTANT_GAUGE,
    N_INSTANT_WALL_PRE_KMH,
    N_LANDING_SHOCK_STRENGTH,
    N_LIVE_DRAG_FACTOR,
    N_LIVE_FORWARD_ACCEL,
    N_LOCAL_FWD_SPEED,
    N_RESET_REFILL_INITIAL,
    N_RESET_REFILL_REMAINING,
    N_ROAD_TRANSIENT,
    N_TEAM_GAUGE_CHARGE,
    N_TEAM_GAUGE_VALUE,
    N_WALL_COLL_PRE_KMH,
    SURF_DIRT,
    SURF_JUMP,
    VehicleTuning,
    WarpSimState,
)


wp.set_module_options(PHYSICS_OPTIONS)


# ---------------------------------------------------------------------------
# Booster & Dual-Booster Helpers (mirrors client/src/driving/booster-state.ts)
# ---------------------------------------------------------------------------

@wp.func
def _boost_seconds(milliseconds: int) -> float:
    # Node multiplies integer milliseconds by 0.001 in double before the
    # float32 readout. Dividing by exact 1000 avoids rounding 0.001 first.
    return float(milliseconds) / 1000.0


@wp.func
def _count_nitro_slots(
    e: int,
    slot_cnt: int,
    speed_slots: wp.array2d(dtype=int),
) -> int:
    c = int(0)
    for k in range(slot_cnt):
        s = speed_slots[k, e]
        if s == 6 or s == 14:
            c += 1
    return c


@wp.func
def _refresh_dual_ready(
    e: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
) -> wp.vec2i:
    """Returns vec2i(valid, remaining_ms). valid == 0 means undefined."""
    if tuning.dual_booster_enabled == 0:
        num[N_DUAL_READY_REM_MS, e] = 0.0
        return wp.vec2i(0, 0)
    ps = i32[I_PHYSICS_STATE, e]
    if flg[F_DUAL_ACTIVE_LOCKED, e] != 0 and (ps == 3 or ps == 4):
        i32[I_DUAL_STATE, e] = 4
        i32[I_DUAL_MODE, e] = 0
        num[N_DUAL_READY_REM_MS, e] = 0.0
        return wp.vec2i(0, 0)
    team = int(1) if ps == 4 else int(0)
    if ps != 3 and team == 0:
        num[N_DUAL_READY_REM_MS, e] = 0.0
        st = 0 if ps == 0 else 1
        i32[I_DUAL_STATE, e] = st
        if i32[I_DUAL_MODE, e] == 1:
            i32[I_DUAL_MODE, e] = 0
        return wp.vec2i(0, 0)

    dur = tuning.team_booster_time if team != 0 else tuning.normal_booster_time
    if dur < 0:
        dur = 0
    elapsed = dur - i32[I_STATE_REM_MS, e]
    tick = float(dur) / 100.0
    mn = int(wp.trunc(tick * float(tuning.dual_tick_min)))
    mx = int(wp.trunc(tick * float(tuning.dual_tick_max)))

    # classifyVehicleDualBoosterReady
    cls = int(0)
    if elapsed > mx + 50:
        cls = 3
    elif elapsed < mn:
        cls = 2
    elif tuning.dual_trans_low_speed > num[N_CACHED_DISPLAY_KMH, e]:
        cls = 4
    elif i32[I_DUAL_STATE, e] == 6:
        cls = 6
    else:
        cls = 7 if tuning.dual_boost_auto != 0 else 8

    i32[I_DUAL_STATE, e] = cls
    if cls < 6:
        num[N_DUAL_READY_REM_MS, e] = 0.0
        if i32[I_DUAL_MODE, e] == 1:
            i32[I_DUAL_MODE, e] = 0
        return wp.vec2i(0, 0)
    i32[I_DUAL_MODE, e] = 1
    rem = mx - elapsed
    num[N_DUAL_READY_REM_MS, e] = float(rem if rem > 0 else 0)
    return wp.vec2i(1, rem)


@wp.func
def _start_normal_booster(
    e: int,
    fwd_in: float,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
):
    ps = i32[I_PHYSICS_STATE, e]
    if (ps != 0 and ps != 18) or fwd_in <= 0.0:
        return
    if speed_slot_disabled[0, e] != 0:
        return
    first = speed_slots[0, e]
    team_b = int(1) if (first == 14 and tuning.team_booster != 0) else int(0)
    if first != 6 and team_b == 0:
        return
    sc = tuning.speed_slot_count
    for k in range(sc - 1):
        speed_slots[k, e] = speed_slots[k + 1, e]
        speed_slot_disabled[k, e] = speed_slot_disabled[k + 1, e]
    speed_slots[sc - 1, e] = -1
    speed_slot_disabled[sc - 1, e] = 0
    nitro[e] = _count_nitro_slots(e, sc, speed_slots)

    dur = tuning.team_booster_time if team_b != 0 else tuning.normal_booster_time
    if dur < 0:
        dur = 0
    i32[I_PHYSICS_STATE, e] = 4 if team_b != 0 else 3
    flg[F_DUAL_ACTIVE_LOCKED, e] = 0
    i32[I_STATE_REM_MS, e] = dur
    boost_time[e] = _boost_seconds(dur)

    if flg[F_RACE_MOTION_LOCKED, e] == 0:
        i32[I_RESULT_BOOST_CNT, e] = i32[I_RESULT_BOOST_CNT, e] + 1
        uses = i32[I_CHARGER_USES, e] + 1
        i32[I_CHARGER_USES, e] = uses
        if flg[F_CHARGER_ENABLED, e] != 0 and flg[F_CHARGER_ACTIVE, e] == 0:
            i32[I_CHARGER_PENDING, e] = i32[I_CHARGER_PENDING, e] + 1
        # activateVehicleCharger
        upc = tuning.charger_use_count
        if (
            flg[F_CHARGER_ENABLED, e] != 0
            and upc > 0
            and uses > 0
            and (uses // upc) > i32[I_CHARGER_ACTIVATIONS, e]
            and wp.uint32(i32[I_CHARGER_EXPIRY_MS, e]) <= wp.uint32(i32[I_CURRENT_UPDATE_MS, e])
            and flg[F_CHARGER_ACTIVE, e] == 0
            and i32[I_CHARGER_PENDING, e] == upc
        ):
            flg[F_CHARGER_ACTIVE, e] = 1
            i32[I_CHARGER_ACTIVATIONS, e] = i32[I_CHARGER_ACTIVATIONS, e] + 1
            i32[I_CHARGER_PENDING, e] = 0
            cdur_f = float(tuning.charger_use_time) * num[N_CHARGER_DUR_SCALE, e]
            cdur = int(wp.trunc(wp.max(1.0, cdur_f)))
            i32[I_CHARGER_EXPIRY_MS, e] = int(wp.uint32(i32[I_CURRENT_UPDATE_MS, e]) + wp.uint32(cdur))


@wp.func
def _arm_dual_booster(
    e: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
):
    ps = i32[I_PHYSICS_STATE, e]
    if ps != 3 and ps != 4:
        return
    res = _refresh_dual_ready(e, tuning, num, i32, flg)
    if res[0] != 0:
        i32[I_DUAL_STATE, e] = 6


@wp.func
def _stop_drift(
    e: int,
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
):
    if (
        wheel_grounded[e] != 0
        and wheel_obs_hit[e] == 0
        and wheel_surf_code[e] == SURF_DIRT
        and flg[F_ACTIVE_DRIFT, e] != 0
        and num[N_ROAD_TRANSIENT, e] <= 0.0
    ):
        sf = num[N_BODY_SPEED, e] / 120.0
        num[N_ROAD_TRANSIENT, e] = 10.0 * (sf * sf)
    flg[F_ACTIVE_DRIFT, e] = 0
    flg[F_DELAYED_DRIFT_REQ, e] = 0


@wp.func
def _update_drift_chord(
    e: int,
    pressed: int,
    tuning: VehicleTuning,
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
    drift_dir: wp.array(dtype=int),
):
    if pressed != 0:
        if acc_raw_drift[e] == 0 or acc_raw_steer[e] == 0 or acc_drift_started[e] != 0:
            return
        acc_drift_started[e] = 1
        acc_derived_drift[e] = 1
        if tuning.grip_race_mode != 0:
            return
        if num[N_DRIFT_DECAY, e] <= 0.0:
            flg[F_ACTIVE_DRIFT, e] = 1
            flg[F_TRIGGER_PHASE, e] = 1
            flg[F_DRIFT_TAIL_LATCH, e] = 1 if num[N_LOCAL_FWD_SPEED, e] > 0.0 else 0
            if flg[F_CONTACT_WORKING, e] == 0:
                flg[F_DELAYED_DRIFT_REQ, e] = 1
        drift_dir[e] = 1 if acc_raw_steer[e] > 0 else -1
    else:
        acc_derived_drift[e] = acc_raw_drift[e]
        if tuning.grip_race_mode != 0:
            return
        _stop_drift(e, wheel_grounded, wheel_obs_hit, wheel_surf_code, num, flg)


@wp.func
def _start_race_booster(
    e: int,
    tuning: VehicleTuning,
    i32: wp.array2d(dtype=int),
    boost_time: wp.array(dtype=float),
):
    if i32[I_PHYSICS_STATE, e] != 0:
        return
    dur = tuning.start_booster_time_speed
    if dur < 0:
        dur = 0
    i32[I_PHYSICS_STATE, e] = 1
    i32[I_STATE_REM_MS, e] = dur
    boost_time[e] = _boost_seconds(dur)


@wp.func
def _advance_reset_refill(
    e: int,
    seconds: float,
    now_ms: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
):
    cd = tuning.wall_coll_cooldown_ms
    rem = num[N_RESET_REFILL_REMAINING, e]
    if cd == 0 or not (rem > 0.0):
        return
    now_u = wp.uint32(now_ms)
    anc_u = wp.uint32(i32[I_RESET_REFILL_MS, e])
    if not (now_u < (anc_u + wp.uint32(cd))):
        num[N_RESET_REFILL_INITIAL, e] = 0.0
        num[N_RESET_REFILL_REMAINING, e] = 0.0
        return
    cap = wp.max(tuning.drift_max_gauge, 1.0)
    amt = float(0.0)
    if not (now_u < (anc_u + wp.uint32(500))):
        amt = rem * cap
        num[N_RESET_REFILL_INITIAL, e] = 0.0
        num[N_RESET_REFILL_REMAINING, e] = 0.0
    else:
        frac = (num[N_RESET_REFILL_INITIAL, e] * seconds) * 2.0
        if frac < rem:
            amt = frac * cap
            num[N_RESET_REFILL_REMAINING, e] = rem - frac
        else:
            amt = rem * cap
            num[N_RESET_REFILL_INITIAL, e] = 0.0
            num[N_RESET_REFILL_REMAINING, e] = 0.0
    num[N_COMMITTED_GAUGE, e] = wp.min(cap, num[N_COMMITTED_GAUGE, e] + amt)


# ---------------------------------------------------------------------------
# Kernel K0: Frame Begin (Input dispatch + advanceVehicleFrame pre-substeps)
# ---------------------------------------------------------------------------

@wp.kernel
def k0_frame_begin_kernel(
    tick_ms: int,
    tuning: VehicleTuning,
    keys_mask: wp.array(dtype=int),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    held_mask: wp.array(dtype=int),
    taps: wp.array(dtype=int),
    acc_left: wp.array(dtype=int),
    acc_right: wp.array(dtype=int),
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_fwd_src: wp.array(dtype=int),
    acc_rev_src: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    snap_forward: wp.array(dtype=float),
    snap_reverse: wp.array(dtype=float),
    snap_steer: wp.array(dtype=float),
    snap_raw_steer: wp.array(dtype=float),
    snap_raw_drift: wp.array(dtype=int),
    snap_derived_drift: wp.array(dtype=int),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    staged_t: wp.array(dtype=wp.vec3),
    sub_force: wp.array(dtype=wp.vec3),
    sub_torque: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    sub_saved_fwd_accel: wp.array(dtype=float),
    sub_saved_drag: wp.array(dtype=float),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    min_repress_ticks: int,
    repress_cd: wp.array2d(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE:
        return

    now = clock_now_ms[e] + tick_ms
    clock_now_ms[e] = now
    sat = start_at_ms[e]

    km = keys_mask[e]
    hm = held_mask[e]

    # 1. Dual-booster assist tap (kartenv.ts tapDualBooster) BEFORE driver keys
    if tuning.dual_boost_assist != 0:
        ps = i32[I_PHYSICS_STATE, e]
        ds = i32[I_DUAL_STATE, e]
        want_boost = 1 if (km & KEY_BOOST) != 0 else 0
        held_boost = 1 if (hm & KEY_BOOST) != 0 else 0
        if (ps == 3 or ps == 4) and ds == 8 and not (want_boost != 0 and held_boost == 0):
            # Both BOOST_TAP and BOOST_RETAP emit exactly one down=true UseItemOrBooster
            fwd_now = float(acc_fwd_src[e])
            _start_normal_booster(
                e, fwd_now, tuning, num, i32, flg, speed_slots, speed_slot_disabled, nitro, boost_time,
            )
            _arm_dual_booster(e, tuning, num, i32, flg)
            taps[e] = taps[e] + 1

    # 1b. Optional per-key release-to-repress cooldown gate (kartenv.ts:554-566)
    if min_repress_ticks > 0 and flg[F_RACE_MOTION_LOCKED, e] == 0:
        eff_km = int(0)
        for k in range(7):
            bit = 1 << k
            prev_h = 1 if (hm & bit) != 0 else 0
            want = 1 if (km & bit) != 0 else 0
            cd = repress_cd[k, e]
            if prev_h == 0 and want != 0 and cd > 0:
                want = 0
            if want != prev_h and want == 0:
                cd = min_repress_ticks
            if want == 0 and cd > 0:
                cd = cd - 1
            repress_cd[k, e] = cd
            if want != 0:
                eff_km = eff_km | bit
        km = eff_km

    # 2. Apply key edges in exact KEY_ORDER: up, down, left, right, drift, boost, exceed
    # (a) UP (Forward)
    w_up = 1 if (km & KEY_UP) != 0 else 0
    h_up = 1 if (hm & KEY_UP) != 0 else 0
    if w_up != h_up:
        acc_fwd_src[e] = w_up
        if w_up != 0:
            flg[F_FORWARD_ONE_SHOT, e] = 1
            if num[N_DRIFT_B50, e] > 0.0 and tuning.grip_race_mode == 0:
                num[N_DRIFT_B50, e] = 0.0
                num[N_DRIFT_B44, e] = (float(tuning.drift_boost_tick) / 1000.0) if tuning.drift_boost_tick != 0 else 0.5
                i32[I_PHYSICS_STATE, e] = 2
                i32[I_STATE_REM_MS, e] = 0
                boost_time[e] = 0.0
        else:
            ps = i32[I_PHYSICS_STATE, e]
            if ps < 13 or ps > 16:
                i32[I_PHYSICS_STATE, e] = 0
                i32[I_STATE_REM_MS, e] = 0
                boost_time[e] = 0.0
        cmd_time = (now - tick_ms) if (tuning.dual_boost_ranking_clock != 0 and now > sat) else now
        if wp.abs(cmd_time - sat) <= 100:
            _start_race_booster(e, tuning, i32, boost_time)

    # (b) DOWN (Reverse)
    w_dn = 1 if (km & KEY_DOWN) != 0 else 0
    h_dn = 1 if (hm & KEY_DOWN) != 0 else 0
    if w_dn != h_dn:
        acc_rev_src[e] = w_dn

    # (c) LEFT (SteerLeft)
    w_lt = 1 if (km & KEY_LEFT) != 0 else 0
    h_lt = 1 if (hm & KEY_LEFT) != 0 else 0
    if w_lt != h_lt:
        if w_lt != 0:
            acc_raw_steer[e] = 1
            acc_left[e] = 1
        else:
            acc_left[e] = 0
            acc_raw_steer[e] = -1 if acc_right[e] != 0 else 0
        _update_drift_chord(
            e, w_lt, tuning, acc_raw_drift, acc_derived_drift, acc_drift_started, acc_raw_steer,
            wheel_grounded, wheel_obs_hit, wheel_surf_code, num, flg, drift_dir,
        )

    # (d) RIGHT (SteerRight)
    w_rt = 1 if (km & KEY_RIGHT) != 0 else 0
    h_rt = 1 if (hm & KEY_RIGHT) != 0 else 0
    if w_rt != h_rt:
        if w_rt != 0:
            acc_raw_steer[e] = -1
            acc_right[e] = 1
        else:
            acc_right[e] = 0
            acc_raw_steer[e] = 1 if acc_left[e] != 0 else 0
        _update_drift_chord(
            e, w_rt, tuning, acc_raw_drift, acc_derived_drift, acc_drift_started, acc_raw_steer,
            wheel_grounded, wheel_obs_hit, wheel_surf_code, num, flg, drift_dir,
        )

    # (e) DRIFT
    w_dr = 1 if (km & KEY_DRIFT) != 0 else 0
    h_dr = 1 if (hm & KEY_DRIFT) != 0 else 0
    if w_dr != h_dr:
        acc_raw_drift[e] = w_dr
        if w_dr == 0:
            acc_drift_started[e] = 0
        _update_drift_chord(
            e, w_dr, tuning, acc_raw_drift, acc_derived_drift, acc_drift_started, acc_raw_steer,
            wheel_grounded, wheel_obs_hit, wheel_surf_code, num, flg, drift_dir,
        )

    # (f) BOOST (UseItemOrBooster)
    w_bo = 1 if (km & KEY_BOOST) != 0 else 0
    h_bo = 1 if (hm & KEY_BOOST) != 0 else 0
    if w_bo != h_bo and w_bo != 0:
        fwd_now = float(acc_fwd_src[e])
        _start_normal_booster(
            e, fwd_now, tuning, num, i32, flg, speed_slots, speed_slot_disabled, nitro, boost_time,
        )
        _arm_dual_booster(e, tuning, num, i32, flg)

    # (g) EXCEED (GaugeState -> instant-acceleration)
    w_ex = 1 if (km & KEY_EXCEED) != 0 else 0
    h_ex = 1 if (hm & KEY_EXCEED) != 0 else 0
    if w_ex != h_ex and w_ex != 0 and flg[F_RACE_MOTION_LOCKED, e] == 0:
        if tuning.inst_accel_gauge_length > 0.0 and num[N_INSTANT_GAUGE, e] >= tuning.inst_accel_min_usable:
            flg[F_INSTANT_ACCEL_ACTIVE, e] = 1

    held_mask[e] = km

    # Publish DrivingInputSnapshot (no swapForwardReverse / invertSteering in time-attack)
    snap_forward[e] = float(acc_fwd_src[e])
    snap_reverse[e] = float(acc_rev_src[e])
    snap_steer[e] = float(acc_raw_steer[e])
    snap_raw_steer[e] = float(acc_raw_steer[e])
    snap_raw_drift[e] = acc_raw_drift[e]
    snap_derived_drift[e] = acc_derived_drift[e]

    # 3. advanceVehicleFrame pre-substep setup (frame-update.ts:62-95)
    i32[I_CURRENT_UPDATE_MS, e] = now
    num[N_CURRENT_REVERSE_SNAP, e] = snap_reverse[e]
    sub_saved_fwd_accel[e] = num[N_LIVE_FORWARD_ACCEL, e]
    sub_saved_drag[e] = num[N_LIVE_DRAG_FACTOR, e]

    # applyJumpRoadTuning
    if wheel_grounded[e] != 0 and wheel_obs_hit[e] == 0 and wheel_surf_code[e] == SURF_JUMP:
        num[N_LIVE_FORWARD_ACCEL, e] = 6000.0
        num[N_LIVE_DRAG_FACTOR, e] = 0.5

    flg[F_COLL_MOTION_HIT, e] = 0
    num[N_COLL_MOTION_STRENGTH, e] = 0.0
    flg[F_LANDING_TRIGGER, e] = 0
    num[N_LANDING_SHOCK_STRENGTH, e] = 0.0

    # updateVehicleEventGravity
    now_u = wp.uint32(now)
    gd = num[N_GRAVITY_DIVISOR, e]
    ga = i32[I_GRAVITY_ANCHOR_MS, e]
    if gd != 1.0 and ga == 0:
        i32[I_GRAVITY_ANCHOR_MS, e] = now
    elif (now_u - wp.uint32(ga)) > wp.uint32(1000) and gd != 1.0 and wheel_grounded[e] != 0:
        num[N_GRAVITY_DIVISOR, e] = 1.0
        i32[I_GRAVITY_ANCHOR_MS, e] = 0

    # settleInstantWallCharge (updateInstantWallCharge)
    icd = tuning.inst_accel_cooldown_ms
    icap = tuning.inst_accel_gauge_length
    if icd != 0 and icap > 0.0:
        ianc = i32[I_INST_WALL_COLL_MS, e]
        if ianc == 0:
            num[N_INSTANT_WALL_PRE_KMH, e] = num[N_CACHED_DISPLAY_KMH, e]
        elif i32[I_INST_WALL_COOL_MS, e] == 0 and now_u >= (wp.uint32(ianc) + wp.uint32(500)):
            i32[I_INST_WALL_COLL_MS, e] = 0
            i32[I_INST_WALL_COOL_MS, e] = now
            loss = num[N_INSTANT_WALL_PRE_KMH, e] - num[N_CACHED_DISPLAY_KMH, e]
            if loss < tuning.inst_accel_min_vel_loss:
                i32[I_INST_WALL_COOL_MS, e] = 0
            else:
                rate = tuning.charge_inst_by_wall
                if flg[F_CHARGER_ENABLED, e] != 0 and flg[F_CHARGER_ACTIVE, e] != 0:
                    rate = rate + tuning.charge_inst_by_wall_added
                num[N_INSTANT_GAUGE, e] = wp.min(icap, num[N_INSTANT_GAUGE, e] + rate * icap)

    if flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        vel[e] = wp.vec3(0.0, 0.0, 0.0)
        ang[e] = wp.vec3(0.0, 0.0, 0.0)
        sub_force[e] = wp.vec3(0.0, 0.0, 0.0)
        sub_torque[e] = wp.vec3(0.0, 0.0, 0.0)
        staged_f[e] = wp.vec3(0.0, 0.0, 0.0)
        staged_t[e] = wp.vec3(0.0, 0.0, 0.0)
        # updateStateTimerMilliseconds(tick_ms)
        rem_ms = i32[I_STATE_REM_MS, e]
        if rem_ms <= 0:
            ps = i32[I_PHYSICS_STATE, e]
            if ps != 0 and ps != 2:
                i32[I_PHYSICS_STATE, e] = 0
        else:
            rem_ms = rem_ms - tick_ms
            if rem_ms <= 0:
                rem_ms = 0
                i32[I_PHYSICS_STATE, e] = 0
            i32[I_STATE_REM_MS, e] = rem_ms
            ps = i32[I_PHYSICS_STATE, e]
            boost_time[e] = _boost_seconds(rem_ms) if (ps >= 1 and ps <= 11) else 0.0
        # 8 slices of 2ms refill
        n_slices = tick_ms // 2
        for _ in range(n_slices):
            _advance_reset_refill(e, 0.0020000000949949026, now, tuning, num, i32)
    else:
        # advanceObstacleSuppression(elapsedMs)
        srem = i32[I_OBS_SUPPRESS_MS, e]
        if srem > 0:
            srem = srem - tick_ms
            if srem <= 0:
                srem = 0
                if flg[F_RACE_MOTION_LOCKED, e] == 0:
                    flg[F_PRESS_PROTECTED, e] = 0
                i32[I_PRESS_STATE, e] = 0
                flg[F_OBS_SUPPRESS_LATCH, e] = 0
                vs = vis_scale_a[e]
                if vs[0] == 0.20000000298023224 or vs[1] == 0.20000000298023224 or vs[2] == 0.20000000298023224:
                    flg[F_VIS_SCALE_RESTORE, e] = 1
            i32[I_OBS_SUPPRESS_MS, e] = srem


# ---------------------------------------------------------------------------
# Helpers for K4 Frame End (Visual Scale, Team Gauge, KartAnimation)
# ---------------------------------------------------------------------------

@wp.func
def _ev_blend(fr: float, to: float, w0: float, w1: float, prog: float, rem: float) -> float:
    sev = (to - fr) / 7.0
    a = sev * w0 + fr
    b = sev * w1 + fr
    return b * prog + a * rem


@wp.func
def _update_mode_scale(
    e: int,
    now_ms: int,
    vis_scale_a: wp.array(dtype=wp.vec3),
    ev_scale_pri: wp.array(dtype=wp.vec3),
    ev_scale_sec: wp.array(dtype=wp.vec3),
    ev_scale_start: wp.array(dtype=wp.vec3),
    ev_scale_target: wp.array(dtype=wp.vec3),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
):
    now_u = wp.uint32(now_ms)
    # 1. updateVehicleEventScale
    if i32[I_EVENT_SCALE_MODE, e] == 1:
        anc = i32[I_EVENT_SCALE_MS, e]
        if anc == 0:
            i32[I_EVENT_SCALE_MS, e] = now_ms
            anc = now_ms
            i32[I_EVENT_SCALE_DUR, e] = 950
            ev_scale_start[e] = ev_scale_pri[e]
            ev_scale_sec[e] = ev_scale_pri[e]
        uel = now_u - wp.uint32(anc)
        el = 950 if uel > wp.uint32(950) else int(uel)
        st = ev_scale_start[e]
        tg = ev_scale_target[e]
        if el >= 950:
            ev_scale_pri[e] = tg
        else:
            t0 = int(0)
            t1 = int(400)
            a0 = wp.vec3(1.0, 1.0, 1.0)
            a1 = wp.vec3(7.0, 7.0, 7.0)
            if el > 900:
                t0 = 900
                t1 = 950
                a0 = wp.vec3(7.0, 7.0, 7.0)
                a1 = wp.vec3(7.0, 7.0, 7.0)
            elif el > 850:
                t0 = 850
                t1 = 900
                a0 = wp.vec3(7.5, 7.0, 6.5)
                a1 = wp.vec3(7.0, 7.0, 7.0)
            elif el > 800:
                t0 = 800
                t1 = 850
                a0 = wp.vec3(6.0, 7.0, 8.0)
                a1 = wp.vec3(7.5, 7.0, 6.5)
            elif el > 700:
                t0 = 700
                t1 = 800
                a0 = wp.vec3(8.0, 7.0, 6.0)
                a1 = wp.vec3(6.0, 7.0, 8.0)
            elif el > 600:
                t0 = 600
                t1 = 700
                a0 = wp.vec3(5.0, 7.0, 9.0)
                a1 = wp.vec3(8.0, 7.0, 6.0)
            elif el > 500:
                t0 = 500
                t1 = 600
                a0 = wp.vec3(9.0, 7.0, 5.0)
                a1 = wp.vec3(5.0, 7.0, 9.0)
            elif el > 400:
                t0 = 400
                t1 = 500
                a0 = wp.vec3(7.0, 7.0, 7.0)
                a1 = wp.vec3(9.0, 7.0, 5.0)
            prog = float(el - t0) / float(t1 - t0)
            rem = 1.0 - prog
            ev_scale_pri[e] = wp.vec3(
                _ev_blend(st[0], tg[0], a0[0], a1[0], prog, rem),
                _ev_blend(st[1], tg[1], a0[1], a1[1], prog, rem),
                _ev_blend(st[2], tg[2], a0[2], a1[2], prog, rem),
            )
        sel = el if el < 600 else 600
        sp = float(sel) / 600.0
        sr = 1.0 - sp
        ev_scale_sec[e] = wp.vec3(tg[0] * sp + st[0] * sr, tg[1] * sp + st[1] * sr, tg[2] * sp + st[2] * sr)
        if not (uel <= wp.uint32(950)):
            i32[I_EVENT_SCALE_MS, e] = 0
            i32[I_EVENT_SCALE_MODE, e] = 0

    # 2. updateVehicleVisualScale (600ms squash pulse)
    if flg[F_VIS_SCALE_RESTORE, e] != 0 or i32[I_VIS_SCALE_MS, e] == 0:
        flg[F_VIS_SCALE_RESTORE, e] = 0
        i32[I_VIS_SCALE_MS, e] = now_ms
    vanc = i32[I_VIS_SCALE_MS, e]
    if vanc != -1:
        vel_u = now_u - wp.uint32(vanc)
        el = 600 if vel_u > wp.uint32(600) else int(vel_u)
        t0 = int(0)
        t1 = int(100)
        s0 = wp.vec3(0.8999999761581421, 0.8999999761581421, 1.399999976158142)
        s1 = wp.vec3(1.399999976158142, 1.0, 0.6000000238418579)
        if el > 500:
            t0 = 500
            t1 = 600
            s0 = wp.vec3(1.2000000476837158, 1.0, 0.800000011920929)
            s1 = wp.vec3(1.2000000476837158, 1.2000000476837158, 1.2000000476837158)
        elif el > 400:
            t0 = 400
            t1 = 500
            s0 = wp.vec3(0.800000011920929, 1.0, 1.2000000476837158)
            s1 = wp.vec3(1.2000000476837158, 1.0, 0.800000011920929)
        elif el > 300:
            t0 = 300
            t1 = 400
            s0 = wp.vec3(1.100000023841858, 1.0, 0.8999999761581421)
            s1 = wp.vec3(0.800000011920929, 1.0, 1.2000000476837158)
        elif el > 200:
            t0 = 200
            t1 = 300
            s0 = wp.vec3(0.699999988079071, 1.0, 1.2999999523162842)
            s1 = wp.vec3(1.100000023841858, 1.0, 0.8999999761581421)
        elif el > 100:
            t0 = 100
            t1 = 200
            s0 = wp.vec3(1.399999976158142, 1.0, 0.6000000238418579)
            s1 = wp.vec3(0.699999988079071, 1.0, 1.2999999523162842)
        dur = t1 - t0
        prog = float(el - t0) / float(dur) if dur != 0 else 0.0
        rem = 1.0 - prog
        nv = wp.vec3(s1[0] * prog + s0[0] * rem, s1[1] * prog + s0[1] * rem, s1[2] * prog + s0[2] * rem)
        if nv[0] >= 1.0 and nv[1] >= 1.0 and nv[2] >= 1.0:
            vis_scale_a[e] = wp.vec3(1.0, 1.0, 1.0)
            i32[I_VIS_SCALE_MS, e] = -1
        else:
            vis_scale_a[e] = nv


@wp.func
def _convert_team_slots(
    e: int,
    now_ms: int,
    temporary: int,
    tuning: VehicleTuning,
    i32: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
):
    sc = tuning.speed_slot_count
    conv = int(0)
    for k in range(sc):
        if speed_slots[k, e] == 6:
            speed_slots[k, e] = 14
            if temporary != 0:
                speed_slot_disabled[k, e] = 1
            conv = 1
    if conv != 0:
        nitro[e] = _count_nitro_slots(e, sc, speed_slots)
        if temporary != 0:
            i32[I_TEAM_SLOT_END_MS, e] = now_ms + 1000


@wp.func
def _clip_ms_for(tuning: VehicleTuning, st: int) -> int:
    if st == 0:
        return tuning.clip_ms_0
    if st == 1:
        return tuning.clip_ms_1
    if st == 2:
        return tuning.clip_ms_2
    if st == 3:
        return tuning.clip_ms_3
    if st == 4:
        return tuning.clip_ms_4
    if st == 5:
        return tuning.clip_ms_5
    if st == 6:
        return tuning.clip_ms_6
    return -1


@wp.func
def _anim_enter(
    e: int,
    target: int,
    now_ms: int,
    dur: int,
    tuning: VehicleTuning,
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
):
    if _clip_ms_for(tuning, target) < 0:
        return
    anim_state[e] = target
    anim_entered_at[e] = now_ms
    anim_override[e] = dur if dur > 0 else 0


# ---------------------------------------------------------------------------
# Kernel K4: Frame End (Post-substep frame settle + inventory + KartAnimation)
# ---------------------------------------------------------------------------

@wp.kernel
def k4_frame_end_kernel(
    tuning: VehicleTuning,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    vel: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    ev_scale_pri: wp.array(dtype=wp.vec3),
    ev_scale_sec: wp.array(dtype=wp.vec3),
    ev_scale_start: wp.array(dtype=wp.vec3),
    ev_scale_target: wp.array(dtype=wp.vec3),
    sub_saved_fwd_accel: wp.array(dtype=float),
    sub_saved_drag: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    team_queue: wp.array2d(dtype=float),
    team_q_len: wp.array(dtype=int),
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
    last_phys_state: wp.array(dtype=int),
    wall_hit_frame: wp.array(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE:
        return

    now = clock_now_ms[e]
    now_u = wp.uint32(now)

    # Restore liveForwardAccel / liveDragFactor (frame-update.ts:105-106)
    num[N_LIVE_FORWARD_ACCEL, e] = sub_saved_fwd_accel[e]
    num[N_LIVE_DRAG_FACTOR, e] = sub_saved_drag[e]

    # updateModeScale (event scale + visual scale)
    _update_mode_scale(
        e, now, vis_scale_a, ev_scale_pri, ev_scale_sec, ev_scale_start, ev_scale_target, i32, flg,
    )

    # updateChargerExpiry
    cexp = i32[I_CHARGER_EXPIRY_MS, e]
    if cexp != 0 and flg[F_CHARGER_ACTIVE, e] != 0 and flg[F_CHARGER_ENABLED, e] != 0:
        if now_u > wp.uint32(cexp):
            flg[F_CHARGER_ACTIVE, e] = 0
            i32[I_CHARGER_EXPIRY_MS, e] = 0
            i32[I_CHARGER_PENDING, e] = 0

    # updateCachedDisplaySpeed
    v = vel[e]
    kmh = wp.sqrt(k_dot(v, v)) * 3.5999999046325684
    num[N_CACHED_DISPLAY_KMH, e] = kmh

    # updateDualBooster -> captures animationInput snapshot BEFORE state transition!
    anim_in_phys = i32[I_PHYSICS_STATE, e]
    anim_in_kmh = kmh
    anim_in_dual = i32[I_DUAL_MODE, e]

    if anim_in_phys == 10:
        if tuning.dual_trans_low_speed > kmh:
            i32[I_PHYSICS_STATE, e] = 4 if flg[F_DUAL_BOOSTER_TEAM, e] != 0 else 3
            i32[I_DUAL_STATE, e] = 4
            i32[I_DUAL_MODE, e] = 0
            num[N_DUAL_READY_REM_MS, e] = 0.0
            flg[F_DUAL_ACTIVE_LOCKED, e] = 1
        else:
            i32[I_DUAL_MODE, e] = 3
            num[N_DUAL_READY_REM_MS, e] = 0.0
    else:
        dr = _refresh_dual_ready(e, tuning, num, i32, flg)
        if dr[0] != 0:
            if tuning.dual_boost_auto_arm != 0:
                i32[I_DUAL_STATE, e] = 6
            if i32[I_DUAL_STATE, e] == 6 and dr[1] <= 0:
                flg[F_DUAL_BOOSTER_TEAM, e] = 1 if i32[I_PHYSICS_STATE, e] == 4 else 0
                i32[I_PHYSICS_STATE, e] = 10
                i32[I_DUAL_STATE, e] = 5
                i32[I_DUAL_MODE, e] = 3
                num[N_DUAL_READY_REM_MS, e] = 0.0

    # updateTeamGauge
    if tuning.team_booster != 0:
        skip_tg = int(0)
        if tuning.team_booster_direct != 0:
            _convert_team_slots(e, now, 0, tuning, i32, speed_slots, speed_slot_disabled, nitro)
            if tuning.grip_race_mode == 0:
                skip_tg = 1
        elif tuning.grip_race_mode != 0:
            _convert_team_slots(e, now, 0, tuning, i32, speed_slots, speed_slot_disabled, nitro)
        if skip_tg == 0:
            chg = num[N_TEAM_GAUGE_CHARGE, e]
            if chg > 0.0 and tuning.grip_race_mode == 0:
                tgt = wp.min(1.0, (chg / 8000.0) + num[N_TEAM_GAUGE_VALUE, e])
                ql = team_q_len[e]
                if ql < 8:
                    team_queue[ql, e] = tgt
                    team_q_len[e] = ql + 1
                num[N_TEAM_GAUGE_CHARGE, e] = 0.0
            ql = team_q_len[e]
            if ql > 0:
                ttick = i32[I_TEAM_GAUGE_TICK_MS, e]
                if ttick < 0:
                    i32[I_TEAM_GAUGE_TICK_MS, e] = now
                else:
                    inc = (float(now - ttick) / 1000.0) * 0.10000000149011612
                    tgt = team_queue[0, e]
                    nxt = num[N_TEAM_GAUGE_VALUE, e] + inc
                    if tgt >= nxt:
                        num[N_TEAM_GAUGE_VALUE, e] = nxt
                    else:
                        num[N_TEAM_GAUGE_VALUE, e] = tgt
                        i32[I_TEAM_GAUGE_TICK_MS, e] = -1
                        for k in range(ql - 1):
                            team_queue[k, e] = team_queue[k + 1, e]
                        team_q_len[e] = ql - 1
                        if tgt >= 1.0:
                            flg[F_TEAM_FULL_PENDING, e] = 1
                            i32[I_TEAM_SETTLED_MS, e] = now
                            _convert_team_slots(e, now, 1, tuning, i32, speed_slots, speed_slot_disabled, nitro)
                            num[N_TEAM_GAUGE_VALUE, e] = 0.0

    # updateTeamSlotWindow (expireVehicleTeamSlotWindow)
    tend = i32[I_TEAM_SLOT_END_MS, e]
    if tend != 0 and now >= tend:
        i32[I_TEAM_SLOT_END_MS, e] = 0
        for k in range(4):
            speed_slot_disabled[k, e] = 0

    # settleWallCollision (settleWallGaugeWindow)
    wcd = tuning.wall_coll_cooldown_ms
    if wcd != 0:
        wanc = i32[I_WALL_COLL_MS, e]
        if wanc == 0:
            num[N_WALL_COLL_PRE_KMH, e] = kmh
        elif i32[I_RESET_REFILL_MS, e] == 0 and now_u >= (wp.uint32(wanc) + wp.uint32(500)):
            i32[I_WALL_COLL_MS, e] = 0
            i32[I_RESET_REFILL_MS, e] = now
            loss = num[N_WALL_COLL_PRE_KMH, e] - kmh
            mx_l = tuning.wall_coll_max_vel_loss
            mn_l = tuning.wall_coll_min_vel_loss
            if loss >= mx_l:
                num[N_RESET_REFILL_INITIAL, e] = 1.0099999904632568
                num[N_RESET_REFILL_REMAINING, e] = 1.0099999904632568
            elif loss < mn_l:
                i32[I_RESET_REFILL_MS, e] = 0
            else:
                rf = (loss - mn_l) / (mx_l - mn_l)
                num[N_RESET_REFILL_INITIAL, e] = rf
                num[N_RESET_REFILL_REMAINING, e] = rf

    # updateVehicleModeInventory (kartenv.ts:549 - runs after runCoordinator, BEFORE animation)
    # Wait: in kartenv.ts:548-557, runCoordinator calls route pass BEFORE updateModeInventory,
    # while updateModeInventory only reads committedGauge & speedSlots (route pass never touches them!).
    gmax = wp.max(tuning.drift_max_gauge, 1.0)
    if num[N_COMMITTED_GAUGE, e] == gmax:
        num[N_RESET_REFILL_INITIAL, e] = 0.0
        num[N_RESET_REFILL_REMAINING, e] = 0.0
        num[N_COMMITTED_GAUGE, e] = num[N_COMMITTED_GAUGE, e] - gmax
        sc = tuning.speed_slot_count
        for k in range(sc):
            if speed_slots[k, e] == -1:
                speed_slots[k, e] = 6
                break
        nitro[e] = _count_nitro_slots(e, sc, speed_slots)

    # KartAnimation.update (kartenv.ts:550-563)
    charging = (
        (tuning.is_transform_auto_charge != 0 and anim_in_kmh > tuning.auto_charge_low_speed)
        or (anim_in_phys > 2 and anim_in_phys < 12)
    )
    st = anim_state[e]
    if anim_in_dual == 1 or anim_in_dual == 2:
        if charging and st == 2:
            _anim_enter(e, 4, now, tuning.transform_time, tuning, anim_state, anim_entered_at, anim_override)
    elif anim_in_phys != 10 and (st == 4 or st == 5):
        _anim_enter(e, 6, now, 0, tuning, anim_state, anim_entered_at, anim_override)
    st = anim_state[e]
    if charging and (st == 0 or st == 3):
        _anim_enter(e, 1, now, tuning.transform_time, tuning, anim_state, anim_entered_at, anim_override)
    elif (not charging) and (st == 1 or st == 2):
        _anim_enter(e, 3, now, 0, tuning, anim_state, anim_entered_at, anim_override)
    if anim_entered_at[e] == 0:
        anim_entered_at[e] = now
    st = anim_state[e]
    nxt_st = int(-1)
    if st == 1:
        nxt_st = 2
    elif st == 6:
        nxt_st = 2
    elif st == 3:
        nxt_st = 0
    elif st == 4:
        nxt_st = 5
    cm = _clip_ms_for(tuning, st)
    if cm >= 0 and nxt_st >= 0:
        dur = anim_override[e] if anim_override[e] > 0 else cm
        if (now - anim_entered_at[e]) >= dur:
            _anim_enter(e, nxt_st, now, 0, tuning, anim_state, anim_entered_at, anim_override)
    i32[I_ANIMATION_SLOT, e] = anim_state[e]

    ps_now = i32[I_PHYSICS_STATE, e]
    if ps_now != last_phys_state[e]:
        last_phys_state[e] = ps_now
        if ps_now == 10 and i32[I_DUAL_MODE, e] == 3:
            if anim_state[e] < 4:
                _anim_enter(e, 4, 0, 1, tuning, anim_state, anim_entered_at, anim_override)
            i32[I_ANIMATION_SLOT, e] = anim_state[e]

    wall_hit_frame[e] = 1 if flg[F_COLL_MOTION_HIT, e] != 0 else 0


def launch_frame_begin(state: WarpSimState, keys_mask: wp.array, tick_ms: int = 16, stream=None) -> None:
    wp.launch(
        k0_frame_begin_kernel,
        dim=state.B,
        inputs=[
            tick_ms, state.tuning, keys_mask, state.active_in_decision, state.done_code,
            state.clock_now_ms, state.start_at_ms, state.held_mask, state.taps,
            state.acc_left, state.acc_right, state.acc_raw_drift, state.acc_derived_drift,
            state.acc_drift_started, state.acc_fwd_src, state.acc_rev_src, state.acc_raw_steer,
            state.snap_forward, state.snap_reverse, state.snap_steer, state.snap_raw_steer,
            state.snap_raw_drift, state.snap_derived_drift,
            state.vel, state.ang, state.staged_f, state.staged_t, state.sub_force, state.sub_torque,
            state.vis_scale_a, state.sub_saved_fwd_accel, state.sub_saved_drag,
            state.wheel_grounded, state.wheel_obs_hit, state.wheel_surf_code,
            state.num, state.i32, state.flg, state.speed_slots, state.speed_slot_disabled,
            state.nitro, state.boost_time, state.drift_dir,
            state.min_repress_ticks, state.repress_cd,
        ],
        device=state.device,
        stream=stream,
    )


def launch_frame_end(state: WarpSimState, stream=None) -> None:
    wp.launch(
        k4_frame_end_kernel,
        dim=state.B,
        inputs=[
            state.tuning, state.active_in_decision, state.done_code, state.clock_now_ms,
            state.vel, state.vis_scale_a, state.ev_scale_pri, state.ev_scale_sec,
            state.ev_scale_start, state.ev_scale_target,
            state.sub_saved_fwd_accel, state.sub_saved_drag,
            state.num, state.i32, state.flg, state.speed_slots, state.speed_slot_disabled,
            state.nitro, state.team_queue, state.team_q_len,
            state.anim_state, state.anim_entered_at, state.anim_override, state.last_phys_state,
            state.wall_hit_frame,
        ],
        device=state.device,
        stream=stream,
    )
