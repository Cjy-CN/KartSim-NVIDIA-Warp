"""GPU SoA simulation state, tuning structs, route tables, and start templates for Warp KartSim.

All per-env buffers are allocated once up front on CUDA so addresses remain 100%
invariant across ``torch.cuda.CUDAGraph`` captures and replays.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from .asset_cache import WarpTrackAssets
from .spatial import WarpScene

# ---------------------------------------------------------------------------
# Float32 runtime scalar slots (mirrors bench/gpu/physref.py NUMBER_INDEX)
# ---------------------------------------------------------------------------
N_TRIGGER_TIMER = wp.constant(0)
N_DRIFT_GAUGE_ELAPSED = wp.constant(1)
N_PENDING_GAUGE = wp.constant(2)
N_COMMITTED_GAUGE = wp.constant(3)
N_TEAM_GAUGE_VALUE = wp.constant(4)
N_TEAM_GAUGE_CHARGE = wp.constant(6)
N_INSTANT_GAUGE = wp.constant(7)
N_INSTANT_WALL_PRE_KMH = wp.constant(8)
N_RESET_REFILL_INITIAL = wp.constant(11)
N_RESET_REFILL_REMAINING = wp.constant(12)
N_WALL_COLL_PRE_KMH = wp.constant(14)
N_CURRENT_REVERSE_SNAP = wp.constant(20)
N_LAST_COMMITTED_PENDING = wp.constant(21)
N_REVERSE_ACCUM = wp.constant(22)
N_STEERING_ENVELOPE = wp.constant(23)
N_STEERING_ANGLE = wp.constant(24)
N_TIRE_TRANSIENT = wp.constant(25)
N_MOTO_TRANSIENT_TORQUE = wp.constant(27)
N_TRIGGER_RAW_STEER = wp.constant(28)
N_ROAD_TRANSIENT = wp.constant(29)
N_DRIFT_DECAY = wp.constant(30)
N_TIRE_ENVELOPE = wp.constant(31)
N_TIRE_ENVELOPE_RATE = wp.constant(32)
N_DRIFT_B44 = wp.constant(33)
N_DRIFT_B50 = wp.constant(34)
N_DRIVE_SCALE = wp.constant(39)
N_LIVE_FORWARD_ACCEL = wp.constant(40)
N_LIVE_DRAG_FACTOR = wp.constant(41)
N_STEERING_EXP_SCALE = wp.constant(42)
N_DRAG_SCALE = wp.constant(43)
N_GRAVITY_DIVISOR = wp.constant(44)
N_LOCAL_FWD_SPEED = wp.constant(52)
N_LOCAL_RIGHT_SPEED = wp.constant(53)
N_LOCAL_UP_SPEED = wp.constant(54)
N_BODY_SPEED = wp.constant(55)
N_MASS_GRAVITY_FORCE = wp.constant(56)
N_CACHED_DISPLAY_KMH = wp.constant(57)
N_LANDING_SHOCK_STRENGTH = wp.constant(58)
N_COLL_MOTION_STRENGTH = wp.constant(59)
N_COLL_AUDIO_STRENGTH = wp.constant(60)
N_STEER_COLL_AUDIO_GAIN = wp.constant(61)
N_ROAD_COOLDOWN = wp.constant(62)
N_RAIL_CAPTURE_TIMEOUT = wp.constant(64)
N_RAIL_CAPTURE_DELAY = wp.constant(65)
N_RAIL_ENTRY_TIMER_A = wp.constant(66)
N_RAIL_ENTRY_TIMER_B = wp.constant(67)
N_RAIL_RETURN_TIMER = wp.constant(68)
N_RAIL_BAD_GEOM_TIMER = wp.constant(69)
N_RAIL_SCALAR_0 = wp.constant(70)
N_RAIL_SCALAR_1 = wp.constant(71)
N_RAIL_SCALAR_2 = wp.constant(72)
N_RAIL_ENTRY_MARKER = wp.constant(73)
N_AUTO_RESET_LOW_TIME = wp.constant(76)
N_AUTO_RESET_HIGH_TIME = wp.constant(77)
N_AUTO_RESET_OBS_TIME = wp.constant(78)
N_COLL_RESP_MAG_B6C = wp.constant(79)
N_DUAL_READY_REM_MS = wp.constant(84)
N_CATCHUP_DRAG_SCALE = wp.constant(86)
N_CATCHUP_STEER_SCALE = wp.constant(87)
N_DRAFT_ACCEL_SCALE = wp.constant(88)
N_CHARGER_DUR_SCALE = wp.constant(89)
NUM_F32_SLOTS = 90

# ---------------------------------------------------------------------------
# Exact 32-bit integer timestamps & discrete state slots
# (kept in int32 so 0xFFFFFFFF sentinels & ms arithmetic never lose precision)
# ---------------------------------------------------------------------------
I_TEAM_GAUGE_TICK_MS = wp.constant(0)       # NUMBER_INDEX 5 (-1 sentinel)
I_INST_WALL_COLL_MS = wp.constant(1)        # NUMBER_INDEX 9
I_INST_WALL_COOL_MS = wp.constant(2)        # NUMBER_INDEX 10
I_RESET_REFILL_MS = wp.constant(3)          # NUMBER_INDEX 13
I_WALL_COLL_MS = wp.constant(4)             # NUMBER_INDEX 15
I_RESULT_CRASH_MS = wp.constant(5)          # NUMBER_INDEX 16 (-1 == 0xFFFFFFFF)
I_RESULT_CRASH_CNT = wp.constant(6)         # NUMBER_INDEX 17
I_RESULT_BOOST_CNT = wp.constant(7)         # NUMBER_INDEX 18
I_CURRENT_UPDATE_MS = wp.constant(8)        # NUMBER_INDEX 19
I_MOTO_DRIFT_MS = wp.constant(9)            # NUMBER_INDEX 26
I_PHYSICS_STATE = wp.constant(10)           # NUMBER_INDEX 35
I_STATE_REM_MS = wp.constant(11)            # NUMBER_INDEX 36
I_DUAL_MODE = wp.constant(12)               # NUMBER_INDEX 37
I_DUAL_STATE = wp.constant(13)              # NUMBER_INDEX 38
I_GRAVITY_ANCHOR_MS = wp.constant(14)       # NUMBER_INDEX 45
I_CHARGER_USES = wp.constant(15)            # NUMBER_INDEX 46
I_CHARGER_ACTIVATIONS = wp.constant(16)     # NUMBER_INDEX 47
I_CHARGER_PENDING = wp.constant(17)         # NUMBER_INDEX 48
I_CHARGER_EXPIRY_MS = wp.constant(18)       # NUMBER_INDEX 49
I_ANIMATION_SLOT = wp.constant(19)          # NUMBER_INDEX 50
I_TEAM_SLOT_END_MS = wp.constant(20)        # NUMBER_INDEX 51
I_MOTION_MODE = wp.constant(21)             # NUMBER_INDEX 63
I_OBS_SUPPRESS_MS = wp.constant(22)         # NUMBER_INDEX 74
I_PRESS_STATE = wp.constant(23)             # NUMBER_INDEX 75
I_EVENT_SCALE_MS = wp.constant(24)          # NUMBER_INDEX 80
I_EVENT_SCALE_DUR = wp.constant(25)         # NUMBER_INDEX 81
I_EVENT_SCALE_MODE = wp.constant(26)        # NUMBER_INDEX 82
I_TEAM_SETTLED_MS = wp.constant(27)         # NUMBER_INDEX 83
I_SLOT_REORDER_MS = wp.constant(28)         # NUMBER_INDEX 85 (-1 sentinel)
I_VIS_SCALE_MS = wp.constant(29)            # visualScaleTransitionAnchorMs (-1 = undefined)
NUM_I32_SLOTS = 30

# Mapping between I_* slot and NUMBER_INDEX for exact 90-float oracle packing
I32_TO_NUM_INDEX = (
    (0, 5), (1, 9), (2, 10), (3, 13), (4, 15), (5, 16), (6, 17), (7, 18),
    (8, 19), (9, 26), (10, 35), (11, 36), (12, 37), (13, 38), (14, 45),
    (15, 46), (16, 47), (17, 48), (18, 49), (19, 50), (20, 51), (21, 63),
    (22, 74), (23, 75), (24, 80), (25, 81), (26, 82), (27, 83), (28, 85),
)

# ---------------------------------------------------------------------------
# Boolean runtime flags (mirrors bench/gpu/physref.py FLAG_INDEX 0..33 + extras)
# ---------------------------------------------------------------------------
F_ACTIVE_DRIFT = wp.constant(0)
F_TRIGGER_PHASE = wp.constant(1)
F_ONE_SUBSTEP_DRIFT = wp.constant(2)
F_DELAYED_DRIFT_REQ = wp.constant(3)
F_DRIFT_GAUGE_WINDOW = wp.constant(4)
F_TEAM_FULL_PENDING = wp.constant(5)
F_INSTANT_ACCEL_ACTIVE = wp.constant(6)
F_TACH_INC_GAUGE = wp.constant(7)
F_TACH_PRESERVE_MARK = wp.constant(8)
F_DRIFT_TAIL_LATCH = wp.constant(9)
F_FORWARD_ONE_SHOT = wp.constant(10)
F_DUAL_BOOSTER_TEAM = wp.constant(11)
F_RACE_MOTION_LOCKED = wp.constant(12)
F_DRIVE_STEER_SUPP = wp.constant(13)
F_FULL_PHYSICS_BYPASS = wp.constant(14)
F_INTERACTION_ACTIVE = wp.constant(15)
F_CHARGER_ENABLED = wp.constant(16)
F_CHARGER_ACTIVE = wp.constant(17)
F_MR_CONTACT = wp.constant(18)
F_HW_CONTACT = wp.constant(19)
F_CONTACT_WORKING = wp.constant(20)
F_CONTACT_RISING_EDGE = wp.constant(21)
F_LANDING_TRIGGER = wp.constant(22)
F_SHOCK_WAVE_REQ = wp.constant(23)
F_FREE_ORIENT_LATCH = wp.constant(24)
F_COLL_MOTION_HIT = wp.constant(25)
F_STRONG_LATERAL_COLL = wp.constant(26)
F_RAIL_RESET_REQ = wp.constant(27)
F_OBS_SUPPRESS_LATCH = wp.constant(28)
F_PRESS_PROTECTED = wp.constant(29)
F_AUTO_RESET_REQ = wp.constant(30)
F_VIS_SCALE_RESTORE = wp.constant(31)
F_SLOT_REORDER_EDGE = wp.constant(32)
F_DUAL_ACTIVE_LOCKED = wp.constant(33)
F_AUTO_RESET_INTERACT = wp.constant(34)  # automaticResetInteractionActive
F_GIANT_OBS_LOW_HIT = wp.constant(35)
F_TACH_NORM_BOOST_DUR_SET = wp.constant(36)
F_RAIL_DRIFT_BOOST_PENDING = wp.constant(37)
NUM_FLAG_SLOTS = 38

# Surface code constants matching bench/export-warp-assets.ts
SURF_NONE = wp.constant(0)
SURF_MR = wp.constant(1)
SURF_HW = wp.constant(2)
SURF_DIRT = wp.constant(3)
SURF_SLIP = wp.constant(4)
SURF_BCHARGE = wp.constant(5)
SURF_JUMP = wp.constant(6)
SURF_RESET = wp.constant(7)

# Road command kinds matching bench/export-warp-assets.ts
CMD_NONE = wp.constant(0)
CMD_BS = wp.constant(1)
CMD_JM = wp.constant(2)
CMD_DJ = wp.constant(3)
CMD_BH = wp.constant(4)
CMD_MZ = wp.constant(5)

# Key bitmasks in held_mask (order: up, down, left, right, drift, boost, exceed)
KEY_UP = wp.constant(1)
KEY_DOWN = wp.constant(2)
KEY_LEFT = wp.constant(4)
KEY_RIGHT = wp.constant(8)
KEY_DRIFT = wp.constant(16)
KEY_BOOST = wp.constant(32)
KEY_EXCEED = wp.constant(64)

# Done codes matching KartEnv.done
DONE_NONE = wp.constant(0)
DONE_FINISHED = wp.constant(1)
DONE_FELL = wp.constant(2)
DONE_STUCK = wp.constant(3)

# Maximum simultaneously registered nearby moving obstacle animators
MAX_ACTIVE_ANIM = wp.constant(8)


@wp.struct
class VehicleTuning:
    mass: float
    suspension_spring: float
    suspension_pos_damp: float
    suspension_neg_damp: float
    air_friction: float
    drag_factor: float
    forward_accel: float
    backward_accel: float
    grip_brake: float
    slip_brake: float
    max_steer_deg: float
    steer_constraint: float
    front_grip_factor: float
    rear_grip_factor: float
    drift_trig_factor: float
    drift_trig_time: float
    drift_slip_factor: float
    drift_escape_force: float
    corner_draw_factor: float
    drift_lean_factor: float
    steer_lean_factor: float
    drift_max_gauge: float
    drift_preserve_pct: float
    wall_coll_cooldown_ms: int
    wall_coll_max_vel_loss: float
    wall_coll_min_vel_loss: float
    wall_coll_min_vel_bound: float
    charge_inst_by_boost: float
    charge_inst_by_grip: float
    charge_inst_by_wall: float
    charge_inst_by_boost_added: float
    charge_inst_by_wall_added: float
    inst_accel_factor: float
    inst_accel_cooldown_ms: int
    inst_accel_gauge_length: float
    inst_accel_min_usable: float
    inst_accel_min_vel_bound: float
    inst_accel_min_vel_loss: float
    normal_booster_time: int
    team_booster_time: int
    start_booster_time_speed: int
    start_forward_accel_speed: float
    trans_accel_factor: float
    boost_accel_factor: float
    drift_boost_mul_accel: float
    drift_boost_tick: int
    use_transform_booster: int
    charge_boost_by_speed: float
    charge_boost_by_speed_added: float
    drift_gauge_factor: float
    motorcycle_type: int
    speed_slot_capacity: int
    auto_charge_low_speed: float
    drift_gauge_reset: int
    wheel_position: float
    charger_enabled: int
    charger_use_count: int
    charger_use_time: int
    dual_booster_enabled: int
    dual_tick_min: int
    dual_tick_max: int
    dual_mul_accel: float
    dual_trans_low_speed: float
    # Collision shape
    raw_height: float
    raw_half_width: float
    raw_half_length: float
    scale_x: float
    scale_y: float
    # Visual & animation
    transform_time: int
    is_transform_auto_charge: int
    clip_ms_0: int
    clip_ms_1: int
    clip_ms_2: int
    clip_ms_3: int
    clip_ms_4: int
    clip_ms_5: int
    clip_ms_6: int
    # Mode flags
    team_booster: int
    team_booster_direct: int
    dual_boost_auto: int
    dual_boost_auto_arm: int
    dual_boost_assist: int
    dual_boost_ranking_clock: int
    grip_race_mode: int
    speed_slot_count: int


def build_vehicle_tuning(assets: WarpTrackAssets) -> VehicleTuning:
    meta = assets.meta
    veh = meta["vehicle"]
    t = veh["tuning"]
    sh = veh["collisionShape"]
    vis = veh["visual"]
    clips = veh["clipMs"]
    ost_rt = meta["officialStartTemplate"]["runtime"]

    vt = VehicleTuning()
    vt.mass = float(np.float32(t["mass"]))
    sp = ost_rt.get("suspensionSpring")
    if sp is None:
        sp = float(np.float32(np.float32(t["mass"]) * np.float32(58.80000305175781) * np.float32(0.5)))
    vt.suspension_spring = float(np.float32(sp))
    spd = ost_rt.get("suspensionPositiveDamping")
    vt.suspension_pos_damp = float(np.float32(0.0 if spd is None else spd))
    snd = ost_rt.get("suspensionNegativeDamping")
    if snd is None:
        snd = float(np.float32(np.float32(sp) * np.float32(0.20000000298023224)))
    vt.suspension_neg_damp = float(np.float32(snd))

    vt.air_friction = float(np.float32(t["airFriction"]))
    vt.drag_factor = float(np.float32(t["dragFactor"]))
    vt.forward_accel = float(np.float32(t["forwardAccel"]))
    vt.backward_accel = float(np.float32(t["backwardAccel"]))
    vt.grip_brake = float(np.float32(t["gripBrake"]))
    vt.slip_brake = float(np.float32(t["slipBrake"]))
    vt.max_steer_deg = float(np.float32(t["maxSteerDeg"]))
    vt.steer_constraint = float(np.float32(t["steerConstraint"]))
    vt.front_grip_factor = float(np.float32(t["frontGripFactor"]))
    vt.rear_grip_factor = float(np.float32(t["rearGripFactor"]))
    vt.drift_trig_factor = float(np.float32(t["driftTrigFactor"]))
    vt.drift_trig_time = float(np.float32(t["driftTrigTime"]))
    vt.drift_slip_factor = float(np.float32(t["driftSlipFactor"]))
    vt.drift_escape_force = float(np.float32(t["driftEscapeForce"]))
    vt.corner_draw_factor = float(np.float32(t["cornerDrawFactor"]))
    vt.drift_lean_factor = float(np.float32(t["driftLeanFactor"]))
    vt.steer_lean_factor = float(np.float32(t["steerLeanFactor"]))
    vt.drift_max_gauge = float(np.float32(t["driftMaxGauge"]))
    vt.drift_preserve_pct = float(np.float32(t["driftGaguePreservePercent"]))
    vt.wall_coll_cooldown_ms = int(t["wallCollGaugeCooldownTime"])
    vt.wall_coll_max_vel_loss = float(np.float32(t["wallCollGaugeMaxVelLoss"]))
    vt.wall_coll_min_vel_loss = float(np.float32(t["wallCollGaugeMinVelLoss"]))
    vt.wall_coll_min_vel_bound = float(np.float32(t["wallCollGaugeMinVelBound"]))
    vt.charge_inst_by_boost = float(np.float32(t["chargeInstAccelGaugeByBoost"]))
    vt.charge_inst_by_grip = float(np.float32(t["chargeInstAccelGaugeByGrip"]))
    vt.charge_inst_by_wall = float(np.float32(t["chargeInstAccelGaugeByWall"]))
    vt.charge_inst_by_boost_added = float(np.float32(t["chargeInstAccelGaugeByBoostAdded"]))
    vt.charge_inst_by_wall_added = float(np.float32(t["chargeInstAccelGaugeByWallAdded"]))
    vt.inst_accel_factor = float(np.float32(t["instAccelFactor"]))
    vt.inst_accel_cooldown_ms = int(t["instAccelGaugeCooldownTime"])
    vt.inst_accel_gauge_length = float(np.float32(t["instAccelGaugeLength"]))
    vt.inst_accel_min_usable = float(np.float32(t["instAccelGaugeMinUsable"]))
    vt.inst_accel_min_vel_bound = float(np.float32(t["instAccelGaugeMinVelBound"]))
    vt.inst_accel_min_vel_loss = float(np.float32(t["instAccelGaugeMinVelLoss"]))
    vt.normal_booster_time = int(t["normalBoosterTime"])
    vt.team_booster_time = int(t["teamBoosterTime"])
    vt.start_booster_time_speed = int(t["startBoosterTimeSpeed"])
    vt.start_forward_accel_speed = float(np.float32(t["startForwardAccelSpeed"]))
    vt.trans_accel_factor = float(np.float32(t["transAccelFactor"]))
    vt.boost_accel_factor = float(np.float32(t["boostAccelFactor"]))
    vt.drift_boost_mul_accel = float(np.float32(t["driftBoostMulAccelFactor"]))
    vt.drift_boost_tick = int(t["driftBoostTick"])
    vt.use_transform_booster = 1 if t["useTransformBooster"] else 0
    vt.charge_boost_by_speed = float(np.float32(t["chargeBoostBySpeed"]))
    vt.charge_boost_by_speed_added = float(np.float32(t["chargeBoostBySpeedAdded"]))
    vt.drift_gauge_factor = float(np.float32(t["driftGaugeFactor"]))
    vt.motorcycle_type = 1 if t["motorcycleType"] else 0
    vt.speed_slot_capacity = int(t["speedSlotCapacity"])
    vt.auto_charge_low_speed = float(np.float32(t["autoChargeLowSpeed"]))
    vt.drift_gauge_reset = 1 if t["driftGaugeReset"] else 0
    vt.wheel_position = float(np.float32(t["wheelPosition"]))
    vt.charger_enabled = 1 if t["chargerEnabled"] else 0
    vt.charger_use_count = int(t["chargerSystemBoosterUseCount"])
    vt.charger_use_time = int(t["chargerSystemUseTime"])
    vt.dual_booster_enabled = 1 if t["dualBoosterEnabled"] else 0
    vt.dual_tick_min = int(t["dualBoosterTickMin"])
    vt.dual_tick_max = int(t["dualBoosterTickMax"])
    vt.dual_mul_accel = float(np.float32(t["dualMulAccelFactor"]))
    vt.dual_trans_low_speed = float(np.float32(t["dualTransLowSpeed"]))

    vt.raw_height = float(np.float32(sh["rawHeight"]))
    vt.raw_half_width = float(np.float32(sh["rawHalfWidth"]))
    vt.raw_half_length = float(np.float32(sh["rawHalfLength"]))
    vt.scale_x = float(np.float32(sh["scaleX"]))
    vt.scale_y = float(np.float32(sh["scaleY"]))

    vt.transform_time = int(vis.get("transformTime", 700))
    vt.is_transform_auto_charge = 1 if vis.get("isTransformAutoCharge", True) else 0
    vt.clip_ms_0 = int(clips[0])
    vt.clip_ms_1 = int(clips[1])
    vt.clip_ms_2 = int(clips[2])
    vt.clip_ms_3 = int(clips[3])
    vt.clip_ms_4 = int(clips[4])
    vt.clip_ms_5 = int(clips[5])
    vt.clip_ms_6 = int(clips[6])

    vt.team_booster = 1 if veh.get("teamBooster", False) else 0
    vt.team_booster_direct = 1 if meta.get("booster", False) else 0
    vt.dual_boost_auto = 1 if veh.get("dualBoostAuto", True) else 0
    vt.dual_boost_auto_arm = 1 if veh.get("dualBoostAutoArm", True) else 0
    vt.dual_boost_assist = 1 if meta.get("dualBoost") == "assist" else 0
    vt.dual_boost_ranking_clock = 0 if meta.get("dualBoost", "auto") == "auto" else 1
    vt.grip_race_mode = 1 if int(meta.get("speedGrade", 7)) == 4 else 0
    vt.speed_slot_count = max(1, min(4, int(veh.get("speedSlotCount", 2))))
    return vt


def _u32_to_i32(val: int) -> int:
    u = int(val) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _split_runtime_arrays(numbers_list: list[float], flags_list: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_f32 = np.zeros(NUM_F32_SLOTS, dtype=np.float32)
    for idx, val in enumerate(numbers_list[:NUM_F32_SLOTS]):
        num_f32[idx] = np.float32(val)

    num_i32 = np.zeros(NUM_I32_SLOTS, dtype=np.int32)
    for islot, nidx in I32_TO_NUM_INDEX:
        raw = numbers_list[nidx]
        if nidx in (5, 85):
            num_i32[islot] = np.int32(int(round(raw)))
        elif nidx == 16:
            num_i32[islot] = np.int32(_u32_to_i32(int(round(raw))))
        else:
            num_i32[islot] = np.int32(_u32_to_i32(int(round(raw))))
    num_i32[29] = np.int32(-1)  # visualScaleTransitionAnchorMs = undefined

    flg_i32 = np.zeros(NUM_FLAG_SLOTS, dtype=np.int32)
    for idx, val in enumerate(flags_list[:34]):
        flg_i32[idx] = 1 if val else 0
    flg_i32[34] = 1  # automaticResetInteractionActive = True
    return num_f32, num_i32, flg_i32


class RouteGpuData:
    """GPU-resident CSR route sections, frames, gates, RL TrackInfo, and rail configs."""

    def __init__(self, assets: WarpTrackAssets, device: str = "cuda:0"):
        arr = assets.arrays
        meta = assets.meta
        rm = meta["routeMeta"]
        self.device = device
        self.num_sections = int(arr["sec_length"].shape[0])
        self.first_section = int(rm["firstSection"])
        self.last_section = int(rm["lastSection"])
        self.lap_target = int(meta["laps"])
        self.lap_length = float(rm["lapLength"])
        self.lap_distance = float(rm.get("lapDistance", rm["lapLength"]))
        self.finish_first = int(rm.get("finishFirst", self.first_section))
        self.equal_branches = 1 if rm.get("equalBranches", False) else 0

        def _a(key: str, dtype, fallback_shape=None):
            a = np.ascontiguousarray(arr[key], dtype=dtype)
            if a.size == 0 and fallback_shape is not None:
                a = np.zeros(fallback_shape, dtype=dtype)
            return wp.array(a, device=device)

        def _v3(key: str, fallback_len: int = 1):
            a = np.ascontiguousarray(arr[key], dtype=np.float32)
            if a.size == 0:
                a = np.zeros((fallback_len, 3), dtype=np.float32)
            return wp.array(a, dtype=wp.vec3, device=device)

        self.sec_length = _a("sec_length", np.float32)
        self.sec_is_rail = _a("sec_is_rail", np.uint8)
        self.frame_offsets = _a("frame_offsets", np.int32)
        self.frame_pos = _v3("frame_pos")
        self.frame_fwd = _v3("frame_fwd")
        self.frame_up = _v3("frame_up")
        self.frame_prefix = _a("frame_prefix", np.float32)

        self.out_offsets = _a("out_offsets", np.int32)
        self.out_target = _a("out_target", np.int32, (1,))
        out_tris_np = np.ascontiguousarray(arr["out_gate_tris"], dtype=np.float32).reshape(-1, 3)
        if out_tris_np.size == 0:
            out_tris_np = np.zeros((6, 3), dtype=np.float32)
        self.out_gate_tris = wp.array(out_tris_np, dtype=wp.vec3, device=device)
        self.out_gate_norm = _v3("out_gate_norm")
        self.out_gate_final = _a("out_gate_final", np.uint8, (1,))

        self.in_offsets = _a("in_offsets", np.int32)
        self.in_target = _a("in_target", np.int32, (1,))
        in_tris_np = np.ascontiguousarray(arr["in_gate_tris"], dtype=np.float32).reshape(-1, 3)
        if in_tris_np.size == 0:
            in_tris_np = np.zeros((6, 3), dtype=np.float32)
        self.in_gate_tris = wp.array(in_tris_np, dtype=wp.vec3, device=device)
        self.in_gate_norm = _v3("in_gate_norm")

        # RL TrackInfo tables
        self.gate_in_c = _v3("gate_in_c")
        self.gate_in_n = _v3("gate_in_n")
        self.gate_out_c = _v3("gate_out_c")
        self.gate_out_n = _v3("gate_out_n")
        self.next_sec = _a("next_sec", np.int32)
        self.chord = _a("chord", np.float32)
        self.branch_metres = _a("branch_metres", np.float32)
        self.sec_dist = _a("sec_dist", np.float32)
        self.finish_reg = _a("finish_reg", np.float32)
        self.finish_fin = _a("finish_fin", np.float32)
        self.finish_guard = _a("finish_guard", np.uint8)
        self.jump_hint = _a("jump_hint", np.float32)
        self.shortcut_pref = _a("shortcut_pref", np.int32)
        self.branch_exit_offsets = _a("branch_exit_offsets", np.int32)
        self.branch_exit_targets = _a("branch_exit_targets", np.int32, (1,))

        # Practice & shortcut starts
        self.num_starts = int(arr["starts_sec"].shape[0])
        self.starts_sec = _a("starts_sec", np.int32, (1,))
        self.starts_pos = _v3("starts_pos")
        self.starts_fwd = _v3("starts_fwd")
        self.num_sc_starts = int(arr["sc_starts_sec"].shape[0])
        self.sc_starts_sec = _a("sc_starts_sec", np.int32, (1,))
        self.sc_starts_pos = _v3("sc_starts_pos")
        self.sc_starts_fwd = _v3("sc_starts_fwd")

        # Rail registry table (index 0 = unused, 1 = default, 2.. = named records)
        rails = meta.get("rails") or {"captureDistance": 4.0, "records": []}
        self.rail_capture_dist = float(np.float32(rails.get("captureDistance", 4.0)))
        recs = rails.get("records") or [
            {"minVelocity": 50.0 / 3.6, "maxVelocity": 300.0 / 3.6, "accelFactor": 1.0, "resistFactor": 1.0, "gravityFactor": 0.5}
        ]
        n_rail = len(recs)
        self.num_rail_records = n_rail
        self.rail_min_vel = wp.array(np.array([r["minVelocity"] for r in recs], dtype=np.float32), device=device)
        self.rail_max_vel = wp.array(np.array([r["maxVelocity"] for r in recs], dtype=np.float32), device=device)
        self.rail_accel = wp.array(np.array([r["accelFactor"] for r in recs], dtype=np.float32), device=device)
        self.rail_resist = wp.array(np.array([r["resistFactor"] for r in recs], dtype=np.float32), device=device)
        self.rail_gravity = wp.array(np.array([r["gravityFactor"] for r in recs], dtype=np.float32), device=device)


class WarpSimState:
    """Persistent GPU SoA state for ``B`` parallel KartSim environments."""

    def __init__(
        self,
        num_envs: int,
        scene: WarpScene,
        route: RouteGpuData,
        assets: WarpTrackAssets,
        device: str = "cuda:0",
        min_repress_ticks: int = 0,
    ):
        self.B = int(num_envs)
        self.device = device
        self.scene = scene
        self.route = route
        self.assets = assets
        self.tuning = build_vehicle_tuning(assets)
        self.min_repress_ticks = max(0, int(min_repress_ticks))

        B = self.B
        # Body & basis
        self.pos = wp.zeros(B, dtype=wp.vec3, device=device)
        self.prev_pos = wp.zeros(B, dtype=wp.vec3, device=device)
        self.vel = wp.zeros(B, dtype=wp.vec3, device=device)
        self.ang = wp.zeros(B, dtype=wp.vec3, device=device)
        self.right = wp.zeros(B, dtype=wp.vec3, device=device)
        self.fwd = wp.zeros(B, dtype=wp.vec3, device=device)
        self.up = wp.zeros(B, dtype=wp.vec3, device=device)

        # Physics auxiliary vectors
        self.gravity = wp.zeros(B, dtype=wp.vec3, device=device)
        self.special_n = wp.zeros(B, dtype=wp.vec3, device=device)
        self.staged_f = wp.zeros(B, dtype=wp.vec3, device=device)
        self.staged_t = wp.zeros(B, dtype=wp.vec3, device=device)
        self.extra_f = wp.zeros(B, dtype=wp.vec3, device=device)
        # Per-substep transient force/torque & contact flags (shared across S1..S4)
        self.sub_force = wp.zeros(B, dtype=wp.vec3, device=device)
        self.sub_torque = wp.zeros(B, dtype=wp.vec3, device=device)
        self.sub_full3d = wp.zeros(B, dtype=wp.int32, device=device)
        self.sub_low_hit = wp.zeros(B, dtype=wp.int32, device=device)
        self.sub_high_hit = wp.zeros(B, dtype=wp.int32, device=device)
        self.sub_saved_fwd_accel = wp.zeros(B, dtype=wp.float32, device=device)
        self.sub_saved_drag = wp.zeros(B, dtype=wp.float32, device=device)

        # Visual/event scale vectors
        self.vis_scale_a = wp.zeros(B, dtype=wp.vec3, device=device)
        self.ev_scale_pri = wp.zeros(B, dtype=wp.vec3, device=device)
        self.ev_scale_sec = wp.zeros(B, dtype=wp.vec3, device=device)
        self.ev_scale_start = wp.zeros(B, dtype=wp.vec3, device=device)
        self.ev_scale_target = wp.zeros(B, dtype=wp.vec3, device=device)

        # Runtime arrays: SoA (slot, B) for coalesced GPU reads
        self.num = wp.zeros((NUM_F32_SLOTS, B), dtype=wp.float32, device=device)
        self.i32 = wp.zeros((NUM_I32_SLOTS, B), dtype=wp.int32, device=device)
        self.flg = wp.zeros((NUM_FLAG_SLOTS, B), dtype=wp.int32, device=device)

        # Inventory & public state fields
        self.speed_slots = wp.full((4, B), -1, dtype=wp.int32, device=device)
        self.speed_slot_disabled = wp.zeros((4, B), dtype=wp.int32, device=device)
        self.nitro = wp.zeros(B, dtype=wp.int32, device=device)
        self.boost_time = wp.zeros(B, dtype=wp.float32, device=device)
        self.drift_dir = wp.zeros(B, dtype=wp.int32, device=device)
        self.state_drifting = wp.zeros(B, dtype=wp.int32, device=device)
        self.drift_time = wp.zeros(B, dtype=wp.float32, device=device)
        self.moto_pres = wp.zeros(B, dtype=wp.float32, device=device)
        self.team_queue = wp.zeros((8, B), dtype=wp.float32, device=device)
        self.team_q_len = wp.zeros(B, dtype=wp.int32, device=device)

        # Wheels (4, B)
        self.wheel_hit = wp.zeros((4, B), dtype=wp.int32, device=device)
        self.wheel_comp = wp.zeros((4, B), dtype=wp.float32, device=device)
        self.wheel_delta = wp.zeros((4, B), dtype=wp.float32, device=device)
        self.wheel_norm = wp.zeros((4, B), dtype=wp.vec3, device=device)
        self.wheel_avg_norm = wp.zeros(B, dtype=wp.vec3, device=device)
        self.wheel_surf_vel = wp.zeros(B, dtype=wp.vec3, device=device)
        self.wheel_aux = wp.zeros(B, dtype=wp.vec3, device=device)
        self.wheel_grounded = wp.zeros(B, dtype=wp.int32, device=device)
        self.wheel_obs_hit = wp.zeros(B, dtype=wp.int32, device=device)
        self.wheel_surf_code = wp.zeros(B, dtype=wp.int32, device=device)
        self.wheel_road_factor = wp.ones(B, dtype=wp.float32, device=device)
        self.wheel_rail_id = wp.zeros(B, dtype=wp.int32, device=device)
        self.wheel_cmd_kind = wp.zeros(B, dtype=wp.int32, device=device)
        self.wheel_cmd_params = wp.zeros((B, 4), dtype=wp.float32, device=device)

        # Rail state (3x3 row-vector matrices)
        self.rail_rel_0 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_rel_1 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_rel_2 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_frame_0 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_frame_1 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_frame_2 = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_point = wp.zeros(B, dtype=wp.vec3, device=device)
        self.rail_has_frame = wp.zeros(B, dtype=wp.int32, device=device)
        self.active_rail_id = wp.zeros(B, dtype=wp.int32, device=device)

        # Input accumulator & snapshot
        self.held_mask = wp.zeros(B, dtype=wp.int32, device=device)
        self.repress_cd = wp.zeros((7, B), dtype=wp.int32, device=device)
        self.acc_left = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_right = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_raw_drift = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_derived_drift = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_drift_started = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_fwd_src = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_rev_src = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_raw_steer = wp.zeros(B, dtype=wp.int32, device=device)
        self.acc_marker_word = wp.zeros(B, dtype=wp.int32, device=device)
        self.snap_forward = wp.zeros(B, dtype=wp.float32, device=device)
        self.snap_reverse = wp.zeros(B, dtype=wp.float32, device=device)
        self.snap_steer = wp.zeros(B, dtype=wp.float32, device=device)
        self.snap_raw_steer = wp.zeros(B, dtype=wp.float32, device=device)
        self.snap_raw_drift = wp.zeros(B, dtype=wp.int32, device=device)
        self.snap_derived_drift = wp.zeros(B, dtype=wp.int32, device=device)

        # Animation & env clock
        self.anim_state = wp.zeros(B, dtype=wp.int32, device=device)
        self.anim_entered_at = wp.zeros(B, dtype=wp.int32, device=device)
        self.anim_override = wp.zeros(B, dtype=wp.int32, device=device)
        self.last_phys_state = wp.zeros(B, dtype=wp.int32, device=device)
        self.anim_has_input = wp.zeros(B, dtype=wp.int32, device=device)
        self.anim_in_kmh = wp.zeros(B, dtype=wp.float32, device=device)
        self.anim_in_phys = wp.zeros(B, dtype=wp.int32, device=device)
        self.anim_in_dual = wp.zeros(B, dtype=wp.int32, device=device)

        self.clock_now_ms = wp.zeros(B, dtype=wp.int32, device=device)
        self.start_at_ms = wp.zeros(B, dtype=wp.int32, device=device)
        self.low_speed_reset_at = wp.zeros(B, dtype=wp.int32, device=device)
        self.taps = wp.zeros(B, dtype=wp.int32, device=device)

        # Route & KartEnv lifecycle state
        self.route_sec = wp.zeros(B, dtype=wp.int32, device=device)
        self.route_lap = wp.zeros(B, dtype=wp.int32, device=device)
        self.route_local_d = wp.zeros(B, dtype=wp.float32, device=device)
        self.route_comp_d = wp.zeros(B, dtype=wp.float32, device=device)
        self.route_dist = wp.zeros(B, dtype=wp.float32, device=device)
        self.last_lap = wp.zeros(B, dtype=wp.int32, device=device)
        self.last_lap_at_ms = wp.zeros(B, dtype=wp.int32, device=device)
        self.race_ms = wp.zeros(B, dtype=wp.int32, device=device)
        self.rescues = wp.zeros(B, dtype=wp.int32, device=device)
        self.done_code = wp.zeros(B, dtype=wp.int32, device=device)
        self.wall_hit_frame = wp.zeros(B, dtype=wp.int32, device=device)
        self.active_in_decision = wp.ones(B, dtype=wp.int32, device=device)
        self.wall_hits_decision = wp.zeros(B, dtype=wp.int32, device=device)
        self.wall_speed_loss_decision = wp.zeros(B, dtype=wp.float32, device=device)

        # Scratch OBB ordering buffers (32-slot window + overflow counter)
        self.obb_win_tris = wp.zeros((B, 32), dtype=wp.int32, device=device)
        self.obb_win_keys = wp.zeros((B, 32), dtype=wp.uint64, device=device)
        self.overflow_counter = wp.zeros(1, dtype=wp.int32, device=device)

        # Per-env moving obstacle runtime buffers (size >= 1 for static maps)
        n_anim = max(1, scene.num_animators)
        n_nodes = max(1, scene.num_obs_nodes)
        n_obs_tris = max(1, int(scene.obs_local_verts.shape[0]) // 3)
        self.n_anim = scene.num_animators
        self.n_nodes = scene.num_obs_nodes
        self.n_obs_tris = int(scene.obs_local_verts.shape[0]) // 3 if scene.num_animators > 0 else 0

        # Rendered PRS node matrices (from previous render(t)) & PRS runtime
        self.obs_node_mat = wp.zeros((B, n_nodes, 16), dtype=wp.float32, device=device)
        self.obs_prs_anchor = wp.zeros((B, n_nodes), dtype=wp.int32, device=device)
        self.obs_prs_prev_cycle = wp.zeros((B, n_nodes), dtype=wp.int32, device=device)
        self.obs_prs_rev_half = wp.zeros((B, n_nodes), dtype=wp.int32, device=device)
        # Per-animator runtime state (matches MovingObstacleAnimator)
        self.obs_anim_paired = wp.zeros((B, n_anim), dtype=wp.int32, device=device)
        self.obs_anim_last_ms = wp.zeros((B, n_anim), dtype=wp.int32, device=device)
        self.obs_anim_reg_center = wp.zeros((B, n_anim), dtype=wp.vec3, device=device)
        self.obs_anim_radius = wp.zeros((B, n_anim), dtype=wp.float32, device=device)
        self.obs_has_prev = wp.zeros((B, n_anim), dtype=wp.int32, device=device)
        # Current animator triangle state (updated by animator.update, kept when throttled)
        self.obs_cur_mat = wp.zeros((B, n_nodes, 16), dtype=wp.float32, device=device)
        self.obs_prev_center = wp.zeros((B, n_obs_tris), dtype=wp.vec3, device=device)
        self.obs_cur_norm = wp.zeros((B, n_obs_tris), dtype=wp.vec3, device=device)
        self.obs_cur_motion = wp.zeros((B, n_obs_tris), dtype=wp.vec3, device=device)
        # Committed 1-tick lagged snapshot consumed during kart.update(now)
        self.obs_active_count = wp.zeros(B, dtype=wp.int32, device=device)
        self.obs_active_anim = wp.zeros((B, 8), dtype=wp.int32, device=device)
        self.obs_snap_mat = wp.zeros((B, n_nodes, 16), dtype=wp.float32, device=device)
        self.obs_snap_inv_mat = wp.zeros((B, n_nodes, 16), dtype=wp.float32, device=device)
        self.obs_snap_norm = wp.zeros((B, n_obs_tris), dtype=wp.vec3, device=device)
        self.obs_snap_motion = wp.zeros((B, n_obs_tris), dtype=wp.vec3, device=device)

        # Ground probe scratch for RayGrid & observation
        self.below_frac = wp.zeros(B, dtype=wp.float32, device=device)
        self.ground_y = wp.zeros(B, dtype=wp.float32, device=device)

        # Per-env PCG32 RNG state
        seeds = (np.arange(1, B + 1, dtype=np.uint64) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)) & np.uint64(0xFFFFFFFF)
        self.rng_state = wp.array(seeds.astype(np.uint32), dtype=wp.uint32, device=device)

        # Upload official & practice start templates
        self._init_templates(assets, device)

    def _init_templates(self, assets: WarpTrackAssets, device: str) -> None:
        meta = assets.meta
        ost = meta["officialStartTemplate"]
        pst = meta["practiceStartTemplate"]

        off_num, off_i32, off_flg = _split_runtime_arrays(ost["runtime"]["numbers"], ost["runtime"]["flags"])
        pra_num, pra_i32, pra_flg = _split_runtime_arrays(pst["numbers"], pst["flags"])

        self.tpl_off_num = wp.array(off_num, dtype=wp.float32, device=device)
        self.tpl_off_i32 = wp.array(off_i32, dtype=wp.int32, device=device)
        self.tpl_off_flg = wp.array(off_flg, dtype=wp.int32, device=device)

        self.tpl_pra_num = wp.array(pra_num, dtype=wp.float32, device=device)
        self.tpl_pra_i32 = wp.array(pra_i32, dtype=wp.int32, device=device)
        self.tpl_pra_flg = wp.array(pra_flg, dtype=wp.int32, device=device)

        def _v(lst):
            return wp.vec3(float(np.float32(lst[0])), float(np.float32(lst[1])), float(np.float32(lst[2])))

        ob = ost["body"]
        ow = ost["wheels"]
        or_ = ost["runtime"]
        oa = ost["animation"]
        ort = ost["route"]

        self.off_now_ms = int(ost["now"])
        self.off_start_at_ms = int(ost["startAt"])
        self.off_pre_start_ticks = int(ost["preStartTicks"])
        self.off_pos = _v(ob["pos"])
        self.off_vel = _v(ob["vel"])
        self.off_ang = _v(ob["ang"])
        self.off_right = _v(ob["right"])
        self.off_fwd = _v(ob["forward"])
        self.off_up = _v(ob["up"])
        self.off_gravity = _v(or_["gravity"])
        self.off_special_n = _v(or_["specialNormal"])
        self.off_staged_f = _v(or_["stagedExternalForce"])
        self.off_staged_t = _v(or_["stagedExternalTorque"])
        self.off_extra_f = _v(or_["integrationExtraForce"])
        self.off_wheel_hit = wp.array(np.array(ow["hit"], dtype=np.int32), device=device)
        self.off_wheel_comp = wp.array(np.array(ow["compression"], dtype=np.float32), device=device)
        self.off_wheel_delta = wp.array(np.array(ow["compressionDelta"], dtype=np.float32), device=device)
        self.off_wheel_norm = wp.array(np.array(ow["normals"], dtype=np.float32), dtype=wp.vec3, device=device)
        self.off_wheel_avg_norm = _v(ow["averageNormal"])
        self.off_wheel_surf_vel = _v(ow["surfaceVelocity"])
        self.off_wheel_aux = _v(ow["auxiliaryDirection"])
        self.off_wheel_grounded = int(ow["grounded"])
        self.off_wheel_obs_hit = int(ow["obstacleRayHit"])
        self.off_wheel_surf_code = int(ow["surfaceCode"])
        self.off_wheel_road_factor = float(np.float32(ow["roadFactor"]))
        self.off_wheel_rail_id = int(ow["railId"])
        slots_off = np.full(4, -1, dtype=np.int32)
        for idx, s in enumerate(or_["speedSlots"][:4]):
            slots_off[idx] = int(s)
        self.off_speed_slots = wp.array(slots_off, dtype=wp.int32, device=device)
        self.off_anim_state = int(oa["state"])
        self.off_anim_entered = int(oa["enteredAt"])
        self.off_anim_override = int(oa["override"])
        self.off_last_phys = int(oa["lastPhysicsState"])
        self.off_route_sec = int(ort["section"])
        self.off_route_lap = int(ort["lap"])
        self.off_route_local_d = float(np.float32(ort["localDistance"]))
        self.off_route_comp_d = float(np.float32(ort["completedDistance"]))
        self.off_route_dist = float(np.float32(ort["distance"]))

        self.pra_gravity = _v(pst["gravity"])
        slots_pra = np.full(4, -1, dtype=np.int32)
        for idx, s in enumerate(pst["speedSlots"][:4]):
            slots_pra[idx] = int(s)
        self.pra_speed_slots = wp.array(slots_pra, dtype=wp.int32, device=device)

        # Obstacle reset templates (populated by kernels_obstacles_rail.prepare_obstacle_templates)
        n_anim = max(1, self.scene.num_animators)
        n_nodes = max(1, self.scene.num_obs_nodes)
        n_obs_tris = max(1, int(self.scene.obs_local_verts.shape[0]) // 3)
        self.obs_templates_ready = False
        self.tpl_off_obs_node_mat = wp.zeros((n_nodes, 16), dtype=wp.float32, device=device)
        self.tpl_off_obs_prs_anchor = wp.zeros(n_nodes, dtype=wp.int32, device=device)
        self.tpl_off_obs_prs_prev_cycle = wp.zeros(n_nodes, dtype=wp.int32, device=device)
        self.tpl_off_obs_prs_rev_half = wp.zeros(n_nodes, dtype=wp.int32, device=device)
        self.tpl_off_obs_paired = wp.zeros(n_anim, dtype=wp.int32, device=device)
        self.tpl_off_obs_last_ms = wp.zeros(n_anim, dtype=wp.int32, device=device)
        self.tpl_off_obs_reg_center = wp.zeros(n_anim, dtype=wp.vec3, device=device)
        self.tpl_off_obs_radius = wp.zeros(n_anim, dtype=wp.float32, device=device)
        self.tpl_off_obs_has_prev = wp.zeros(n_anim, dtype=wp.int32, device=device)
        self.tpl_off_obs_cur_mat = wp.zeros((n_nodes, 16), dtype=wp.float32, device=device)
        self.tpl_off_obs_prev_center = wp.zeros(n_obs_tris, dtype=wp.vec3, device=device)
        self.tpl_off_obs_cur_norm = wp.zeros(n_obs_tris, dtype=wp.vec3, device=device)
        self.tpl_off_obs_cur_motion = wp.zeros(n_obs_tris, dtype=wp.vec3, device=device)
        self.tpl_off_obs_active_cnt = wp.zeros(1, dtype=wp.int32, device=device)
        self.tpl_off_obs_active_anim = wp.zeros(8, dtype=wp.int32, device=device)
        self.tpl_off_obs_snap_mat = wp.zeros((n_nodes, 16), dtype=wp.float32, device=device)
        self.tpl_off_obs_snap_inv = wp.zeros((n_nodes, 16), dtype=wp.float32, device=device)
        self.tpl_off_obs_snap_norm = wp.zeros(n_obs_tris, dtype=wp.vec3, device=device)
        self.tpl_off_obs_snap_motion = wp.zeros(n_obs_tris, dtype=wp.vec3, device=device)

        self.tpl_pra_obs_node_mat = wp.zeros((n_nodes, 16), dtype=wp.float32, device=device)
        self.tpl_pra_obs_prs_anchor = wp.zeros(n_nodes, dtype=wp.int32, device=device)
        self.tpl_pra_obs_prs_prev_cycle = wp.zeros(n_nodes, dtype=wp.int32, device=device)
        self.tpl_pra_obs_prs_rev_half = wp.zeros(n_nodes, dtype=wp.int32, device=device)

    def seed_rng(self, seed: int) -> None:
        """Seed per-env uint32 PCG/SplitMix RNG state deterministically from `seed`."""
        base = np.uint64((int(seed) & 0xFFFFFFFF) + 1)
        idx = np.arange(1, self.B + 1, dtype=np.uint64)
        mixed = ((idx + base * np.uint64(0x9E3779B9)) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)) & np.uint64(0xFFFFFFFF)
        mixed = np.where(mixed == 0, np.uint64(1), mixed).astype(np.uint32)
        wp.copy(self.rng_state, wp.array(mixed, dtype=wp.uint32, device=self.device))

    def unpack_runtime_numbers_cpu(self, env_idx: int = 0) -> np.ndarray:
        """Read back the full 90-entry runtime numbers vector (for parity tests only)."""
        nf = self.num.numpy()[:, env_idx].astype(np.float64)
        ni = self.i32.numpy()[:, env_idx]
        for islot, nidx in I32_TO_NUM_INDEX:
            v = int(ni[islot])
            if nidx in (5, 85):
                nf[nidx] = float(v)
            elif nidx == 16:
                nf[nidx] = float(v & 0xFFFFFFFF)
            elif nidx in (9, 10, 13, 15, 17, 18, 19, 26, 45, 49, 51, 80, 83):
                nf[nidx] = float(v & 0xFFFFFFFF)
            else:
                nf[nidx] = float(v)
        return nf
