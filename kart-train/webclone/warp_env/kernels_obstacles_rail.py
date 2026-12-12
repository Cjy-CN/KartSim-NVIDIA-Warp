"""NVIDIA Warp device functions and kernels for:
  1. Float32 orientation math (quaternion integration, rail matrix relaxation)
  2. Route projection, gate crossing, lookahead sampling, associateRoute, and
     completeRailContactLanding
  3. Full-3D Rail transitions, capture, frame production, dynamics, and return
  4. Hierarchical TrackPrs animation, 1-tick lagged moving-obstacle lifecycle,
     combined static+obstacle world_ray_query, and secondary-OBB obstacle response.
"""

from __future__ import annotations

import warp as wp

from .spatial import (
    PHYSICS_OPTIONS,
    FLOOR_NORMAL_Y,
    INF_F32,
    WarpScene,
    k_cross,
    k_dot,
    k_len,
    query_static_ray,
    ray_tri_fraction_f32,
    triangle_intersects_obb,
)
from .state import (
    DONE_NONE,
    F_ACTIVE_DRIFT,
    F_AUTO_RESET_REQ,
    F_CHARGER_ACTIVE,
    F_CHARGER_ENABLED,
    F_COLL_MOTION_HIT,
    F_CONTACT_WORKING,
    F_DELAYED_DRIFT_REQ,
    F_DRIFT_GAUGE_WINDOW,
    F_DRIFT_TAIL_LATCH,
    F_FULL_PHYSICS_BYPASS,
    F_GIANT_OBS_LOW_HIT,
    F_HW_CONTACT,
    F_MR_CONTACT,
    F_OBS_SUPPRESS_LATCH,
    F_ONE_SUBSTEP_DRIFT,
    F_PRESS_PROTECTED,
    F_RACE_MOTION_LOCKED,
    F_RAIL_DRIFT_BOOST_PENDING,
    F_RAIL_RESET_REQ,
    F_STRONG_LATERAL_COLL,
    F_TACH_PRESERVE_MARK,
    F_TRIGGER_PHASE,
    I_ANIMATION_SLOT,
    I_MOTION_MODE,
    I_OBS_SUPPRESS_MS,
    I_PHYSICS_STATE,
    I_PRESS_STATE,
    MAX_ACTIVE_ANIM,
    N_AUTO_RESET_OBS_TIME,
    N_BODY_SPEED,
    N_CACHED_DISPLAY_KMH,
    N_COLL_AUDIO_STRENGTH,
    N_COLL_MOTION_STRENGTH,
    N_COLL_RESP_MAG_B6C,
    N_COMMITTED_GAUGE,
    N_DRIFT_B44,
    N_DRIFT_B50,
    N_DRIFT_GAUGE_ELAPSED,
    N_LAST_COMMITTED_PENDING,
    N_LIVE_FORWARD_ACCEL,
    N_LOCAL_FWD_SPEED,
    N_LOCAL_RIGHT_SPEED,
    N_LOCAL_UP_SPEED,
    N_PENDING_GAUGE,
    N_RAIL_BAD_GEOM_TIMER,
    N_RAIL_CAPTURE_DELAY,
    N_RAIL_CAPTURE_TIMEOUT,
    N_RAIL_ENTRY_MARKER,
    N_RAIL_ENTRY_TIMER_A,
    N_RAIL_ENTRY_TIMER_B,
    N_RAIL_RETURN_TIMER,
    N_RAIL_SCALAR_0,
    N_RAIL_SCALAR_1,
    N_RAIL_SCALAR_2,
    N_STEERING_ENVELOPE,
    N_TEAM_GAUGE_CHARGE,
    SURF_HW,
    SURF_MR,
    RouteGpuData,
    VehicleTuning,
    WarpSimState,
)

wp.set_module_options(PHYSICS_OPTIONS)

# Exact IEEE-754 float32 bit constants from client/src/driving/orientation-math.ts
QUAT_INTERP_SHAPE = wp.constant(0.8227968811988831)    # bits 1062380241
QUAT_INTERP_SCALE = wp.constant(0.5854921936988831)    # bits 1058398929
QUAT_NORM_OFFSET = wp.constant(0.9590659737586975)     # bits 1064666457
QUAT_NORM_SLOPE = wp.constant(-0.5325155854225159)     # bits 3204993777
QUAT_NORM_BIAS = wp.constant(1.0214351415634155)       # bits 1065533027
QUAT_NORM_T1 = wp.constant(0.9152119755744934)         # bits 1063930709
QUAT_NORM_T2 = wp.constant(0.6521196961402893)         # bits 1059516753

RELEASE_PI = wp.constant(3.141592025756836)
RAIL_STEP = wp.constant(0.20000000298023224)
ROUTE_TOL = wp.constant(0.10000000149011612)
OBS_THIRD = wp.constant(0.3333300054073334)
HALF_HEIGHT = wp.constant(0.5)
START_OBSTACLE_PHASE_MS = 448


# ---------------------------------------------------------------------------
# Structs returned by @wp.func helpers
# ---------------------------------------------------------------------------

@wp.struct
class WorldRayHit:
    hit: int
    fraction: float
    point: wp.vec3
    normal: wp.vec3
    aux: wp.vec3
    surf_vel: wp.vec3
    obs_source: int
    surf_code: int
    road_factor: float
    rail_id: int
    cmd_kind: int
    cmd_p0: float
    cmd_p1: float
    cmd_p2: float
    cmd_p3: float


@wp.struct
class RouteSampleResult:
    sampled: int
    is_rail: int
    point: wp.vec3
    direction: wp.vec3
    up: wp.vec3


# ---------------------------------------------------------------------------
# 1. Float32 Orientation Math (mirrors client/src/driving/orientation-math.ts)
# ---------------------------------------------------------------------------

@wp.func
def body_basis_matrix(r: wp.vec3, f: wp.vec3, u: wp.vec3) -> wp.mat33:
    return wp.mat33(
        r[0], -f[0], u[0],
        -r[2], f[2], -u[2],
        r[1], -f[1], u[1],
    )


@wp.func
def basis_right(m: wp.mat33) -> wp.vec3:
    return wp.vec3(m[0, 0], m[2, 0], -m[1, 0])


@wp.func
def basis_forward(m: wp.mat33) -> wp.vec3:
    return wp.vec3(-m[0, 1], -m[2, 1], m[1, 1])


@wp.func
def basis_up(m: wp.mat33) -> wp.vec3:
    return wp.vec3(m[0, 2], m[2, 2], -m[1, 2])


@wp.func
def ang_vel_route_basis(ang: wp.vec3) -> wp.vec3:
    return wp.vec3(ang[0], -ang[2], ang[1])


@wp.func
def mat33_mul_f32(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    return wp.mat33(
        (a[0, 0] * b[0, 0] + a[0, 1] * b[1, 0]) + a[0, 2] * b[2, 0],
        (a[0, 0] * b[0, 1] + a[0, 1] * b[1, 1]) + a[0, 2] * b[2, 1],
        (a[0, 0] * b[0, 2] + a[0, 1] * b[1, 2]) + a[0, 2] * b[2, 2],
        (a[1, 0] * b[0, 0] + a[1, 1] * b[1, 0]) + a[1, 2] * b[2, 0],
        (a[1, 0] * b[0, 1] + a[1, 1] * b[1, 1]) + a[1, 2] * b[2, 1],
        (a[1, 0] * b[0, 2] + a[1, 1] * b[1, 2]) + a[1, 2] * b[2, 2],
        (a[2, 0] * b[0, 0] + a[2, 1] * b[1, 0]) + a[2, 2] * b[2, 0],
        (a[2, 0] * b[0, 1] + a[2, 1] * b[1, 1]) + a[2, 2] * b[2, 1],
        (a[2, 0] * b[0, 2] + a[2, 1] * b[1, 2]) + a[2, 2] * b[2, 2],
    )


@wp.func
def quat_from_mat33(m: wp.mat33) -> wp.vec4:
    """Returns vec4(w, x, y, z) matching orientation-math.ts quaternionFromMatrix."""
    trace = (m[0, 0] + m[1, 1]) + m[2, 2]
    if trace > 0.0:
        root = wp.sqrt(trace + 1.0)
        recip = 0.5 / root
        return wp.vec4(
            root * 0.5,
            (m[2, 1] - m[1, 2]) * recip,
            (m[0, 2] - m[2, 0]) * recip,
            (m[1, 0] - m[0, 1]) * recip,
        )
    if m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        root = wp.sqrt(((m[0, 0] - m[1, 1]) - m[2, 2]) + 1.0)
        recip = 0.5 / root
        return wp.vec4(
            (m[2, 1] - m[1, 2]) * recip,
            root * 0.5,
            (m[1, 0] + m[0, 1]) * recip,
            (m[2, 0] + m[0, 2]) * recip,
        )
    if m[1, 1] >= m[2, 2]:
        root = wp.sqrt(((m[1, 1] - m[2, 2]) - m[0, 0]) + 1.0)
        recip = 0.5 / root
        return wp.vec4(
            (m[0, 2] - m[2, 0]) * recip,
            (m[0, 1] + m[1, 0]) * recip,
            root * 0.5,
            (m[2, 1] + m[1, 2]) * recip,
        )
    root = wp.sqrt(((m[2, 2] - m[0, 0]) - m[1, 1]) + 1.0)
    recip = 0.5 / root
    return wp.vec4(
        (m[1, 0] - m[0, 1]) * recip,
        (m[0, 2] + m[2, 0]) * recip,
        (m[1, 2] + m[2, 1]) * recip,
        root * 0.5,
    )


@wp.func
def mat33_from_quat(q: wp.vec4) -> wp.mat33:
    """q = vec4(w, x, y, z)."""
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return wp.mat33(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
    )


@wp.func
def blend_quats_approx(q_from: wp.vec4, q_to: wp.vec4, prop: float) -> wp.vec4:
    """Matches orientation-math.ts blendQuaternions & track-prs-animation.ts approximateQuaternion."""
    align = (((q_to[1] * q_from[1] + q_to[0] * q_from[0]) + q_to[2] * q_from[2]) + q_to[3] * q_from[3])
    shape = 1.0 - align * QUAT_INTERP_SHAPE
    curve = (shape * shape) * QUAT_INTERP_SCALE
    w = float(0.0)
    if prop > 0.5:
        r = 1.0 - prop
        w = 1.0 - (((((r + r) - 3.0) * (curve * r) + 1.0) + curve) * r)
    else:
        w = ((((prop + prop) - 3.0) * (curve * prop) + 1.0) + curve) * prop
    mw = (q_to[0] - q_from[0]) * w + q_from[0]
    mx = (q_to[1] - q_from[1]) * w + q_from[1]
    my = (q_to[2] - q_from[2]) * w + q_from[2]
    mz = (q_to[3] - q_from[3]) * w + q_from[3]
    sq = (((mw * mw + mx * mx) + my * my) + mz * mz)
    inv = (sq - QUAT_NORM_OFFSET) * QUAT_NORM_SLOPE + QUAT_NORM_BIAS
    if sq <= QUAT_NORM_T1:
        inv = inv * ((((inv * inv) * sq - QUAT_NORM_OFFSET) * QUAT_NORM_SLOPE) + QUAT_NORM_BIAS)
        if sq <= QUAT_NORM_T2:
            inv = inv * ((((inv * inv) * sq - QUAT_NORM_OFFSET) * QUAT_NORM_SLOPE) + QUAT_NORM_BIAS)
    return wp.vec4(mw * inv, mx * inv, my * inv, mz * inv)


@wp.func
def relax_mat33_toward_identity(m: wp.mat33, prop: float) -> wp.mat33:
    q = quat_from_mat33(m)
    # dot(identity, q) = q.w
    if q[0] < 0.0:
        q = wp.vec4(-q[0], -q[1], -q[2], -q[3])
    return mat33_from_quat(blend_quats_approx(q, wp.vec4(1.0, 0.0, 0.0, 0.0), prop))


@wp.func
def integrate_orientation_f32(m: wp.mat33, av: wp.vec3, seconds: float) -> wp.mat33:
    q = quat_from_mat33(m)
    dw = ((0.0 - q[1] * av[0]) - q[2] * av[1]) - q[3] * av[2]
    dx = (q[0] * av[0] + q[2] * av[2]) - q[3] * av[1]
    dy = (q[0] * av[1] + q[3] * av[0]) - q[1] * av[2]
    dz = (q[0] * av[2] + q[1] * av[1]) - q[2] * av[0]
    hs = seconds * 0.5
    nw = q[0] + dw * hs
    nx = q[1] + dx * hs
    ny = q[2] + dy * hs
    nz = q[3] + dz * hs
    ln = wp.sqrt((((nw * nw + nx * nx) + ny * ny) + nz * nz))
    return mat33_from_quat(wp.vec4(nw / ln, nx / ln, ny / ln, nz / ln))


# ---------------------------------------------------------------------------
# 2. Route helpers (mirrors client/src/world/route.ts, gates.ts, route-state.ts)
# ---------------------------------------------------------------------------

@wp.func
def phys_dot(a: wp.vec3, b: wp.vec3) -> float:
    """Physics x, y, z dot accumulation (route-state.ts physicsDot)."""
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]


@wp.func
def route_unit(v: wp.vec3) -> wp.vec3:
    ln = k_len(v)
    if ln == 0.0:
        return wp.vec3(1.0, 1.0, -1.0)
    nz = -v[2]
    return wp.vec3(v[0] / ln, v[1] / ln, -(nz / ln))


@wp.func
def project_section_distance_gpu(
    pos: wp.vec3,
    sec: int,
    sec_length: wp.array(dtype=float),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
) -> float:
    f0 = frame_offsets[sec]
    f1 = frame_offsets[sec + 1]
    n = f1 - f0
    if n <= 0:
        return 0.0
    after = int(0)
    while after < n:
        fp = frame_pos[f0 + after]
        ff = frame_fwd[f0 + after]
        if k_dot(pos - fp, ff) < 0.0:
            break
        after += 1
    if after == 0:
        return 0.0
    dist = float(0.0)
    before = int(0)
    while before + 1 < after:
        dist = dist + k_len(frame_pos[f0 + before + 1] - frame_pos[f0 + before])
        before += 1
    local = float(0.0)
    if after == n:
        local = k_dot(pos - frame_pos[f0 + before], frame_fwd[f0 + before])
    else:
        seg = frame_pos[f0 + after] - frame_pos[f0 + before]
        if k_len(seg) > ROUTE_TOL:
            local = k_dot(pos - frame_pos[f0 + before], route_unit(seg))
            if local < 0.0:
                local = 0.0
        else:
            local = k_dot(pos - frame_pos[f0 + before], frame_fwd[f0 + before])
    dist = dist + local
    sl = sec_length[sec]
    return sl if dist > sl else dist


@wp.func
def sample_route_gpu(
    sec_in: int,
    local_d_in: float,
    lookahead: float,
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
) -> RouteSampleResult:
    res = RouteSampleResult()
    res.sampled = 0
    sec = sec_in
    local_d = local_d_in
    rem = wp.max(0.0, lookahead)
    iters = int(0)
    while rem > 0.0 and iters < 64:
        sl = sec_length[sec]
        if (local_d + rem) <= sl:
            break
        rem = rem - (sl - local_d)
        o0 = out_offsets[sec]
        o1 = out_offsets[sec + 1]
        if o1 <= o0:
            return res
        sec = out_target[o0]
        local_d = 0.0
        iters += 1
    local_d = local_d + rem
    res.is_rail = int(sec_is_rail[sec])
    f0 = frame_offsets[sec]
    f1 = frame_offsets[sec + 1]
    n = f1 - f0
    prec = float(0.0)
    for i in range(n - 1):
        p0 = frame_pos[f0 + i]
        p1 = frame_pos[f0 + i + 1]
        seg_len = k_len(p1 - p0)
        end_d = prec + seg_len
        if local_d >= prec and local_d <= end_d:
            frac = (local_d - prec) / seg_len if seg_len > 0.0 else 0.0
            res.sampled = 1
            res.point = p0 + (p1 - p0) * frac
            d0 = frame_fwd[f0 + i]
            d1 = frame_fwd[f0 + i + 1]
            res.direction = d0 + (d1 - d0) * frac
            u0 = frame_up[f0 + i]
            u1 = frame_up[f0 + i + 1]
            res.up = u0 + (u1 - u0) * frac
            return res
        prec = end_d
    return res


@wp.func
def _client_cross(a: wp.vec3, b: wp.vec3) -> wp.vec3:
    ax = a[0]
    az = -a[2]
    ay = a[1]
    bx = b[0]
    bz = -b[2]
    by = b[1]
    x = az * by - ay * bz
    ez = ay * bx - ax * by
    y = ax * bz - az * bx
    return wp.vec3(x, y, -ez)


@wp.func
def _crosses_gate_tri(a: wp.vec3, b: wp.vec3, c: wp.vec3, start: wp.vec3, motion: wp.vec3) -> int:
    ea = b - a
    eb = c - a
    perp = _client_cross(motion, eb)
    div = k_dot(ea, perp)
    if div > -0.00010000000474974513 and div < 0.0001:
        return 0
    inv = 1.0 / div
    sf = start - a
    u = k_dot(sf, perp) * inv
    if u < 0.0 or u > 1.0:
        return 0
    cr = _client_cross(sf, ea)
    v = k_dot(motion, cr) * inv
    if v < 0.0 or (u + v) > 1.0:
        return 0
    frac = k_dot(eb, cr) * inv
    return 1 if (frac >= 0.0 and frac <= 1.0) else 0


@wp.func
def route_gate_crossing_gpu(
    gate_tris: wp.array(dtype=wp.vec3),
    gate_norm: wp.array(dtype=wp.vec3),
    edge_idx: int,
    prev_pos: wp.vec3,
    curr_pos: wp.vec3,
) -> int:
    motion = curr_pos - prev_pos
    base = edge_idx * 6
    hit0 = _crosses_gate_tri(gate_tris[base + 0], gate_tris[base + 1], gate_tris[base + 2], prev_pos, motion)
    if hit0 == 0:
        hit1 = _crosses_gate_tri(gate_tris[base + 3], gate_tris[base + 4], gate_tris[base + 5], prev_pos, motion)
        if hit1 == 0:
            return 0
    return 1 if k_dot(motion, gate_norm[edge_idx]) >= 0.0 else -1


@wp.func
def associate_route_gpu(
    e: int,
    position: wp.vec3,
    num_sections: int,
    sec_length: wp.array(dtype=float),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
) -> int:
    selected = int(-1)
    best_sq = float(999999.0)
    for sec in range(num_sections):
        f0 = frame_offsets[sec]
        f1 = frame_offsets[sec + 1]
        n = f1 - f0
        for i in range(n - 1):
            sp = frame_pos[f0 + i]
            ep = frame_pos[f0 + i + 1]
            rev_seg = sp - ep
            from_end = position - ep
            along_end = phys_dot(rev_seg, from_end)
            if along_end < 0.0:
                sq = phys_dot(from_end, from_end)
                eu = frame_up[f0 + i + 1]
                if sq < best_sq and phys_dot(eu, from_end + eu * RAIL_STEP) > -ROUTE_TOL:
                    best_sq = sq
                    selected = -1
                continue
            from_start = position - sp
            if phys_dot(rev_seg * (-1.0), from_start) < 0.0:
                sq = phys_dot(from_start, from_start)
                su = frame_up[f0 + i]
                if sq < best_sq and phys_dot(su, from_start + su * RAIL_STEP) > -ROUTE_TOL:
                    best_sq = sq
                    selected = -1
                continue
            frac = along_end / phys_dot(rev_seg, rev_seg)
            foot = ep + rev_seg * frac
            delta = position - foot
            sq = phys_dot(delta, delta)
            eu = frame_up[f0 + i + 1]
            if sq < best_sq and phys_dot(eu, delta + eu * RAIL_STEP) > -ROUTE_TOL:
                best_sq = sq
                selected = sec
    if selected < 0:
        return 0
    ld = project_section_distance_gpu(position, selected, sec_length, frame_offsets, frame_pos, frame_fwd)
    route_sec[e] = selected
    route_local_d[e] = ld
    route_dist[e] = route_comp_d[e] + ld
    return 1


# ---------------------------------------------------------------------------
# 3. Moving Obstacle PRS & Matrix Transforms
# ---------------------------------------------------------------------------

@wp.func
def obs_transform_point(
    m: wp.array3d(dtype=float),
    e: int,
    node: int,
    p: wp.vec3,
) -> wp.vec3:
    """transformObstaclePoint(point, matrix): model -> collision world (x, z, -y)."""
    mx = ((m[e, node, 0] * p[0] + m[e, node, 4] * p[1]) + m[e, node, 8] * p[2]) + m[e, node, 12]
    my = ((m[e, node, 1] * p[0] + m[e, node, 5] * p[1]) + m[e, node, 9] * p[2]) + m[e, node, 13]
    mz = ((m[e, node, 2] * p[0] + m[e, node, 6] * p[1]) + m[e, node, 10] * p[2]) + m[e, node, 14]
    return wp.vec3(mx, mz, -my)


@wp.func
def obs_inv_transform_point(
    inv_m: wp.array3d(dtype=float),
    e: int,
    node: int,
    w: wp.vec3,
) -> wp.vec3:
    return wp.vec3(
        inv_m[e, node, 0] * w[0] + inv_m[e, node, 1] * w[1] + inv_m[e, node, 2] * w[2] + inv_m[e, node, 9],
        inv_m[e, node, 3] * w[0] + inv_m[e, node, 4] * w[1] + inv_m[e, node, 5] * w[2] + inv_m[e, node, 10],
        inv_m[e, node, 6] * w[0] + inv_m[e, node, 7] * w[1] + inv_m[e, node, 8] * w[2] + inv_m[e, node, 11],
    )


@wp.func
def compute_obs_world_inv(
    src_m: wp.array3d(dtype=float),
    dst_inv: wp.array3d(dtype=float),
    e: int,
    node: int,
):
    a = wp.mat33(
        src_m[e, node, 0], src_m[e, node, 4], src_m[e, node, 8],
        src_m[e, node, 2], src_m[e, node, 6], src_m[e, node, 10],
        -src_m[e, node, 1], -src_m[e, node, 5], -src_m[e, node, 9],
    )
    det = wp.determinant(a)
    if wp.abs(det) <= 1.0e-12:
        dst_inv[e, node, 15] = 0.0
        return
    ia = wp.inverse(a)
    t = wp.vec3(src_m[e, node, 12], src_m[e, node, 14], -src_m[e, node, 13])
    it = -(ia * t)
    dst_inv[e, node, 0] = ia[0, 0]
    dst_inv[e, node, 1] = ia[0, 1]
    dst_inv[e, node, 2] = ia[0, 2]
    dst_inv[e, node, 3] = ia[1, 0]
    dst_inv[e, node, 4] = ia[1, 1]
    dst_inv[e, node, 5] = ia[1, 2]
    dst_inv[e, node, 6] = ia[2, 0]
    dst_inv[e, node, 7] = ia[2, 1]
    dst_inv[e, node, 8] = ia[2, 2]
    dst_inv[e, node, 9] = it[0]
    dst_inv[e, node, 10] = it[1]
    dst_inv[e, node, 11] = it[2]
    dst_inv[e, node, 15] = 1.0


@wp.func
def _obs_tri_normal(a: wp.vec3, b: wp.vec3, c: wp.vec3, fallback: wp.vec3) -> wp.vec3:
    ab = b - a
    ac = c - a
    cr = k_cross(ab, ac)
    ln = k_len(cr)
    if ln > 0.0:
        return wp.vec3(cr[0] / ln, cr[1] / ln, cr[2] / ln)
    return fallback


@wp.func
def _obs_tri_center(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    return wp.vec3(
        ((a[0] + b[0]) + c[0]) * OBS_THIRD,
        ((a[1] + b[1]) + c[1]) * OBS_THIRD,
        ((a[2] + b[2]) + c[2]) * OBS_THIRD,
    )


@wp.func
def _map_prs_time(
    phase_word: wp.uint32,
    freq: float,
    cycle_mode: int,
    tick_u32: wp.uint32,
    range_start: int,
    range_stop: int,
    e: int,
    node: int,
    prs_anchor: wp.array2d(dtype=int),
    prs_prev_cycle: wp.array2d(dtype=int),
    prs_rev_half: wp.array2d(dtype=int),
) -> int:
    anc = wp.uint32(prs_anchor[e, node])
    if anc == wp.uint32(0) and tick_u32 != wp.uint32(0):
        anc = tick_u32
        prs_anchor[e, node] = int(anc)
    begin = anc + phase_word
    elapsed = wp.uint32(0)
    if tick_u32 >= begin:
        elapsed = tick_u32 + phase_word - anc
    if freq != 1.0:
        elapsed = wp.uint32(wp.trunc(float(elapsed) * freq))
    raw_span = wp.uint32(range_stop - range_start)
    span = wp.uint32(wp.trunc(float(raw_span) * freq))
    if span == wp.uint32(0):
        return int(elapsed)
    if cycle_mode == 0:
        return int(elapsed % span) + range_start
    if cycle_mode == 1:
        cyc = int(elapsed / span)
        if cyc != prs_prev_cycle[e, node]:
            prs_rev_half[e, node] = 1 - prs_rev_half[e, node]
        prs_prev_cycle[e, node] = cyc
        off = elapsed % span
        if prs_rev_half[e, node] != 0:
            return int(span - off)
        return int(off)
    if cycle_mode == 2:
        el_i = int(elapsed)
        if el_i < range_start:
            return range_start
        if el_i > range_stop:
            return range_stop
        return el_i
    return int(tick_u32)


@wp.func
def _key_ratio_u32(t0: int, t1: int, tm: int) -> float:
    span = wp.uint32(t1 - t0)
    if span == wp.uint32(0):
        return 0.0
    return float(wp.uint32(tm - t0)) / float(span)


@wp.func
def _sample_vec3_channel(
    off: int,
    cnt: int,
    ktype: int,
    tm: int,
    times: wp.array(dtype=int),
    vals: wp.array(dtype=wp.vec3),
) -> wp.vec3:
    idx = int(0)
    while idx + 1 < cnt and tm > times[off + idx + 1]:
        idx += 1
    second = idx + 1 if idx + 1 < cnt else cnt - 1
    if idx == second or ktype == 3:
        return vals[off + idx]
    ratio = _key_ratio_u32(times[off + idx], times[off + second], tm)
    comp = 1.0 - ratio
    v0 = vals[off + idx]
    v1 = vals[off + second]
    return wp.vec3(v0[0] * comp + v1[0] * ratio, v0[1] * comp + v1[1] * ratio, v0[2] * comp + v1[2] * ratio)


@wp.func
def _sample_scalar_channel(
    off: int,
    cnt: int,
    ktype: int,
    tm: int,
    times: wp.array(dtype=int),
    vals: wp.array(dtype=float),
    sc_in: wp.array(dtype=float),
    sc_out: wp.array(dtype=float),
) -> float:
    idx = int(0)
    while idx + 1 < cnt and tm > times[off + idx + 1]:
        idx += 1
    second = idx + 1 if idx + 1 < cnt else cnt - 1
    if idx == second or ktype == 3:
        return vals[off + idx]
    ratio = _key_ratio_u32(times[off + idx], times[off + second], tm)
    v0 = vals[off + idx]
    v1 = vals[off + second]
    delta = v1 - v0
    out0 = sc_out[off + idx]
    in1 = sc_in[off + second]
    c = (out0 + in1) - 2.0 * delta
    c = c * ratio + (3.0 * delta - (2.0 * out0 + in1))
    c = c * ratio + out0
    return c * ratio + v0


@wp.func
def _quat_mul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    return wp.vec4(
        (((a[0] * b[0] - a[1] * b[1]) - a[2] * b[2]) - a[3] * b[3]),
        (((a[0] * b[1] + a[1] * b[0]) + a[2] * b[3]) - a[3] * b[2]),
        (((a[0] * b[2] - a[1] * b[3]) + a[2] * b[0]) + a[3] * b[1]),
        (((a[0] * b[3] + a[1] * b[2]) - a[2] * b[1]) + a[3] * b[0]),
    )


@wp.func
def render_obstacles_for_env(
    e: int,
    time_ms: int,
    num_nodes: int,
    node_parent: wp.array(dtype=int),
    node_base_pos: wp.array(dtype=wp.vec3),
    node_base_scale: wp.array(dtype=wp.vec3),
    node_base_basis: wp.array2d(dtype=float),
    node_has_prs: wp.array(dtype=int),
    node_prs_phase: wp.array(dtype=wp.uint32),
    node_prs_freq: wp.array(dtype=float),
    node_prs_cycle: wp.array(dtype=int),
    prs_pos_desc: wp.array2d(dtype=int),
    prs_scl_desc: wp.array2d(dtype=int),
    prs_rot_kind: wp.array(dtype=int),
    prs_rot_range: wp.array2d(dtype=int),
    prs_rot_q_desc: wp.array2d(dtype=int),
    prs_rot_e_desc: wp.array2d(dtype=int),
    prs_vec3_times: wp.array(dtype=int),
    prs_vec3_vals: wp.array(dtype=wp.vec3),
    prs_quat_times: wp.array(dtype=int),
    prs_quat_vals: wp.array(dtype=wp.vec4),
    prs_sc_times: wp.array(dtype=int),
    prs_sc_vals: wp.array(dtype=float),
    prs_sc_in: wp.array(dtype=float),
    prs_sc_out: wp.array(dtype=float),
    obs_prs_anchor: wp.array2d(dtype=int),
    obs_prs_prev_cycle: wp.array2d(dtype=int),
    obs_prs_rev_half: wp.array2d(dtype=int),
    obs_node_mat: wp.array3d(dtype=float),
):
    """Evaluate TrackPrs + topological parent->child 4x4 col-major matrices into obs_node_mat."""
    tick_u32 = wp.uint32(time_ms)
    for nd in range(num_nodes):
        pos = node_base_pos[nd]
        scl = node_base_scale[nd]
        b00 = node_base_basis[nd, 0]
        b01 = node_base_basis[nd, 1]
        b02 = node_base_basis[nd, 2]
        b10 = node_base_basis[nd, 3]
        b11 = node_base_basis[nd, 4]
        b12 = node_base_basis[nd, 5]
        b20 = node_base_basis[nd, 6]
        b21 = node_base_basis[nd, 7]
        b22 = node_base_basis[nd, 8]

        if node_has_prs[nd] != 0:
            pw = node_prs_phase[nd]
            fr = node_prs_freq[nd]
            cm = node_prs_cycle[nd]
            # Position channel
            pcnt = prs_pos_desc[nd, 1]
            if pcnt > 0:
                mt = _map_prs_time(
                    pw, fr, cm, tick_u32, prs_pos_desc[nd, 3], prs_pos_desc[nd, 4],
                    e, nd, obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half,
                )
                pos = _sample_vec3_channel(
                    prs_pos_desc[nd, 0], pcnt, prs_pos_desc[nd, 2], mt,
                    prs_vec3_times, prs_vec3_vals,
                )
            # Rotation channel
            rk = prs_rot_kind[nd]
            if rk == 2:
                qcnt = prs_rot_q_desc[nd, 1]
                qoff = prs_rot_q_desc[nd, 0]
                mt = _map_prs_time(
                    pw, fr, cm, tick_u32, prs_rot_range[nd, 0], prs_rot_range[nd, 1],
                    e, nd, obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half,
                )
                qi = int(0)
                while qi + 1 < qcnt and mt > prs_quat_times[qoff + qi + 1]:
                    qi += 1
                qj = qi + 1 if qi + 1 < qcnt else qcnt - 1
                q = prs_quat_vals[qoff + qi]
                if qi != qj:
                    rat = _key_ratio_u32(prs_quat_times[qoff + qi], prs_quat_times[qoff + qj], mt)
                    q = blend_quats_approx(q, prs_quat_vals[qoff + qj], rat)
                rm = mat33_from_quat(q)
                b00 = rm[0, 0]
                b01 = rm[0, 1]
                b02 = rm[0, 2]
                b10 = rm[1, 0]
                b11 = rm[1, 1]
                b12 = rm[1, 2]
                b20 = rm[2, 0]
                b21 = rm[2, 1]
                b22 = rm[2, 2]
            elif rk == 3:
                mt = _map_prs_time(
                    pw, fr, cm, tick_u32, prs_rot_range[nd, 0], prs_rot_range[nd, 1],
                    e, nd, obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half,
                )
                rx = _sample_scalar_channel(
                    prs_rot_e_desc[nd, 0], prs_rot_e_desc[nd, 1], prs_rot_e_desc[nd, 2], mt,
                    prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
                )
                ry = _sample_scalar_channel(
                    prs_rot_e_desc[nd, 3], prs_rot_e_desc[nd, 4], prs_rot_e_desc[nd, 5], mt,
                    prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
                )
                rz = _sample_scalar_channel(
                    prs_rot_e_desc[nd, 6], prs_rot_e_desc[nd, 7], prs_rot_e_desc[nd, 8], mt,
                    prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
                )
                qz = wp.vec4(wp.cos(rz * 0.5), 0.0, 0.0, wp.sin(rz * 0.5))
                qy = wp.vec4(wp.cos(ry * 0.5), 0.0, wp.sin(ry * 0.5), 0.0)
                qx = wp.vec4(wp.cos(rx * 0.5), wp.sin(rx * 0.5), 0.0, 0.0)
                qzyx = _quat_mul(_quat_mul(qz, qy), qx)
                rm = mat33_from_quat(qzyx)
                b00 = rm[0, 0]
                b01 = rm[0, 1]
                b02 = rm[0, 2]
                b10 = rm[1, 0]
                b11 = rm[1, 1]
                b12 = rm[1, 2]
                b20 = rm[2, 0]
                b21 = rm[2, 1]
                b22 = rm[2, 2]
            # Scale channel
            scnt = prs_scl_desc[nd, 1]
            if scnt > 0:
                mt = _map_prs_time(
                    pw, fr, cm, tick_u32, prs_scl_desc[nd, 3], prs_scl_desc[nd, 4],
                    e, nd, obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half,
                )
                scl = _sample_vec3_channel(
                    prs_scl_desc[nd, 0], scnt, prs_scl_desc[nd, 2], mt,
                    prs_vec3_times, prs_vec3_vals,
                )

        # Compose local col-major 4x4 matrix
        l0 = b00 * scl[0]
        l1 = b10 * scl[0]
        l2 = b20 * scl[0]
        l4 = b01 * scl[1]
        l5 = b11 * scl[1]
        l6 = b21 * scl[1]
        l8 = b02 * scl[2]
        l9 = b12 * scl[2]
        l10 = b22 * scl[2]
        l12 = pos[0]
        l13 = pos[1]
        l14 = pos[2]

        par = node_parent[nd]
        if par < 0:
            obs_node_mat[e, nd, 0] = l0
            obs_node_mat[e, nd, 1] = l1
            obs_node_mat[e, nd, 2] = l2
            obs_node_mat[e, nd, 3] = 0.0
            obs_node_mat[e, nd, 4] = l4
            obs_node_mat[e, nd, 5] = l5
            obs_node_mat[e, nd, 6] = l6
            obs_node_mat[e, nd, 7] = 0.0
            obs_node_mat[e, nd, 8] = l8
            obs_node_mat[e, nd, 9] = l9
            obs_node_mat[e, nd, 10] = l10
            obs_node_mat[e, nd, 11] = 0.0
            obs_node_mat[e, nd, 12] = l12
            obs_node_mat[e, nd, 13] = l13
            obs_node_mat[e, nd, 14] = l14
            obs_node_mat[e, nd, 15] = 1.0
        else:
            # World = parent * local (both affine col-major, bottom row [0,0,0,1])
            for row in range(3):
                p0 = obs_node_mat[e, par, 0 + row]
                p1 = obs_node_mat[e, par, 4 + row]
                p2 = obs_node_mat[e, par, 8 + row]
                p3 = obs_node_mat[e, par, 12 + row]
                obs_node_mat[e, nd, 0 + row] = p0 * l0 + p1 * l1 + p2 * l2
                obs_node_mat[e, nd, 4 + row] = p0 * l4 + p1 * l5 + p2 * l6
                obs_node_mat[e, nd, 8 + row] = p0 * l8 + p1 * l9 + p2 * l10
                obs_node_mat[e, nd, 12 + row] = p0 * l12 + p1 * l13 + p2 * l14 + p3
            obs_node_mat[e, nd, 3] = 0.0
            obs_node_mat[e, nd, 7] = 0.0
            obs_node_mat[e, nd, 11] = 0.0
            obs_node_mat[e, nd, 15] = 1.0


@wp.func
def step_obstacles_post_kart(
    e: int,
    now_ms: int,
    kart_pos: wp.vec3,
    num_anim: int,
    anim_node_offset: wp.array(dtype=int),
    anim_node_count: wp.array(dtype=int),
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    obs_node_mat: wp.array3d(dtype=float),
    obs_anim_paired: wp.array2d(dtype=int),
    obs_anim_last_ms: wp.array2d(dtype=int),
    obs_anim_reg_center: wp.array2d(dtype=wp.vec3),
    obs_anim_radius: wp.array2d(dtype=float),
    obs_has_prev: wp.array2d(dtype=int),
    obs_cur_mat: wp.array3d(dtype=float),
    obs_prev_center: wp.array2d(dtype=wp.vec3),
    obs_cur_norm: wp.array2d(dtype=wp.vec3),
    obs_cur_motion: wp.array2d(dtype=wp.vec3),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
):
    """Exact NormalRaceCoordinator obstacle pipeline after kart.update(now):
       1) updateWorldObstacles(now, kart_pos) using PREVIOUSLY rendered obs_node_mat
       2) registerWorldObstaclePair(kart_pos) (up to 8 nearby animators)
       3) commitWorldObstacleSnapshot() -> obs_snap_* for NEXT tick's physics.
    """
    now_u = wp.uint32(now_ms)
    # 1. updateWorldObstacles
    for a in range(num_anim):
        last_ms = obs_anim_last_ms[e, a]
        first = int(1) if last_ms == 0 else int(0)
        if first != 0:
            obs_anim_last_ms[e, a] = now_ms
            last_ms = now_ms
        throttled = int(0)
        if first == 0 and obs_anim_paired[e, a] != 0:
            dt_u = now_u - wp.uint32(last_ms)
            if dt_u < wp.uint32(333):
                rng = obs_anim_radius[e, a] * 4.0 + 10.0
                c = obs_anim_reg_center[e, a]
                dx = c[0] - kart_pos[0]
                dy = c[1] - kart_pos[1]
                dz = c[2] - kart_pos[2]
                dsq = (dx * dx + dz * dz) + dy * dy
                if dsq > rng * rng:
                    throttled = 1
        if throttled != 0:
            continue

        elapsed_u = now_u - wp.uint32(last_ms)
        has_p = obs_has_prev[e, a]
        m0 = anim_mesh_start[a]
        mc = anim_mesh_count[a]
        # Copy rendered matrices into obs_cur_mat for this animator's nodes
        n0 = anim_node_offset[a]
        nc = anim_node_count[a]
        for ni in range(nc):
            gnd = n0 + ni
            for k in range(16):
                obs_cur_mat[e, gnd, k] = obs_node_mat[e, gnd, k]

        # Pass A: transform triangles, compute normal, motion, and mean center
        cx_sum = float(0.0)
        cy_sum = float(0.0)
        cz_sum = float(0.0)
        total_t = int(0)
        for mi in range(mc):
            m = m0 + mi
            gnd = obs_mesh_node_idx[m]
            toff = obs_mesh_tri_off[m]
            tcnt = obs_mesh_tri_cnt[m]
            for ti in range(tcnt):
                gt = toff + ti
                va = obs_transform_point(obs_cur_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                vb = obs_transform_point(obs_cur_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                vc = obs_transform_point(obs_cur_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                obs_cur_norm[e, gt] = _obs_tri_normal(va, vb, vc, obs_cur_norm[e, gt])
                ctr = _obs_tri_center(va, vb, vc)
                if has_p != 0 and elapsed_u != wp.uint32(0):
                    pc = obs_prev_center[e, gt]
                    el_f = float(elapsed_u)
                    obs_cur_motion[e, gt] = wp.vec3(
                        ((ctr[0] - pc[0]) * 1000.0) / el_f,
                        ((ctr[1] - pc[1]) * 1000.0) / el_f,
                        ((ctr[2] - pc[2]) * 1000.0) / el_f,
                    )
                obs_prev_center[e, gt] = ctr
                cx_sum = cx_sum + ctr[0]
                cy_sum = cy_sum + ctr[1]
                cz_sum = cz_sum + ctr[2]
                total_t += 1

        center = wp.vec3(0.0, 0.0, 0.0)
        if total_t > 0:
            inv_t = float(total_t)
            center = wp.vec3(cx_sum / inv_t, cy_sum / inv_t, cz_sum / inv_t)
        obs_anim_reg_center[e, a] = center
        obs_anim_last_ms[e, a] = now_ms
        next_has_p = has_p if has_p > 0 else 1
        if has_p != 0 and elapsed_u != wp.uint32(0):
            next_has_p = 2
        obs_has_prev[e, a] = next_has_p

        # Pass B: compute obstacleTriangleRadius around center
        max_sq = float(0.0)
        for mi in range(mc):
            m = m0 + mi
            gnd = obs_mesh_node_idx[m]
            toff = obs_mesh_tri_off[m]
            tcnt = obs_mesh_tri_cnt[m]
            for ti in range(tcnt):
                gt = toff + ti
                for vi in range(3):
                    vp = obs_transform_point(obs_cur_mat, e, gnd, obs_local_verts[gt * 3 + vi])
                    dx = vp[0] - center[0]
                    dy = vp[1] - center[1]
                    dz = vp[2] - center[2]
                    sq = dx * dx + dy * dy + dz * dz
                    if sq > max_sq:
                        max_sq = sq
        obs_anim_radius[e, a] = wp.sqrt(max_sq)

    # 2 & 3. registerWorldObstaclePair + commitWorldObstacleSnapshot
    reg = int(0)
    for a in range(num_anim):
        # p3553 marks every animator paired during registration loop
        obs_anim_paired[e, a] = 1
        c = obs_anim_reg_center[e, a]
        rad = obs_anim_radius[e, a] * 4.0
        dx = c[0] - kart_pos[0]
        dy = c[1] - kart_pos[1]
        dz = c[2] - kart_pos[2]
        dsq = (dx * dx + dz * dz) + dy * dy
        if dsq < rad * rad and reg < MAX_ACTIVE_ANIM:
            obs_active_anim[e, reg] = a
            reg += 1
            # Commit this animator's cur matrices, inverse matrices, normals & motions into snapshot
            n0 = anim_node_offset[a]
            nc = anim_node_count[a]
            for ni in range(nc):
                gnd = n0 + ni
                for k in range(16):
                    obs_snap_mat[e, gnd, k] = obs_cur_mat[e, gnd, k]
                compute_obs_world_inv(obs_snap_mat, obs_snap_inv_mat, e, gnd)
            m0 = anim_mesh_start[a]
            mc = anim_mesh_count[a]
            for mi in range(mc):
                m = m0 + mi
                toff = obs_mesh_tri_off[m]
                tcnt = obs_mesh_tri_cnt[m]
                for ti in range(tcnt):
                    gt = toff + ti
                    obs_snap_norm[e, gt] = obs_cur_norm[e, gt]
                    obs_snap_motion[e, gt] = obs_cur_motion[e, gt]
    obs_active_count[e] = reg


# ---------------------------------------------------------------------------
# 4. Combined Static + 1-Tick Lagged Moving Obstacle World Ray Query
#    (Static road wins exact fraction ties; obstacles use strict < tie rule)
# ---------------------------------------------------------------------------

@wp.func
def world_ray_query(
    e: int,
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
    # Moving obstacle snapshot
    has_obstacles: int,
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
    # Query params
    origin: wp.vec3,
    movement: wp.vec3,
    include_walls: int,
) -> WorldRayHit:
    out = WorldRayHit()
    out.hit = 0
    out.fraction = INF_F32
    out.road_factor = 1.0
    out.aux = wp.vec3(0.0, 1.0, 0.0)

    sres = query_static_ray(
        strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        origin, movement, include_walls,
    )
    road_frac = sres[0]
    road_tri = int(sres[1])

    obs_frac = INF_F32
    obs_tri = int(-1)
    if has_obstacles != 0:
        acnt = obs_active_count[e]
        end_pt = origin + movement
        for slot in range(acnt):
            a = obs_active_anim[e, slot]
            m0 = anim_mesh_start[a]
            mc = anim_mesh_count[a]
            for mi in range(mc):
                m = m0 + mi
                gnd = obs_mesh_node_idx[m]
                toff = obs_mesh_tri_off[m]
                tcnt = obs_mesh_tri_cnt[m]
                if obs_snap_inv_mat[e, gnd, 15] > 0.5:
                    lo0 = obs_inv_transform_point(obs_snap_inv_mat, e, gnd, origin)
                    lo1 = obs_inv_transform_point(obs_snap_inv_mat, e, gnd, end_pt)
                    lmin = wp.vec3(
                        wp.min(lo0[0], lo1[0]) - 1.0e-3,
                        wp.min(lo0[1], lo1[1]) - 1.0e-3,
                        wp.min(lo0[2], lo1[2]) - 1.0e-3,
                    )
                    lmax = wp.vec3(
                        wp.max(lo0[0], lo1[0]) + 1.0e-3,
                        wp.max(lo0[1], lo1[1]) + 1.0e-3,
                        wp.max(lo0[2], lo1[2]) + 1.0e-3,
                    )
                    q = wp.mesh_query_aabb(obs_mesh_ids[m], lmin, lmax)
                    lti = int(0)
                    while wp.mesh_query_aabb_next(q, lti):
                        gt = toff + lti
                        nrm = obs_snap_norm[e, gt]
                        if include_walls == 0 and wp.abs(nrm[1]) < FLOOR_NORMAL_Y:
                            continue
                        wa = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        wb = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        wc = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        frac = ray_tri_fraction_f32(wa, wb, wc, origin, movement)
                        if frac <= 1.0 and (frac < obs_frac or (frac == obs_frac and (obs_tri < 0 or gt < obs_tri))):
                            obs_frac = frac
                            obs_tri = gt
                else:
                    for lti in range(tcnt):
                        gt = toff + lti
                        nrm = obs_snap_norm[e, gt]
                        if include_walls == 0 and wp.abs(nrm[1]) < FLOOR_NORMAL_Y:
                            continue
                        wa = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        wb = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        wc = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        frac = ray_tri_fraction_f32(wa, wb, wc, origin, movement)
                        if frac <= 1.0 and frac < obs_frac:
                            obs_frac = frac
                            obs_tri = gt

    # collision-routing.ts: obstacle wins strictly only if obs_frac < road_frac (static road wins ties!)
    if obs_tri >= 0 and (road_tri < 0 or obs_frac < road_frac):
        out.hit = 1
        out.fraction = obs_frac
        out.point = wp.vec3(
            origin[0] + movement[0] * obs_frac,
            origin[1] + movement[1] * obs_frac,
            origin[2] + movement[2] * obs_frac,
        )
        out.normal = obs_snap_norm[e, obs_tri]
        out.aux = wp.vec3(0.0, 1.0, 0.0)
        out.surf_vel = obs_snap_motion[e, obs_tri]
        out.obs_source = 1
        out.surf_code = 0
        out.road_factor = 1.0
        out.rail_id = 0
        out.cmd_kind = 0
        return out

    if road_tri >= 0:
        out.hit = 1
        out.fraction = road_frac
        out.point = wp.vec3(
            origin[0] + movement[0] * road_frac,
            origin[1] + movement[1] * road_frac,
            origin[2] + movement[2] * road_frac,
        )
        out.normal = tri_normals[road_tri]
        out.aux = tri_aux[road_tri]
        out.surf_vel = wp.vec3(0.0, 0.0, 0.0)
        out.obs_source = 0
        out.surf_code = tri_surface_code[road_tri]
        out.road_factor = tri_road_factor[road_tri]
        out.rail_id = tri_rail_id[road_tri]
        out.cmd_kind = tri_road_cmd_kind[road_tri]
        out.cmd_p0 = tri_road_cmd_params[road_tri, 0]
        out.cmd_p1 = tri_road_cmd_params[road_tri, 1]
        out.cmd_p2 = tri_road_cmd_params[road_tri, 2]
        out.cmd_p3 = tri_road_cmd_params[road_tri, 3]
        return out

    return out


# ---------------------------------------------------------------------------
# 5. Full-3D Rail Transitions, Capture, Frame Production, and Dynamics
# ---------------------------------------------------------------------------

@wp.func
def enter_rail_mode_gpu(
    e: int,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
):
    mm = i32[I_MOTION_MODE, e]
    if mm == 2 or mm == 3:
        return
    i32[I_MOTION_MODE, e] = 1
    num[N_RAIL_CAPTURE_DELAY, e] = 0.009999999776482582
    timeout = float(1.6180000305175781)
    kmh = num[N_BODY_SPEED, e] * 3.5999999046325684
    if kmh < 100.0:
        diff = 100.0 - kmh
        timeout = timeout + (diff * diff) / 1000.0
    num[N_RAIL_CAPTURE_TIMEOUT, e] = timeout
    rail_rel_0[e] = wp.vec3(1.0, 0.0, 0.0)
    rail_rel_1[e] = wp.vec3(0.0, 1.0, 0.0)
    rail_rel_2[e] = wp.vec3(0.0, 0.0, 1.0)
    num[N_RAIL_SCALAR_0, e] = 0.0
    num[N_RAIL_SCALAR_1, e] = 0.0
    num[N_RAIL_SCALAR_2, e] = 0.0
    num[N_RAIL_BAD_GEOM_TIMER, e] = 0.0


@wp.func
def request_motion_mode_gpu(
    e: int,
    lift_from_rail: int,
    next_mode: int,
    up: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
):
    prev = i32[I_MOTION_MODE, e]
    if lift_from_rail != 0 and (prev == 2 or prev == 3):
        u = up[e]
        staged_f[e] = wp.vec3(u[0] * 600000.0, u[1] * 600000.0, u[2] * 600000.0)
    if prev != 0:
        num[N_RAIL_RETURN_TIMER, e] = 1.0 if next_mode == 5 else 0.10000000149011612
        i32[I_MOTION_MODE, e] = next_mode


@wp.func
def produce_rail_frame_gpu(
    e: int,
    seconds: float,
    pos: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_point: wp.array(dtype=wp.vec3),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_has_frame: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
) -> int:
    p = pos[e]
    sec = route_sec[e]
    ld = project_section_distance_gpu(p, sec, sec_length, frame_offsets, frame_pos, frame_fwd)
    route_local_d[e] = ld
    route_dist[e] = route_comp_d[e] + ld
    samp = sample_route_gpu(
        sec, ld, 1.0, sec_length, sec_is_rail, frame_offsets,
        frame_pos, frame_fwd, frame_up, out_offsets, out_target,
    )
    if samp.sampled == 0:
        return 0
    rail_point[e] = samp.point
    if samp.is_rail == 0:
        request_motion_mode_gpu(e, 1, 6, up, staged_f, num, i32)
        return 0
    disp = samp.point - p
    if k_len(disp) < 0.30000001192092896 or k_dot(disp, samp.direction) < 0.0:
        bgt = num[N_RAIL_BAD_GEOM_TIMER, e] + seconds
        num[N_RAIL_BAD_GEOM_TIMER, e] = bgt
        if bgt > 0.5:
            flg[F_RAIL_RESET_REQ, e] = 1
        return 0
    num[N_RAIL_BAD_GEOM_TIMER, e] = 0.0
    rev = wp.vec3(-samp.direction[0], -samp.direction[1], -samp.direction[2])
    rr = k_cross(rev, samp.up)
    ru = k_cross(rr, rev)
    rail_frame_0[e] = wp.vec3(rr[0], -samp.direction[0], ru[0])
    rail_frame_1[e] = wp.vec3(-rr[2], samp.direction[2], -ru[2])
    rail_frame_2[e] = wp.vec3(rr[1], -samp.direction[1], ru[1])
    rail_has_frame[e] = 1
    return 1


@wp.func
def capture_rail_gpu(
    e: int,
    seconds: float,
    tuning: VehicleTuning,
    rail_capture_dist: float,
    # World ray args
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
    has_obstacles: int,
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
    # Vehicle state
    pos: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_rail_id: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_point: wp.array(dtype=wp.vec3),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    # Route arrays
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
):
    if i32[I_MOTION_MODE, e] != 1:
        return
    rid = int(0)
    if wheel_grounded[e] != 0:
        rid = wheel_rail_id[e]
    else:
        u = up[e]
        hu = wp.vec3(u[0] * HALF_HEIGHT, u[1] * HALF_HEIGHT, u[2] * HALF_HEIGHT)
        p = pos[e]
        rh = world_ray_query(
            e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            p + hu, hu * (-2.0), 1,
        )
        if rh.hit != 0:
            rid = rh.rail_id

    if rid == 0:
        to = num[N_RAIL_CAPTURE_TIMEOUT, e] - seconds
        num[N_RAIL_CAPTURE_TIMEOUT, e] = to
        if to < 0.0:
            request_motion_mode_gpu(e, 0, 5, up, staged_f, num, i32)
        return

    delay = num[N_RAIL_CAPTURE_DELAY, e] - seconds
    num[N_RAIL_CAPTURE_DELAY, e] = delay
    if not (delay < 0.0):
        return

    samp = sample_route_gpu(
        route_sec[e], route_local_d[e], 0.0, sec_length, sec_is_rail, frame_offsets,
        frame_pos, frame_fwd, frame_up, out_offsets, out_target,
    )
    p = pos[e]
    if samp.sampled != 0 and k_len(p - samp.point) < rail_capture_dist and samp.point[1] < (p[1] + 1.0):
        ok = produce_rail_frame_gpu(
            e, 0.0, pos, up, staged_f, num, i32, flg,
            rail_point, rail_frame_0, rail_frame_1, rail_frame_2, rail_has_frame,
            route_sec, route_local_d, route_comp_d, route_dist,
            sec_length, sec_is_rail, frame_offsets, frame_pos, frame_fwd, frame_up,
            out_offsets, out_target,
        )
        if ok != 0:
            active_rail_id[e] = rid
            num[N_RAIL_ENTRY_TIMER_A, e] = (tuning.drift_trig_time * num[N_BODY_SPEED, e]) / 20.0
            num[N_RAIL_ENTRY_TIMER_B, e] = tuning.drift_trig_time * 0.5
            unfinished = (
                flg[F_DRIFT_TAIL_LATCH, e] != 0
                and (flg[F_ACTIVE_DRIFT, e] != 0 or flg[F_ONE_SUBSTEP_DRIFT, e] != 0 or flg[F_DRIFT_GAUGE_WINDOW, e] != 0)
                and not (num[N_DRIFT_B50, e] > 0.0)
                and not (num[N_DRIFT_B44, e] > 0.0)
            )
            flg[F_RAIL_DRIFT_BOOST_PENDING, e] = 1 if unfinished else 0
            i32[I_MOTION_MODE, e] = 2


@wp.func
def return_to_road_gpu(
    e: int,
    seconds: float,
    num_sections: int,
    # World ray args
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
    has_obstacles: int,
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
    # Vehicle & route
    pos: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_rail_id: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
):
    mm = i32[I_MOTION_MODE, e]
    if mm != 4 and mm != 5 and mm != 6:
        return
    has_road = int(0)
    rid = int(0)
    if wheel_grounded[e] != 0:
        has_road = 1 if wheel_obs_hit[e] == 0 else 0
        rid = wheel_rail_id[e]
    else:
        u = up[e]
        hu = wp.vec3(u[0] * HALF_HEIGHT, u[1] * HALF_HEIGHT, u[2] * HALF_HEIGHT)
        rh = world_ray_query(
            e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            pos[e] + hu, hu * (-2.0), 0,
        )
        if rh.hit != 0 and rh.obs_source == 0:
            has_road = 1
            rid = rh.rail_id
    if has_road == 0 or rid != 0:
        return
    rt = num[N_RAIL_RETURN_TIMER, e] - seconds
    num[N_RAIL_RETURN_TIMER, e] = rt
    if rt < 0.0:
        if mm == 4:
            flg[F_RAIL_RESET_REQ, e] = 1
        elif mm == 5:
            ok = associate_route_gpu(
                e, pos[e], num_sections, sec_length, frame_offsets,
                frame_pos, frame_fwd, frame_up, route_sec, route_local_d,
                route_comp_d, route_dist,
            )
            if ok == 0:
                flg[F_RAIL_RESET_REQ, e] = 1
        i32[I_MOTION_MODE, e] = 0


@wp.func
def commit_drift_gauge_inline(
    e: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
):
    pg = num[N_PENDING_GAUGE, e]
    charge = num[N_COMMITTED_GAUGE, e] + pg
    mx = tuning.drift_max_gauge
    num[N_COMMITTED_GAUGE, e] = charge if charge < mx else mx
    flg[F_DRIFT_GAUGE_WINDOW, e] = 0
    num[N_DRIFT_GAUGE_ELAPSED, e] = 0.0
    if tuning.team_booster != 0 and pg > 0.0:
        num[N_TEAM_GAUGE_CHARGE, e] = pg
    num[N_LAST_COMMITTED_PENDING, e] = pg
    num[N_PENDING_GAUGE, e] = 0.0


@wp.func
def apply_rail_dynamics_gpu(
    e: int,
    seconds: float,
    tuning: VehicleTuning,
    in_fwd: float,
    in_rev: float,
    in_steer: float,
    rail_min_vel: wp.array(dtype=float),
    rail_max_vel: wp.array(dtype=float),
    rail_accel: wp.array(dtype=float),
    rail_gravity: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    sub_force: wp.array(dtype=wp.vec3),
    sub_torque: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_point: wp.array(dtype=wp.vec3),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
):
    ok = produce_rail_frame_gpu(
        e, seconds, pos, up, staged_f, num, i32, flg,
        rail_point, rail_frame_0, rail_frame_1, rail_frame_2, rail_has_frame,
        route_sec, route_local_d, route_comp_d, route_dist,
        sec_length, sec_is_rail, frame_offsets, frame_pos, frame_fwd, frame_up,
        out_offsets, out_target,
    )
    if ok == 0:
        return
    rid = active_rail_id[e]
    if rid <= 0:
        rid = 1
    r_min = rail_min_vel[rid]
    r_max = rail_max_vel[rid]
    r_acc = rail_accel[rid]
    r_grv = rail_gravity[rid]

    rp = rail_point[e]
    u = up[e]
    rs0 = num[N_RAIL_SCALAR_0, e]
    tgt = wp.vec3(rp[0] + u[0] * rs0, rp[1] + u[1] * rs0, rp[2] + u[2] * rs0)
    disp = tgt - pos[e]
    lsq = k_dot(disp, disp)
    dist = wp.sqrt(lsq)
    direction = fwd[e]
    if lsq > 0.0:
        direction = wp.vec3(disp[0] / dist, disp[1] / dist, disp[2] / dist)
    spd = k_len(vel[e])
    bspd = r_min if spd < r_min else (r_max if spd > r_max else spd)
    vel[e] = wp.vec3(direction[0] * bspd, direction[1] * bspd, direction[2] * bspd)

    force = sub_force[e]
    torque = sub_torque[e]
    mm = i32[I_MOTION_MODE, e]
    if mm == 3 and flg[F_RACE_MOTION_LOCKED, e] == 0 and flg[F_PRESS_PROTECTED, e] == 0:
        if in_fwd > 0.0:
            ps = i32[I_PHYSICS_STATE, e]
            df = wp.vec3(direction[0] * in_fwd, direction[1] * in_fwd, direction[2] * in_fwd)
            df = wp.vec3(df[0] * r_acc, df[1] * r_acc, df[2] * r_acc)
            lfa = num[N_LIVE_FORWARD_ACCEL, e]
            df = wp.vec3(df[0] * lfa, df[1] * lfa, df[2] * lfa)
            if ps >= 1 and ps <= 11:
                slot = i32[I_ANIMATION_SLOT, e]
                trans = tuning.use_transform_booster != 0 and (slot == 2 or slot == 4 or slot == 5 or slot == 6)
                bf = tuning.trans_accel_factor if trans else tuning.boost_accel_factor
                df = wp.vec3(df[0] * bf, df[1] * bf, df[2] * bf)
            force = force + df
        elif in_rev != 0.0:
            brk = wp.vec3(direction[0] * r_acc, direction[1] * r_acc, direction[2] * r_acc)
            brk = wp.vec3(brk[0] * tuning.grip_brake, brk[1] * tuning.grip_brake, brk[2] * tuning.grip_brake)
            force = force - brk

    rs1 = num[N_RAIL_SCALAR_1, e]
    rs2 = num[N_RAIL_SCALAR_2, e]
    if (rs0 + rs1) < 0.0:
        num[N_RAIL_SCALAR_0, e] = 0.0
        num[N_RAIL_SCALAR_1, e] = 0.0
    elif rs2 < 0.0:
        pull = (rs0 * rs0) * (-9.999999747378752e-6)
        rs1 = rs1 + pull
        rs0 = rs0 + rs1
        num[N_RAIL_SCALAR_1, e] = rs1
        num[N_RAIL_SCALAR_0, e] = rs0
    else:
        num[N_RAIL_SCALAR_2, e] = rs2 - seconds

    max_steer_rad = (RELEASE_PI * tuning.max_steer_deg) / 180.0
    if mm == 2:
        if flg[F_DRIFT_GAUGE_WINDOW, e] == 0:
            flg[F_DRIFT_GAUGE_WINDOW, e] = 1
            num[N_DRIFT_GAUGE_ELAPSED, e] = 0.0
            num[N_PENDING_GAUGE, e] = 0.0
        torque = wp.vec3(torque[0], torque[1] + (in_steer * max_steer_rad) * 600.0, torque[2])
        ta = num[N_RAIL_ENTRY_TIMER_A, e] - seconds
        num[N_RAIL_ENTRY_TIMER_A, e] = ta
        lfs = num[N_LOCAL_FWD_SPEED, e]
        lrs = num[N_LOCAL_RIGHT_SPEED, e]
        if (lfs * 0.2) > wp.abs(lrs):
            tb = num[N_RAIL_ENTRY_TIMER_B, e] - seconds
            num[N_RAIL_ENTRY_TIMER_B, e] = tb
            if ta < 0.0 and tb < 0.0:
                i32[I_MOTION_MODE, e] = 3
                num[N_RAIL_ENTRY_MARKER, e] = 0.5
                commit_drift_gauge_inline(e, tuning, num, flg)
                if flg[F_RAIL_DRIFT_BOOST_PENDING, e] != 0:
                    flg[F_RAIL_DRIFT_BOOST_PENDING, e] = 0
                    if (
                        flg[F_DRIFT_TAIL_LATCH, e] != 0
                        and tuning.grip_race_mode == 0
                        and not (num[N_DRIFT_B50, e] > 0.0)
                        and not (num[N_DRIFT_B44, e] > 0.0)
                        and i32[I_PHYSICS_STATE, e] != 2
                        and lfs > 0.0
                        and flg[F_RACE_MOTION_LOCKED, e] == 0
                        and flg[F_PRESS_PROTECTED, e] == 0
                    ):
                        num[N_DRIFT_B50, e] = 0.5
                    flg[F_ACTIVE_DRIFT, e] = 0
                    flg[F_ONE_SUBSTEP_DRIFT, e] = 0
                    flg[F_TRIGGER_PHASE, e] = 0
                    flg[F_DELAYED_DRIFT_REQ, e] = 0
                    flg[F_DRIFT_TAIL_LATCH, e] = 0
        else:
            lus = num[N_LOCAL_UP_SPEED, e]
            av = ang[e]
            tx = torque[0] + lus * (-2.0 if lfs > 0.0 else 2.0) - av[0] * 20.0
            ty = torque[1] + lrs * 1.6 - av[1] * 20.0
            tz = torque[2] - av[2] * 20.0
            torque = wp.vec3(tx, ty, tz)
    elif mm == 3:
        av = ang[e]
        tx = torque[0] - av[0] * 30.0
        ty = torque[1] - av[1] * 30.0
        tz = (torque[2] - (in_steer * max_steer_rad) * 200.0) - av[2] * 30.0
        torque = wp.vec3(tx, ty, tz)
        rm = wp.mat33(
            rail_rel_0[e][0], rail_rel_0[e][1], rail_rel_0[e][2],
            rail_rel_1[e][0], rail_rel_1[e][1], rail_rel_1[e][2],
            rail_rel_2[e][0], rail_rel_2[e][1], rail_rel_2[e][2],
        )
        prop = wp.min(seconds * 3.0, 1.0)
        nm = relax_mat33_toward_identity(rm, prop)
        rail_rel_0[e] = wp.vec3(nm[0, 0], nm[0, 1], nm[0, 2])
        rail_rel_1[e] = wp.vec3(nm[1, 0], nm[1, 1], nm[1, 2])
        rail_rel_2[e] = wp.vec3(nm[2, 0], nm[2, 1], nm[2, 2])

    gv = gravity[e]
    gf = wp.vec3((gv[0] * tuning.mass) * r_grv, (gv[1] * tuning.mass) * r_grv, (gv[2] * tuning.mass) * r_grv)
    sub_force[e] = force + gf
    sub_torque[e] = torque


@wp.func
def integrate_rail_orientation_gpu(
    e: int,
    seconds: float,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    i32: wp.array2d(dtype=int),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
):
    p = pos[e]
    v = vel[e]
    pos[e] = wp.vec3(p[0] + v[0] * seconds, p[1] + v[1] * seconds, p[2] + v[2] * seconds)
    rf = wp.mat33(
        rail_frame_0[e][0], rail_frame_0[e][1], rail_frame_0[e][2],
        rail_frame_1[e][0], rail_frame_1[e][1], rail_frame_1[e][2],
        rail_frame_2[e][0], rail_frame_2[e][1], rail_frame_2[e][2],
    )
    av = ang_vel_route_basis(ang[e])
    if i32[I_MOTION_MODE, e] == 3:
        rr = wp.mat33(
            rail_rel_0[e][0], rail_rel_0[e][1], rail_rel_0[e][2],
            rail_rel_1[e][0], rail_rel_1[e][1], rail_rel_1[e][2],
            rail_rel_2[e][0], rail_rel_2[e][1], rail_rel_2[e][2],
        )
        nrr = integrate_orientation_f32(rr, av, seconds)
        rail_rel_0[e] = wp.vec3(nrr[0, 0], nrr[0, 1], nrr[0, 2])
        rail_rel_1[e] = wp.vec3(nrr[1, 0], nrr[1, 1], nrr[1, 2])
        rail_rel_2[e] = wp.vec3(nrr[2, 0], nrr[2, 1], nrr[2, 2])
        wb = mat33_mul_f32(rf, nrr)
        right[e] = basis_right(wb)
        fwd[e] = basis_forward(wb)
        up[e] = basis_up(wb)
    else:
        wb = integrate_orientation_f32(body_basis_matrix(right[e], fwd[e], up[e]), av, seconds)
        right[e] = basis_right(wb)
        fwd[e] = basis_forward(wb)
        up[e] = basis_up(wb)
        nrr = mat33_mul_f32(wp.transpose(rf), wb)
        rail_rel_0[e] = wp.vec3(nrr[0, 0], nrr[0, 1], nrr[0, 2])
        rail_rel_1[e] = wp.vec3(nrr[1, 0], nrr[1, 1], nrr[1, 2])
        rail_rel_2[e] = wp.vec3(nrr[2, 0], nrr[2, 1], nrr[2, 2])


# ---------------------------------------------------------------------------
# 6. Moving Obstacle Secondary OBB Collision Response
#    (mirrors track-collision.ts resolveVehicleObstacleCollisions)
# ---------------------------------------------------------------------------

@wp.func
def _visual_scale_mode_inline(vs: wp.vec3) -> int:
    if vs[1] == 0.20000000298023224:
        return 3
    if vs[0] == 0.20000000298023224:
        return 2
    if vs[2] == 0.20000000298023224:
        return 1
    return 0


@wp.func
def _apply_high_ang_inline(
    e: int,
    normal: wp.vec3,
    up: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
):
    u = up[e]
    axis = k_cross(normal, u)
    av = ang[e]
    ang[e] = wp.vec3(
        av[0] - k_dot(axis, right[e]) * 0.10000000149011612,
        av[1],
        av[2] - k_dot(axis, fwd[e]) * 0.10000000149011612,
    )


@wp.func
def _apply_wall_ang_inline(
    e: int,
    normal: wp.vec3,
    vel: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
):
    fc = k_dot(normal, fwd[e])
    rc = k_dot(normal, right[e])
    hi = wp.abs(k_dot(normal, vel[e]) * 0.5)
    isc = wp.min(30.0, wp.max(1.0, hi))  # CN client cap (0x3ee26f5)
    yaw = float(0.0)
    if wp.abs(fc * 0.800000011920929) <= wp.abs(rc):
        yaw = (fc * (1.0 if rc <= 0.0 else -1.0)) * isc
    else:
        yaw = (rc * (-1.0 if fc <= 0.0 else 1.0)) * isc
    av = ang[e]
    if (yaw * av[1]) <= 1.0:
        ang[e] = wp.vec3(av[0], av[1] + yaw, av[2])


@wp.func
def _preserve_drift_gauge_inline(
    e: int,
    charger_coll: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
):
    if tuning.drift_gauge_reset == 0:
        return
    pres = tuning.drift_preserve_pct
    if pres == 0.0:
        flg[F_DRIFT_TAIL_LATCH, e] = 0
        flg[F_DRIFT_GAUGE_WINDOW, e] = 0
        num[N_DRIFT_GAUGE_ELAPSED, e] = 0.0
    else:
        flg[F_TACH_PRESERVE_MARK, e] = 1 if num[N_PENDING_GAUGE, e] > 0.0 else 0
    fac = 100.0 if (charger_coll != 0 and tuning.charger_enabled != 0 and flg[F_CHARGER_ACTIVE, e] != 0) else pres
    num[N_PENDING_GAUGE, e] = num[N_PENDING_GAUGE, e] * fac


@wp.func
def resolve_obstacle_collisions_gpu(
    e: int,
    tuning: VehicleTuning,
    # Obstacle scene & snapshot
    has_obstacles: int,
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    anim_vel_factor: wp.array(dtype=float),
    anim_press_mode: wp.array(dtype=int),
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
    # Vehicle state
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    sub_high_hit: wp.array(dtype=int),
    obb_win_tris: wp.array2d(dtype=int),
) -> int:
    flg[F_GIANT_OBS_LOW_HIT, e] = 0
    if has_obstacles == 0 or flg[F_OBS_SUPPRESS_LATCH, e] != 0:
        return 0
    acnt = obs_active_count[e]
    if acnt <= 0:
        return 0

    # Secondary collision box (collision-events.ts makeSecondaryCollisionBox)
    h = tuning.raw_height
    u = up[e]
    r = right[e]
    f = fwd[e]
    center = pos[e] + wp.vec3(u[0] * h, u[1] * h, u[2] * h)
    hx = tuning.raw_half_width * tuning.scale_x
    hy = tuning.raw_half_length * tuning.scale_y
    hz = 0.699999988079071 * h
    half_ext = wp.vec3(hx, hy, hz)

    resp_hit = int(0)
    pos_dir = int(0)
    neg_dir = int(0)

    for slot in range(acnt):
        a = obs_active_anim[e, slot]
        vf = anim_vel_factor[a]
        pm = anim_press_mode[a]
        m0 = anim_mesh_start[a]
        mc = anim_mesh_count[a]
        for mi in range(mc):
            m = m0 + mi
            gnd = obs_mesh_node_idx[m]
            toff = obs_mesh_tri_off[m]
            tcnt = obs_mesh_tri_cnt[m]

            # Build node-local AABB by transforming all 8 OBB corners via inv_W
            use_bvh = int(1) if obs_snap_inv_mat[e, gnd, 15] > 0.5 else int(0)
            lmin = wp.vec3(1.0e30, 1.0e30, 1.0e30)
            lmax = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
            if use_bvh != 0:
                for corner in range(8):
                    sx = hx if (corner & 4) != 0 else -hx
                    sy = hy if (corner & 2) != 0 else -hy
                    sz = hz if (corner & 1) != 0 else -hz
                    # OBB axes in client coords: axis0=right, axis1=forward, axis2=up
                    # note collision-geometry.ts maps local y to -forward in physics coords ->
                    # exact symmetric +/- corners cover all 8 corners regardless of sign!
                    wc = center + r * sx + f * sy + u * sz
                    lc = obs_inv_transform_point(obs_snap_inv_mat, e, gnd, wc)
                    lmin = wp.vec3(wp.min(lmin[0], lc[0]), wp.min(lmin[1], lc[1]), wp.min(lmin[2], lc[2]))
                    lmax = wp.vec3(wp.max(lmax[0], lc[0]), wp.max(lmax[1], lc[1]), wp.max(lmax[2], lc[2]))
                lmin = lmin - wp.vec3(1.0e-3, 1.0e-3, 1.0e-3)
                lmax = lmax + wp.vec3(1.0e-3, 1.0e-3, 1.0e-3)

            # Process hitting local triangles in ascending source binding order (32-slot cursor window)
            cursor = int(-1)
            more = int(1)
            while more != 0:
                cnt = int(0)
                more = int(0)
                if use_bvh != 0:
                    q = wp.mesh_query_aabb(obs_mesh_ids[m], lmin, lmax)
                    lti = int(0)
                    while wp.mesh_query_aabb_next(q, lti):
                        if lti <= cursor:
                            continue
                        gt = toff + lti
                        wa = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        wb = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        wc = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        if triangle_intersects_obb(wa, wb, wc, center, r, f, u, half_ext) == 0:
                            continue
                        if cnt < 32:
                            k = cnt
                            while k > 0 and obb_win_tris[e, k - 1] > lti:
                                obb_win_tris[e, k] = obb_win_tris[e, k - 1]
                                k -= 1
                            obb_win_tris[e, k] = lti
                            cnt += 1
                        else:
                            more = 1
                            if lti < obb_win_tris[e, 31]:
                                k = int(31)
                                while k > 0 and obb_win_tris[e, k - 1] > lti:
                                    obb_win_tris[e, k] = obb_win_tris[e, k - 1]
                                    k -= 1
                                obb_win_tris[e, k] = lti
                else:
                    for lti in range(cursor + 1, tcnt):
                        gt = toff + lti
                        wa = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 0])
                        wb = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 1])
                        wc = obs_transform_point(obs_snap_mat, e, gnd, obs_local_verts[gt * 3 + 2])
                        if triangle_intersects_obb(wa, wb, wc, center, r, f, u, half_ext) == 0:
                            continue
                        if cnt < 32:
                            obb_win_tris[e, cnt] = lti
                            cnt += 1
                        else:
                            more = 1
                            break

                for idx in range(cnt):
                    lti = obb_win_tris[e, idx]
                    gt = toff + lti
                    nrm = obs_snap_norm[e, gt]
                    raw_mot = obs_snap_motion[e, gt]
                    mot = wp.vec3(raw_mot[0] * vf, raw_mot[1] * vf, raw_mot[2] * vf)
                    driven = (mot[0] * nrm[0] + mot[2] * nrm[2]) < -0.7
                    v = vel[e]
                    has_inc = int(0)
                    inc = wp.vec3(0.0, 0.0, 0.0)
                    lat = wp.vec3(0.0, 0.0, 0.0)
                    if driven:
                        if k_dot(nrm, v) < 0.0:
                            hv = wp.vec3(v[0] * 0.5, v[1] * 0.5, v[2] * 0.5)
                            inc = nrm * k_dot(nrm, hv)
                            lat = hv - inc
                            has_inc = 1
                    else:
                        rel_v = v - wp.vec3(mot[0] * 1.6180000305175781, mot[1] * 1.6180000305175781, mot[2] * 1.6180000305175781)
                        if k_dot(nrm, rel_v) < 0.0:
                            inc = nrm * k_dot(nrm, rel_v)
                            lat = v - inc
                            has_inc = 1

                    if has_inc != 0:
                        resp_hit = 1
                        if nrm[1] > FLOOR_NORMAL_Y:
                            reb = 0.699999988079071 * wp.abs(k_dot(nrm, fwd[e]))
                            vel[e] = lat - inc * reb
                            num[N_COLL_RESP_MAG_B6C, e] = k_len(inc)
                            _apply_high_ang_inline(e, nrm, up, right, fwd, ang)
                            sub_high_hit[e] = 1
                        else:
                            flg[F_GIANT_OBS_LOW_HIT, e] = 1
                            _preserve_drift_gauge_inline(e, 0, tuning, num, flg)
                            imp = k_len(inc)
                            if imp > 10.0:
                                flg[F_STRONG_LATERAL_COLL, e] = 1
                            flg[F_COLL_MOTION_HIT, e] = 1
                            num[N_COLL_MOTION_STRENGTH, e] = wp.max(num[N_COLL_MOTION_STRENGTH, e], imp)
                            num[N_COLL_AUDIO_STRENGTH, e] = wp.max(num[N_COLL_AUDIO_STRENGTH, e], imp)
                            sspd = k_len(lat)
                            lrec = wp.min(1.5 * imp, 0.6000000238418579 * sspd)
                            sdir = wp.vec3(0.0, 0.0, 0.0)
                            if sspd > 0.0:
                                sdir = wp.vec3(lat[0] / sspd, lat[1] / sspd, lat[2] / sspd)
                            recoil = inc * (-1.5) - sdir * lrec
                            vel[e] = wp.vec3(vel[e][0] + recoil[0], vel[e][1], vel[e][2] + recoil[2])
                            _apply_wall_ang_inline(e, nrm, vel, right, fwd, ang)
                        num[N_STEERING_ENVELOPE, e] = 0.0

                    if pm == 2:  # hard-stop
                        i32[I_PRESS_STATE, e] = 1
                        vis_scale_a[e] = wp.vec3(1.2000000476837158, 1.2000000476837158, 0.20000000298023224)
                        i32[I_OBS_SUPPRESS_MS, e] = 500
                        flg[F_PRESS_PROTECTED, e] = 1
                        vel[e] = wp.vec3(0.0, 0.0, 0.0)
                        ang[e] = wp.vec3(0.0, 0.0, 0.0)
                        num[N_COLL_RESP_MAG_B6C, e] = 0.0
                        flg[F_OBS_SUPPRESS_LATCH, e] = 1
                        continue
                    if pm == 1:  # directional
                        if (mot[2] > 0.0 and mot[0] == 0.0 and mot[1] == 0.0) or (mot[0] < 0.0 and mot[2] == 0.0 and mot[1] == 0.0):
                            pos_dir = 1
                        if (mot[2] < 0.0 and mot[0] == 0.0 and mot[1] == 0.0) or (mot[0] > 0.0 and mot[2] == 0.0 and mot[1] == 0.0):
                            neg_dir = 1
                        if mot[1] < -50.0 and mot[0] < 0.009999999776482582 and mot[2] == 0.0:
                            if _visual_scale_mode_inline(vis_scale_a[e]) == 0:
                                i32[I_PRESS_STATE, e] = 1
                                vis_scale_a[e] = wp.vec3(1.2000000476837158, 1.2000000476837158, 0.20000000298023224)
                                i32[I_OBS_SUPPRESS_MS, e] = 2000
                                flg[F_AUTO_RESET_REQ, e] = 1
                        elif (wp.abs(mot[0]) > 0.0 or wp.abs(mot[2]) > 0.0) and pos_dir != 0 and neg_dir != 0:
                            if _visual_scale_mode_inline(vis_scale_a[e]) == 0:
                                i32[I_PRESS_STATE, e] = 2
                                vis_scale_a[e] = wp.vec3(0.20000000298023224, 1.2000000476837158, 1.2000000476837158)
                                i32[I_OBS_SUPPRESS_MS, e] = 2000
                                flg[F_AUTO_RESET_REQ, e] = 1

                if more != 0 and cnt > 0:
                    cursor = obb_win_tris[e, cnt - 1]
                else:
                    more = 0

    return resp_hit


# ---------------------------------------------------------------------------
# 7. Obstacle Reset Template Preparation Kernel (runs once at init!)
# ---------------------------------------------------------------------------

@wp.kernel
def _prep_obs_template_kernel(
    mode: int,  # 0 = practice render(10016), 1 = official 30-tick countdown
    pre_start_ticks: int,
    tick_ms: int,
    start_at_ms: int,
    kart_pos: wp.vec3,
    num_anim: int,
    num_nodes: int,
    anim_node_offset: wp.array(dtype=int),
    anim_node_count: wp.array(dtype=int),
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    node_parent: wp.array(dtype=int),
    node_base_pos: wp.array(dtype=wp.vec3),
    node_base_scale: wp.array(dtype=wp.vec3),
    node_base_basis: wp.array2d(dtype=float),
    node_has_prs: wp.array(dtype=int),
    node_prs_phase: wp.array(dtype=wp.uint32),
    node_prs_freq: wp.array(dtype=float),
    node_prs_cycle: wp.array(dtype=int),
    prs_pos_desc: wp.array2d(dtype=int),
    prs_scl_desc: wp.array2d(dtype=int),
    prs_rot_kind: wp.array(dtype=int),
    prs_rot_range: wp.array2d(dtype=int),
    prs_rot_q_desc: wp.array2d(dtype=int),
    prs_rot_e_desc: wp.array2d(dtype=int),
    prs_vec3_times: wp.array(dtype=int),
    prs_vec3_vals: wp.array(dtype=wp.vec3),
    prs_quat_times: wp.array(dtype=int),
    prs_quat_vals: wp.array(dtype=wp.vec4),
    prs_sc_times: wp.array(dtype=int),
    prs_sc_vals: wp.array(dtype=float),
    prs_sc_in: wp.array(dtype=float),
    prs_sc_out: wp.array(dtype=float),
    # 1-env scratch buffers
    obs_node_mat: wp.array3d(dtype=float),
    obs_prs_anchor: wp.array2d(dtype=int),
    obs_prs_prev_cycle: wp.array2d(dtype=int),
    obs_prs_rev_half: wp.array2d(dtype=int),
    obs_anim_paired: wp.array2d(dtype=int),
    obs_anim_last_ms: wp.array2d(dtype=int),
    obs_anim_reg_center: wp.array2d(dtype=wp.vec3),
    obs_anim_radius: wp.array2d(dtype=float),
    obs_has_prev: wp.array2d(dtype=int),
    obs_cur_mat: wp.array3d(dtype=float),
    obs_prev_center: wp.array2d(dtype=wp.vec3),
    obs_cur_norm: wp.array2d(dtype=wp.vec3),
    obs_cur_motion: wp.array2d(dtype=wp.vec3),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
):
    if wp.tid() != 0 or num_anim <= 0:
        return
    e = int(0)
    # Zero PRS runtime & animator runtime
    for nd in range(num_nodes):
        obs_prs_anchor[e, nd] = 0
        obs_prs_prev_cycle[e, nd] = 0
        obs_prs_rev_half[e, nd] = 0
    for a in range(num_anim):
        obs_anim_paired[e, a] = 0
        obs_anim_last_ms[e, a] = 0
        obs_has_prev[e, a] = 0
    obs_active_count[e] = 0

    if mode == 0:
        # Practice start: obstacles.reset(10000 + tickMs) -> render(10016)
        render_obstacles_for_env(
            e, 10000 + tick_ms, num_nodes,
            node_parent, node_base_pos, node_base_scale, node_base_basis,
            node_has_prs, node_prs_phase, node_prs_freq, node_prs_cycle,
            prs_pos_desc, prs_scl_desc, prs_rot_kind, prs_rot_range, prs_rot_q_desc, prs_rot_e_desc,
            prs_vec3_times, prs_vec3_vals, prs_quat_times, prs_quat_vals,
            prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
            obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half, obs_node_mat,
        )
        return

    # Official start: obstacles.reset(startAt + tickMs - 448), then pre_start_ticks coordinator steps
    t_init = start_at_ms + tick_ms - 448
    render_obstacles_for_env(
        e, t_init, num_nodes,
        node_parent, node_base_pos, node_base_scale, node_base_basis,
        node_has_prs, node_prs_phase, node_prs_freq, node_prs_cycle,
        prs_pos_desc, prs_scl_desc, prs_rot_kind, prs_rot_range, prs_rot_q_desc, prs_rot_e_desc,
        prs_vec3_times, prs_vec3_vals, prs_quat_times, prs_quat_vals,
        prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
        obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half, obs_node_mat,
    )
    now = int(10000)
    for _ in range(pre_start_ticks):
        now = now + tick_ms
        step_obstacles_post_kart(
            e, now, kart_pos, num_anim,
            anim_node_offset, anim_node_count, anim_mesh_start, anim_mesh_count,
            obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_node_mat, obs_anim_paired, obs_anim_last_ms, obs_anim_reg_center, obs_anim_radius,
            obs_has_prev, obs_cur_mat, obs_prev_center, obs_cur_norm, obs_cur_motion,
            obs_active_count, obs_active_anim, obs_snap_mat, obs_snap_inv_mat,
            obs_snap_norm, obs_snap_motion,
        )
        render_obstacles_for_env(
            e, now, num_nodes,
            node_parent, node_base_pos, node_base_scale, node_base_basis,
            node_has_prs, node_prs_phase, node_prs_freq, node_prs_cycle,
            prs_pos_desc, prs_scl_desc, prs_rot_kind, prs_rot_range, prs_rot_q_desc, prs_rot_e_desc,
            prs_vec3_times, prs_vec3_vals, prs_quat_times, prs_quat_vals,
            prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
            obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half, obs_node_mat,
        )


def prepare_obstacle_templates(state: WarpSimState, tick_ms: int = 16) -> None:
    """Precompute official (post-30-tick countdown) and practice obstacle reset templates on GPU."""
    if state.obs_templates_ready or state.n_anim <= 0:
        state.obs_templates_ready = True
        return
    sc = state.scene
    dev = state.device
    n_anim = max(1, sc.num_animators)
    n_nodes = max(1, sc.num_obs_nodes)
    n_tris = max(1, state.n_obs_tris)

    def _run(mode: int):
        nm = wp.zeros((1, n_nodes, 16), dtype=wp.float32, device=dev)
        pa = wp.zeros((1, n_nodes), dtype=wp.int32, device=dev)
        pc = wp.zeros((1, n_nodes), dtype=wp.int32, device=dev)
        pr = wp.zeros((1, n_nodes), dtype=wp.int32, device=dev)
        ap = wp.zeros((1, n_anim), dtype=wp.int32, device=dev)
        al = wp.zeros((1, n_anim), dtype=wp.int32, device=dev)
        ac = wp.zeros((1, n_anim), dtype=wp.vec3, device=dev)
        ar = wp.zeros((1, n_anim), dtype=wp.float32, device=dev)
        hp = wp.zeros((1, n_anim), dtype=wp.int32, device=dev)
        cm = wp.zeros((1, n_nodes, 16), dtype=wp.float32, device=dev)
        pv = wp.zeros((1, n_tris), dtype=wp.vec3, device=dev)
        cn = wp.zeros((1, n_tris), dtype=wp.vec3, device=dev)
        cmo = wp.zeros((1, n_tris), dtype=wp.vec3, device=dev)
        act_c = wp.zeros(1, dtype=wp.int32, device=dev)
        act_a = wp.zeros((1, 8), dtype=wp.int32, device=dev)
        sm = wp.zeros((1, n_nodes, 16), dtype=wp.float32, device=dev)
        si = wp.zeros((1, n_nodes, 16), dtype=wp.float32, device=dev)
        sn = wp.zeros((1, n_tris), dtype=wp.vec3, device=dev)
        smo = wp.zeros((1, n_tris), dtype=wp.vec3, device=dev)

        wp.launch(
            _prep_obs_template_kernel,
            dim=1,
            inputs=[
                mode, state.off_pre_start_ticks, tick_ms, state.off_start_at_ms, state.off_pos,
                sc.num_animators, sc.num_obs_nodes,
                sc.anim_node_offset, sc.anim_node_count, sc.anim_mesh_start, sc.anim_mesh_count,
                sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx, sc.obs_local_verts,
                sc.node_parent, sc.node_base_pos, sc.node_base_scale, sc.node_base_basis,
                sc.node_has_prs, sc.node_prs_phase, sc.node_prs_freq, sc.node_prs_cycle,
                sc.prs_pos_desc, sc.prs_scl_desc, sc.prs_rot_kind, sc.prs_rot_range,
                sc.prs_rot_q_desc, sc.prs_rot_e_desc,
                sc.prs_vec3_times, sc.prs_vec3_vals, sc.prs_quat_times, sc.prs_quat_vals,
                sc.prs_sc_times, sc.prs_sc_vals, sc.prs_sc_in, sc.prs_sc_out,
                nm, pa, pc, pr, ap, al, ac, ar, hp, cm, pv, cn, cmo, act_c, act_a, sm, si, sn, smo,
            ],
            device=dev,
        )
        return nm, pa, pc, pr, ap, al, ac, ar, hp, cm, pv, cn, cmo, act_c, act_a, sm, si, sn, smo

    # Practice template (mode 0)
    nm, pa, pc, pr, *_ = _run(0)
    wp.copy(state.tpl_pra_obs_node_mat, nm[0])
    wp.copy(state.tpl_pra_obs_prs_anchor, pa[0])
    wp.copy(state.tpl_pra_obs_prs_prev_cycle, pc[0])
    wp.copy(state.tpl_pra_obs_prs_rev_half, pr[0])

    # Official template (mode 1)
    nm, pa, pc, pr, ap, al, ac, ar, hp, cm, pv, cn, cmo, act_c, act_a, sm, si, sn, smo = _run(1)
    wp.copy(state.tpl_off_obs_node_mat, nm[0])
    wp.copy(state.tpl_off_obs_prs_anchor, pa[0])
    wp.copy(state.tpl_off_obs_prs_prev_cycle, pc[0])
    wp.copy(state.tpl_off_obs_prs_rev_half, pr[0])
    wp.copy(state.tpl_off_obs_paired, ap[0])
    wp.copy(state.tpl_off_obs_last_ms, al[0])
    wp.copy(state.tpl_off_obs_reg_center, ac[0])
    wp.copy(state.tpl_off_obs_radius, ar[0])
    wp.copy(state.tpl_off_obs_has_prev, hp[0])
    wp.copy(state.tpl_off_obs_cur_mat, cm[0])
    wp.copy(state.tpl_off_obs_prev_center, pv[0])
    wp.copy(state.tpl_off_obs_cur_norm, cn[0])
    wp.copy(state.tpl_off_obs_cur_motion, cmo[0])
    wp.copy(state.tpl_off_obs_active_cnt, act_c)
    wp.copy(state.tpl_off_obs_active_anim, act_a[0])
    wp.copy(state.tpl_off_obs_snap_mat, sm[0])
    wp.copy(state.tpl_off_obs_snap_inv, si[0])
    wp.copy(state.tpl_off_obs_snap_norm, sn[0])
    wp.copy(state.tpl_off_obs_snap_motion, smo[0])
    state.obs_templates_ready = True


# ---------------------------------------------------------------------------
# 8. Optional Feature Kernels (launched ONLY on maps that use special road /
#    Full-3D rails / moving obstacles, keeping core road kernels lean & fast)
# ---------------------------------------------------------------------------

_WIDTH_INSET = wp.constant(0.800000011920929)
_STD_GRAVITY = wp.constant(-58.80000305175781)
_ROAD_GRAVITY = wp.constant(-9.800000190734863)


@wp.func
def _norm_ones_or(v: wp.vec3) -> wp.vec3:
    ln = k_len(v)
    if ln > 0.0:
        return wp.vec3(v[0] / ln, v[1] / ln, v[2] / ln)
    return wp.vec3(1.0, 1.0, 1.0)


@wp.func
def _scan_special_strip(
    e: int,
    target_code: int,
    ray_length: float,
    tuning: VehicleTuning,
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
    has_obstacles: int,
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
    pos: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_cmd_kind: wp.array(dtype=int),
    wheel_cmd_params: wp.array2d(dtype=float),
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
) -> int:
    r = right[e]
    f = fwd[e]
    u = up[e]
    p = pos[e]
    hu = wp.vec3(u[0] * HALF_HEIGHT, u[1] * HALF_HEIGHT, u[2] * HALF_HEIGHT)
    foff = wp.vec3(
        (f[0] * tuning.raw_half_length) * _WIDTH_INSET,
        (f[1] * tuning.raw_half_length) * _WIDTH_INSET,
        (f[2] * tuning.raw_half_length) * _WIDTH_INSET,
    )
    ihit = world_ray_query(
        e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
        tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
        cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
        has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
        obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
        obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
        (p + foff) + hu, hu * (-2.0), 1,
    )
    if ihit.hit != 0:
        wheel_surf_code[e] = ihit.surf_code
        wheel_road_factor[e] = ihit.road_factor
        wheel_cmd_kind[e] = ihit.cmd_kind
        wheel_cmd_params[e, 0] = ihit.cmd_p0
        wheel_cmd_params[e, 1] = ihit.cmd_p1
        wheel_cmd_params[e, 2] = ihit.cmd_p2
        wheel_cmd_params[e, 3] = ihit.cmd_p3
    if wheel_surf_code[e] != target_code:
        if target_code == SURF_MR:
            flg[F_MR_CONTACT, e] = 0
        else:
            flg[F_HW_CONTACT, e] = 0
        gravity[e] = wp.vec3(0.0, _STD_GRAVITY, 0.0)
        return 0

    flg[F_CONTACT_WORKING, e] = 1
    if target_code == SURF_MR:
        flg[F_MR_CONTACT, e] = 1
    else:
        flg[F_HW_CONTACT, e] = 1
    sn = wp.vec3(0.0, 0.0, 0.0)
    kmh = num[N_CACHED_DISPLAY_KMH, e]
    scnt = 25 if kmh <= 50.0 else (18 if kmh <= 100.0 else (14 if kmh <= 180.0 else 10))
    hw = wp.vec3(
        (r[0] * tuning.raw_half_width) * _WIDTH_INSET,
        (r[1] * tuning.raw_half_width) * _WIDTH_INSET,
        (r[2] * tuning.raw_half_width) * _WIDTH_INSET,
    )
    ctr = p + hu
    sray = wp.vec3(hu[0] * ray_length, hu[1] * ray_length, hu[2] * ray_length)
    inc = 2.0 / float(scnt - 1)
    hits = int(0)
    for si in range(scnt):
        along = inc * float(si)
        fw = (along * (-1.0)) + 1.0
        sw = (along - 1.0) if (si % 2 == 0) else fw
        sh = world_ray_query(
            e, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            (ctr + foff * fw) + hw * sw, sray, 1,
        )
        if sh.hit != 0:
            sn = sn + sh.normal
            hits += 1
    if hits != 0:
        fh = float(hits)
        sn = wp.vec3(sn[0] / fh, sn[1] / fh, sn[2] / fh)
        special_n[e] = sn
        up[e] = sn
        nf = k_cross(r, sn)
        fwd[e] = nf
        if target_code == SURF_HW:
            right[e] = _norm_ones_or(k_cross(sn, nf))
        gravity[e] = wp.vec3((sn[0] * _ROAD_GRAVITY) * 6.0, (sn[1] * _ROAD_GRAVITY) * 6.0, (sn[2] * _ROAD_GRAVITY) * 6.0)
    else:
        special_n[e] = sn
    return 1


@wp.kernel
def s1_special_road_kernel(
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
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_cmd_kind: wp.array(dtype=int),
    wheel_cmd_params: wp.array2d(dtype=float),
    num: wp.array2d(dtype=float),
    flg: wp.array2d(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    mr = _scan_special_strip(
        e, SURF_MR, -2.0, tuning, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
        tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
        cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
        has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
        obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
        obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
        pos, right, fwd, up, gravity, special_n,
        wheel_surf_code, wheel_road_factor, wheel_cmd_kind, wheel_cmd_params, num, flg,
    )
    if mr == 0:
        _scan_special_strip(
            e, SURF_HW, -10.0, tuning, strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            pos, right, fwd, up, gravity, special_n,
            wheel_surf_code, wheel_road_factor, wheel_cmd_kind, wheel_cmd_params, num, flg,
        )


@wp.kernel
def s1_rail_dynamics_kernel(
    seconds: float,
    tuning: VehicleTuning,
    rail_min_vel: wp.array(dtype=float),
    rail_max_vel: wp.array(dtype=float),
    rail_accel: wp.array(dtype=float),
    rail_gravity: wp.array(dtype=float),
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    sub_full3d: wp.array(dtype=int),
    snap_forward: wp.array(dtype=float),
    snap_reverse: wp.array(dtype=float),
    snap_steer: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    sub_force: wp.array(dtype=wp.vec3),
    sub_torque: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_point: wp.array(dtype=wp.vec3),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    if sub_full3d[e] == 0:
        return
    apply_rail_dynamics_gpu(
        e, seconds, tuning, snap_forward[e], snap_reverse[e], snap_steer[e],
        rail_min_vel, rail_max_vel, rail_accel, rail_gravity,
        pos, vel, ang, fwd, up, gravity, staged_f, sub_force, sub_torque,
        num, i32, flg, rail_point, rail_frame_0, rail_frame_1, rail_frame_2,
        rail_rel_0, rail_rel_1, rail_rel_2, rail_has_frame, active_rail_id,
        route_sec, route_local_d, route_comp_d, route_dist,
        sec_length, sec_is_rail, frame_offsets, frame_pos, frame_fwd, frame_up,
        out_offsets, out_target,
    )


@wp.kernel
def s3_rail_transitions_kernel(
    seconds: float,
    high_hit_only: int,
    tuning: VehicleTuning,
    rail_capture_dist: float,
    num_sections: int,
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
    has_obstacles: int,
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
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    sub_full3d: wp.array(dtype=int),
    sub_high_hit: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_rail_id: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    rail_point: wp.array(dtype=wp.vec3),
    rail_frame_0: wp.array(dtype=wp.vec3),
    rail_frame_1: wp.array(dtype=wp.vec3),
    rail_frame_2: wp.array(dtype=wp.vec3),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    if sub_full3d[e] != 0:
        return
    mm = i32[I_MOTION_MODE, e]
    if high_hit_only != 0:
        if sub_high_hit[e] != 0 and mm == 1:
            capture_rail_gpu(
                e, 0.0, tuning, rail_capture_dist,
                strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
                tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
                cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
                has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
                obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
                obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
                pos, up, staged_f, wheel_grounded, wheel_rail_id, num, i32, flg,
                rail_point, rail_frame_0, rail_frame_1, rail_frame_2, rail_has_frame, active_rail_id,
                route_sec, route_local_d, route_comp_d, route_dist,
                sec_length, sec_is_rail, frame_offsets, frame_pos, frame_fwd, frame_up,
                out_offsets, out_target,
            )
        return
    if mm == 1:
        capture_rail_gpu(
            e, seconds, tuning, rail_capture_dist,
            strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            pos, up, staged_f, wheel_grounded, wheel_rail_id, num, i32, flg,
            rail_point, rail_frame_0, rail_frame_1, rail_frame_2, rail_has_frame, active_rail_id,
            route_sec, route_local_d, route_comp_d, route_dist,
            sec_length, sec_is_rail, frame_offsets, frame_pos, frame_fwd, frame_up,
            out_offsets, out_target,
        )
    elif mm == 4 or mm == 5 or mm == 6:
        return_to_road_gpu(
            e, seconds, num_sections,
            strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, tri_aux, tri_surface_code, tri_road_factor,
            tri_rail_id, tri_road_cmd_kind, tri_road_cmd_params,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris, cell_min_y, cell_max_y,
            has_obstacles, obs_active_count, obs_active_anim, anim_mesh_start, anim_mesh_count,
            obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
            pos, up, wheel_grounded, wheel_obs_hit, wheel_rail_id, num, i32, flg,
            route_sec, route_local_d, route_comp_d, route_dist,
            sec_length, frame_offsets, frame_pos, frame_fwd, frame_up,
        )


@wp.kernel
def s3_obstacle_obb_kernel(
    seconds: float,
    tuning: VehicleTuning,
    has_obstacles: int,
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    anim_vel_factor: wp.array(dtype=float),
    anim_press_mode: wp.array(dtype=int),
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
    sub_low_hit: wp.array(dtype=int),
    sub_high_hit: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    obb_win_tris: wp.array2d(dtype=int),
):
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE or flg[F_FULL_PHYSICS_BYPASS, e] != 0:
        return
    if sub_full3d[e] != 0:
        return
    obs_hit = resolve_obstacle_collisions_gpu(
        e, tuning, has_obstacles, obs_active_count, obs_active_anim,
        anim_vel_factor, anim_press_mode, anim_mesh_start, anim_mesh_count,
        obs_mesh_ids, obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx,
        obs_local_verts, obs_snap_mat, obs_snap_inv_mat, obs_snap_norm, obs_snap_motion,
        pos, vel, ang, right, fwd, up, vis_scale_a, num, i32, flg, sub_high_hit, obb_win_tris,
    )
    sub_low_hit[e] = obs_hit
    if obs_hit == 0:
        num[N_AUTO_RESET_OBS_TIME, e] = 0.0
    else:
        ot = num[N_AUTO_RESET_OBS_TIME, e] + seconds
        if ot > 0.4000000059604645:
            flg[F_AUTO_RESET_REQ, e] = 1
        num[N_AUTO_RESET_OBS_TIME, e] = ot


def launch_special_road(state: WarpSimState, stream=None) -> None:
    sc = state.scene
    has_obs = 1 if state.n_anim > 0 else 0
    wp.launch(
        s1_special_road_kernel,
        dim=state.B,
        block_dim=64,
        inputs=[
            state.tuning, has_obs, sc.physics_ray_mode,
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
            state.pos, state.right, state.fwd, state.up, state.gravity, state.special_n,
            state.wheel_surf_code, state.wheel_road_factor, state.wheel_cmd_kind, state.wheel_cmd_params,
            state.num, state.flg,
        ],
        device=state.device,
        stream=stream,
    )


def launch_rail_dynamics(state: WarpSimState, seconds: float, stream=None) -> None:
    rt = state.route
    wp.launch(
        s1_rail_dynamics_kernel,
        dim=state.B,
        block_dim=128,
        inputs=[
            seconds, state.tuning,
            rt.rail_min_vel, rt.rail_max_vel, rt.rail_accel, rt.rail_gravity,
            rt.sec_length, rt.sec_is_rail, rt.frame_offsets, rt.frame_pos, rt.frame_fwd, rt.frame_up,
            rt.out_offsets, rt.out_target,
            state.active_in_decision, state.done_code, state.sub_full3d,
            state.snap_forward, state.snap_reverse, state.snap_steer,
            state.pos, state.vel, state.ang, state.fwd, state.up, state.gravity, state.staged_f,
            state.sub_force, state.sub_torque, state.num, state.i32, state.flg,
            state.rail_point, state.rail_frame_0, state.rail_frame_1, state.rail_frame_2,
            state.rail_rel_0, state.rail_rel_1, state.rail_rel_2,
            state.rail_has_frame, state.active_rail_id,
            state.route_sec, state.route_local_d, state.route_comp_d, state.route_dist,
        ],
        device=state.device,
        stream=stream,
    )


def launch_rail_transitions(state: WarpSimState, seconds: float, high_hit_only: int = 0, stream=None) -> None:
    sc = state.scene
    rt = state.route
    has_obs = 1 if state.n_anim > 0 else 0
    wp.launch(
        s3_rail_transitions_kernel,
        dim=state.B,
        block_dim=64,
        inputs=[
            seconds, high_hit_only, state.tuning, rt.rail_capture_dist, rt.num_sections, sc.physics_ray_mode,
            sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
            sc.wp_verts, sc.tri_normals, sc.tri_aux, sc.tri_surface_code, sc.tri_road_factor,
            sc.tri_rail_id, sc.tri_road_cmd_kind, sc.tri_road_cmd_params,
            sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
            sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
            has_obs, state.obs_active_count, state.obs_active_anim, sc.anim_mesh_start, sc.anim_mesh_count,
            sc.obs_mesh_ids, sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx,
            sc.obs_local_verts, state.obs_snap_mat, state.obs_snap_inv_mat,
            state.obs_snap_norm, state.obs_snap_motion,
            rt.sec_length, rt.sec_is_rail, rt.frame_offsets, rt.frame_pos, rt.frame_fwd, rt.frame_up,
            rt.out_offsets, rt.out_target,
            state.active_in_decision, state.done_code, state.sub_full3d, state.sub_high_hit,
            state.pos, state.up, state.staged_f,
            state.wheel_grounded, state.wheel_obs_hit, state.wheel_rail_id,
            state.num, state.i32, state.flg,
            state.rail_point, state.rail_frame_0, state.rail_frame_1, state.rail_frame_2,
            state.rail_has_frame, state.active_rail_id,
            state.route_sec, state.route_local_d, state.route_comp_d, state.route_dist,
        ],
        device=state.device,
        stream=stream,
    )


def launch_obstacle_obb(state: WarpSimState, seconds: float, stream=None) -> None:
    sc = state.scene
    wp.launch(
        s3_obstacle_obb_kernel,
        dim=state.B,
        block_dim=64,
        inputs=[
            seconds, state.tuning, 1,
            state.obs_active_count, state.obs_active_anim,
            sc.anim_vel_factor, sc.anim_press_mode, sc.anim_mesh_start, sc.anim_mesh_count,
            sc.obs_mesh_ids, sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx,
            sc.obs_local_verts, state.obs_snap_mat, state.obs_snap_inv_mat,
            state.obs_snap_norm, state.obs_snap_motion,
            state.active_in_decision, state.done_code, state.sub_full3d,
            state.sub_low_hit, state.sub_high_hit,
            state.pos, state.vel, state.ang, state.right, state.fwd, state.up, state.vis_scale_a,
            state.num, state.i32, state.flg, state.obb_win_tris,
        ],
        device=state.device,
        stream=stream,
    )
