"""GPU-parallel (B, 11) observation boundary lidar (RayGrid) in NVIDIA Warp.

Replicates ``webclone/bench/kartrl.ts:observe()`` lines 591-658 and
``webclone/bench/ray-grid.ts``:
  - Queries ONLY the static track surface (never moving obstacles!)
  - Ground probe: (p.x, p.y + 1, p.z) downward 30 m against floor mesh
  - 11 angular rays at [-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90] deg
  - 15 non-uniform steps [2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 8, 8, 8]
  - Sloped wall check when floor continues; horizontal wall check + 3-step
    cliff binary search when floor ends.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .spatial import (
    PHYSICS_OPTIONS, WarpScene, query_static_ray, query_static_ray_fast, query_static_ray_strict,
)

wp.set_module_options(PHYSICS_OPTIONS)

RAY_DEG = (-90.0, -60.0, -40.0, -25.0, -12.0, 0.0, 12.0, 25.0, 40.0, 60.0, 90.0)
RAY_COS_NP = np.array([math.cos(d * math.pi / 180.0) for d in RAY_DEG], dtype=np.float64)
RAY_SIN_NP = np.array([math.sin(d * math.pi / 180.0) for d in RAY_DEG], dtype=np.float64)
RAY_RANGE_NP = np.array([30.0 if abs(d) >= 60.0 else 80.0 for d in RAY_DEG], dtype=np.float32)
RAY_STEPS_NP = np.array([2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 8.0, 8.0, 8.0, 8.0, 8.0], dtype=np.float32)

FALL_PROBE_M = wp.constant(30.0)
N_RAYS = wp.constant(11)
N_RAY_STEPS = wp.constant(15)


@wp.kernel
def ground_probe_kernel(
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
    pos: wp.array(dtype=wp.vec3),
    mask: wp.array(dtype=int),
    use_mask: int,
    out_below_frac: wp.array(dtype=float),
    out_ground_y: wp.array(dtype=float),
):
    e = wp.tid()
    if use_mask != 0 and mask[e] == 0:
        return
    p = pos[e]
    res = query_static_ray(
        strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        wp.vec3(p[0], p[1] + 1.0, p[2]),
        wp.vec3(0.0, -FALL_PROBE_M, 0.0),
        0,
    )
    below = res[0]
    if strict_mode == 0 and not (below <= 1.0):
        res = query_static_ray_strict(
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            wp.vec3(p[0], p[1] + 1.0, p[2]),
            wp.vec3(0.0, -FALL_PROBE_M, 0.0),
            0,
        )
        below = res[0]
    out_below_frac[e] = below
    if below <= 1.0:
        out_ground_y[e] = p[1] + 1.0 - FALL_PROBE_M * below
    else:
        out_ground_y[e] = p[1]


@wp.func
def _floor_sample(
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
    x: wp.float64,
    y: float,
    z: wp.float64,
) -> float:
    # RayGrid rounds the offset *from a triangle vertex*, not the absolute
    # sample position. Rounding world coordinates early creates phantom
    # cliffs when an almost parallel ray follows a shared road edge.
    down = wp.vec3(0.0, -7.0, 0.0)
    if strict_mode == 0:
        hit = query_static_ray_fast(
            mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            wp.vec3(float(x), y, float(z)), down, 0,
        )
        if hit[0] <= 1.0:
            return hit[0]
    return query_static_ray_strict(
        tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
        cell_offsets, cell_tris, cell_min_y, cell_max_y,
        wp.vec3d(x, wp.float64(y), z), down, 0,
    )[0]


@wp.kernel
def ray_grid_lidar_kernel(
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
    pos: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    ground_y: wp.array(dtype=float),
    ray_cos: wp.array(dtype=wp.float64),
    ray_sin: wp.array(dtype=wp.float64),
    ray_range_arr: wp.array(dtype=float),
    ray_steps: wp.array(dtype=float),
    mask: wp.array(dtype=int),
    use_mask: int,
    obs_out: wp.array2d(dtype=float),
):
    e, k = wp.tid()
    if use_mask != 0 and mask[e] == 0:
        return
    p = pos[e]
    fv = wp.vec3d(fwd[e])
    rv = wp.vec3d(right[e])

    fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
    if fh == wp.float64(0.0):
        fh = wp.float64(1.0)
    fx = fv[0] / fh
    fz = fv[2] / fh

    rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
    if rh == wp.float64(0.0):
        rh = wp.float64(1.0)
    rx = rv[0] / rh
    rz = rv[2] / rh

    c = ray_cos[k]
    s = ray_sin[k]
    dx = fx * c + rx * s
    dz = fz * c + rz * s
    max_range = ray_range_arr[k]

    x = wp.float64(p[0])
    z = wp.float64(p[2])
    y = ground_y[e]
    dist = float(0.0)
    hit = max_range
    drop = float(0.0)

    for si in range(N_RAY_STEPS):
        if dist >= max_range:
            break
        step = ray_steps[si]
        nx = x + dx * wp.float64(step)
        nz = z + dz * wp.float64(step)
        f = _floor_sample(
            strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y, nx, y + 3.0, nz,
        )
        if not (f <= 1.0):
            # Road ended within this step: test horizontal wall first, else 3-step cliff bisection
            w_res = query_static_ray_strict(
                tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
                cell_offsets, cell_tris, cell_min_y, cell_max_y,
                wp.vec3d(x, wp.float64(y + 0.6), z), wp.vec3(float(nx - x), 0.0, float(nz - z)), 1,
            )
            w = w_res[0]
            if w <= 1.0:
                hit = dist + step * w
                break
            lo = float(0.0)
            hi = float(1.0)
            for _ in range(3):
                mid = (lo + hi) * 0.5
                offset = wp.float64(step * mid)
                pf = _floor_sample(
                    strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                    tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
                    cell_offsets, cell_tris, cell_min_y, cell_max_y, x + dx * offset, y + 3.0, z + dz * offset,
                )
                if pf <= 1.0:
                    lo = mid
                else:
                    hi = mid
            hit = dist + step * lo
            drop = 1.0
            break

        ny = y + 3.0 - 7.0 * f
        w_res = query_static_ray_strict(
            tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
            cell_offsets, cell_tris, cell_min_y, cell_max_y,
            wp.vec3d(x, wp.float64(y + 0.6), z), wp.vec3(float(nx - x), ny - y, float(nz - z)), 1,
        )
        w = w_res[0]
        if w <= 1.0:
            hit = dist + step * w
            break
        x = nx
        z = nz
        y = ny
        dist = dist + step

    obs_out[e, 58 + k] = wp.min(hit, max_range) / 80.0
    obs_out[e, 69 + k] = drop


class WarpRayGridLidar:
    """Persistent GPU-side (B, 11) RayGrid lidar launcher."""

    def __init__(self, scene: WarpScene):
        self.scene = scene
        dev = scene.device
        self.ray_cos = wp.array(RAY_COS_NP, dtype=wp.float64, device=dev)
        self.ray_sin = wp.array(RAY_SIN_NP, dtype=wp.float64, device=dev)
        self.ray_range = wp.array(RAY_RANGE_NP, dtype=wp.float32, device=dev)
        self.ray_steps = wp.array(RAY_STEPS_NP, dtype=wp.float32, device=dev)

    def launch_ground_probe(
        self,
        num_envs: int,
        pos: wp.array,
        out_below: wp.array,
        out_ground_y: wp.array,
        mask: wp.array,
        use_mask: int = 0,
        stream=None,
    ) -> None:
        sc = self.scene
        wp.launch(
            ground_probe_kernel,
            dim=num_envs,
            inputs=[
                sc.strict_mode, sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor,
                sc.wp_floor_to_orig, sc.wp_verts, sc.tri_normals,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                pos, mask, use_mask, out_below, out_ground_y,
            ],
            stream=stream,
        )

    def launch_lidar(
        self,
        num_envs: int,
        pos: wp.array,
        fwd: wp.array,
        right: wp.array,
        ground_y: wp.array,
        obs_out: wp.array,
        mask: wp.array,
        use_mask: int = 0,
        stream=None,
    ) -> None:
        sc = self.scene
        wp.launch(
            ray_grid_lidar_kernel,
            dim=(num_envs, 11),
            inputs=[
                sc.strict_mode, sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor,
                sc.wp_floor_to_orig, sc.wp_verts, sc.tri_normals,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                pos, fwd, right, ground_y,
                self.ray_cos, self.ray_sin, self.ray_range, self.ray_steps,
                mask, use_mask, obs_out,
            ],
            stream=stream,
        )
