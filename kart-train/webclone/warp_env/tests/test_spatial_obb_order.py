"""Spatial query, ordered OBB SAT ([1, 0] + >32 overflow), and RayGrid lidar tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import warp as wp

WEBCLONE = Path(__file__).resolve().parents[2]
if str(WEBCLONE) not in sys.path:
    sys.path.insert(0, str(WEBCLONE))

from warp_env.asset_cache import load_or_export_assets
from warp_env.lidar import WarpRayGridLidar
from warp_env.spatial import (
    OBB_WINDOW,
    WarpScene,
    collect_ordered_obb_window,
    query_static_ray,
    query_static_ray_strict,
    ray_tri_fraction_f32,
)


@wp.kernel
def _ray_boundary_cases(
    vertices: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    offsets: wp.array(dtype=int),
    faces: wp.array(dtype=int),
    heights: wp.array(dtype=float),
    result: wp.array(dtype=float),
):
    a = wp.vec3(0.0, 0.0, 0.0)
    b = wp.vec3(1.0, 0.0, 0.0)
    c = wp.vec3(0.0, 0.0, 1.0)
    down = wp.vec3(0.0, -1.0, 0.0)
    result[0] = ray_tri_fraction_f32(a, b, c, wp.vec3(0.75, 0.5, 0.25), down)
    result[1] = ray_tri_fraction_f32(a, b, c, wp.vec3(0.750005, 0.5, 0.25), down)
    result[2] = ray_tri_fraction_f32(a, b, c, wp.vec3(-0.000005, 0.5, 0.25), down)
    result[3] = ray_tri_fraction_f32(a, b, c, wp.vec3(0.25, 0.5, -0.000005), down)
    hit = query_static_ray_strict(
        vertices, normals, 0, 0, 2, 1, offsets, faces, heights, heights,
        wp.vec3(3.5, 0.5, 0.0), wp.vec3(1.0, -1.0, 0.0), 0,
    )
    result[4] = hit[0]
    result[5] = hit[1]


@wp.kernel
def _test_obb_multipass_kernel(
    mesh_all_id: wp.uint64,
    tri_verts: wp.array(dtype=wp.vec3),
    tri_obb_ignored: wp.array(dtype=wp.uint8),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    center: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    axis2: wp.vec3,
    half_ext: wp.vec3,
    win_tris: wp.array2d(dtype=int),
    win_keys: wp.array2d(dtype=wp.uint64),
    overflow_counter: wp.array(dtype=int),
    all_out_tris: wp.array(dtype=int),
    all_out_count: wp.array(dtype=int),
):
    e = wp.tid()
    cursor = wp.uint64(0)
    has_cursor = int(0)
    total = int(0)
    for _pass in range(8):
        res = collect_ordered_obb_window(
            mesh_all_id, tri_verts, tri_obb_ignored,
            cell_x0, cell_y0, cell_w, cell_h, cell_offsets, cell_tris,
            center, axis0, axis1, axis2, half_ext,
            cursor, has_cursor, e, win_tris, win_keys, overflow_counter,
        )
        cnt = res[0]
        more = res[1]
        for j in range(cnt):
            all_out_tris[total] = win_tris[e, j]
            total += 1
        if more == 0 or cnt == 0:
            break
        cursor = win_keys[e, cnt - 1]
        has_cursor = 1
    all_out_count[0] = total


def _make_synthetic_wall_tris(xs: list[float], z: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create vertical wall triangles at given x positions spanning y in [0, 2], z in [z-0.5, z+0.5]."""
    verts = []
    norms = []
    for x in xs:
        verts.append([[x, 0.0, z - 0.5], [x, 2.0, z - 0.5], [x, 0.0, z + 0.5]])
        norms.append([1.0, 0.0, 0.0])
    v = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    idx = np.arange(v.shape[0], dtype=np.int32)
    n = np.asarray(norms, dtype=np.float32)
    return v, idx, n


class TestSpatialObbOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        wp.init()

    def test_ray_edge_and_duplicate_cell_visits(self) -> None:
        # Two coplanar triangles in the first cell. Triangle 0 appears again
        # in the next cell. Node visits 0, 1 once each and keeps 1 on the tie.
        dev = "cuda:0"
        tri = [[3, 0, -1], [5, 0, -1], [4, 0, 1]]
        out = wp.zeros(6, dtype=float, device=dev)
        wp.launch(_ray_boundary_cases, dim=1, device=dev, inputs=[
            wp.array(tri * 2, dtype=wp.vec3, device=dev),
            wp.array([[0, 1, 0]] * 2, dtype=wp.vec3, device=dev),
            wp.array([0, 2, 3], dtype=int, device=dev),
            wp.array([0, 1, 0], dtype=int, device=dev),
            wp.zeros(2, dtype=float, device=dev), out,
        ])
        hits = out.numpy()
        self.assertEqual(hits[0], 0.5)
        self.assertTrue(np.all(hits[1:4] > 1.0))
        np.testing.assert_array_equal(hits[4:], [0.5, 1.0])

    def test_two_wall_cell_order_1_0(self) -> None:
        """Astra's minimal repro: tri 0 at x=4.2 (col 1), tri 1 at x=3.8 (col 0).
        Box spanning x=4 MUST return [1, 0], NOT [0, 1]!"""
        v, idx, n = _make_synthetic_wall_tris([4.2, 3.8], z=0.0)
        # Cell grid: x0=0, y0=0, w=2, h=1 -> cell(0,0) holds [1], cell(1,0) holds [0]
        wp_v = wp.array(v, dtype=wp.vec3, device="cuda:0")
        wp_i = wp.array(idx, dtype=wp.int32, device="cuda:0")
        mesh = wp.Mesh(points=wp_v, indices=wp_i)
        ignored = wp.zeros(2, dtype=wp.uint8, device="cuda:0")
        cell_offsets = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device="cuda:0")
        cell_tris = wp.array(np.array([1, 0], dtype=np.int32), dtype=wp.int32, device="cuda:0")

        win_tris = wp.zeros((1, OBB_WINDOW), dtype=wp.int32, device="cuda:0")
        win_keys = wp.zeros((1, OBB_WINDOW), dtype=wp.uint64, device="cuda:0")
        overflow = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        out_tris = wp.zeros(64, dtype=wp.int32, device="cuda:0")
        out_cnt = wp.zeros(1, dtype=wp.int32, device="cuda:0")

        wp.launch(
            _test_obb_multipass_kernel,
            dim=1,
            inputs=[
                mesh.id, wp_v, ignored,
                0, 0, 2, 1, cell_offsets, cell_tris,
                wp.vec3(4.0, 1.0, 0.0),
                wp.vec3(1.0, 0.0, 0.0),
                wp.vec3(0.0, 0.0, 1.0),
                wp.vec3(0.0, 1.0, 0.0),
                wp.vec3(0.5, 0.5, 0.5),
                win_tris, win_keys, overflow, out_tris, out_cnt,
            ],
        )
        wp.synchronize()
        cnt = int(out_cnt.numpy()[0])
        hits = out_tris.numpy()[:cnt].tolist()
        self.assertEqual(hits, [1, 0], f"Expected [1, 0] cell visit order, got {hits}")
        self.assertEqual(int(overflow.numpy()[0]), 0)

    def test_obb_overflow_multipass_45_interleaved_hits(self) -> None:
        """45 hitting triangles across 2 cells with interleaved triangle indices (> 32 OBB_WINDOW).
        Must return ALL 45 hits in exact global (row, col, slot) order with zero loss."""
        # Even tri indices placed in col 1 (x=4.1..4.4), odd tri indices placed in col 0 (x=3.6..3.9)
        N = 45
        xs = [4.1 + 0.01 * (i // 2) if i % 2 == 0 else 3.6 + 0.01 * (i // 2) for i in range(N)]
        v, idx, _ = _make_synthetic_wall_tris(xs, z=0.0)
        col0_tris = [i for i in range(N) if i % 2 == 1]  # 22 tris in cell (0,0)
        col1_tris = [i for i in range(N) if i % 2 == 0]  # 23 tris in cell (1,0)
        # Reverse slot order inside col0 so triangle IDs are totally scrambled vs visit order!
        col0_tris.reverse()
        expected = col0_tris + col1_tris

        wp_v = wp.array(v, dtype=wp.vec3, device="cuda:0")
        wp_i = wp.array(idx, dtype=wp.int32, device="cuda:0")
        mesh = wp.Mesh(points=wp_v, indices=wp_i)
        ignored = wp.zeros(N, dtype=wp.uint8, device="cuda:0")
        cell_offsets = wp.array(np.array([0, len(col0_tris), N], dtype=np.int32), dtype=wp.int32, device="cuda:0")
        cell_tris = wp.array(np.array(expected, dtype=np.int32), dtype=wp.int32, device="cuda:0")

        win_tris = wp.zeros((1, OBB_WINDOW), dtype=wp.int32, device="cuda:0")
        win_keys = wp.zeros((1, OBB_WINDOW), dtype=wp.uint64, device="cuda:0")
        overflow = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        out_tris = wp.zeros(64, dtype=wp.int32, device="cuda:0")
        out_cnt = wp.zeros(1, dtype=wp.int32, device="cuda:0")

        wp.launch(
            _test_obb_multipass_kernel,
            dim=1,
            inputs=[
                mesh.id, wp_v, ignored,
                0, 0, 2, 1, cell_offsets, cell_tris,
                wp.vec3(4.0, 1.0, 0.0),
                wp.vec3(1.0, 0.0, 0.0),
                wp.vec3(0.0, 0.0, 1.0),
                wp.vec3(0.0, 1.0, 0.0),
                wp.vec3(0.6, 0.6, 0.6),
                win_tris, win_keys, overflow, out_tris, out_cnt,
            ],
        )
        wp.synchronize()
        cnt = int(out_cnt.numpy()[0])
        hits = out_tris.numpy()[:cnt].tolist()
        self.assertEqual(cnt, N)
        self.assertEqual(hits, expected)
        self.assertGreater(int(overflow.numpy()[0]), 0)

    def test_raygrid_lidar_fast_vs_strict_on_village_r01(self) -> None:
        """Compare GPU fast LBVH RayGrid vs GPU strict CSR RayGrid across all 61 start poses of village_R01."""
        assets = load_or_export_assets("village_R01", kart_item_id=0)
        starts_pos = assets.arrays["starts_pos"]
        starts_fwd = assets.arrays["starts_fwd"]
        B = starts_pos.shape[0]
        # Compute right = (fwd.z, 0, -fwd.x) normalized
        starts_right = np.stack([starts_fwd[:, 2], np.zeros(B, np.float32), -starts_fwd[:, 0]], axis=1)

        out = {}
        for mode in ("strict", "fast"):
            scene = WarpScene(assets, device="cuda:0", parity_mode=mode)
            lidar = WarpRayGridLidar(scene)
            pos_wp = wp.array(starts_pos, dtype=wp.vec3, device="cuda:0")
            fwd_wp = wp.array(starts_fwd, dtype=wp.vec3, device="cuda:0")
            right_wp = wp.array(starts_right, dtype=wp.vec3, device="cuda:0")
            below_wp = wp.zeros(B, dtype=wp.float32, device="cuda:0")
            gy_wp = wp.zeros(B, dtype=wp.float32, device="cuda:0")
            mask_wp = wp.ones(B, dtype=wp.int32, device="cuda:0")
            obs_t = torch.zeros((B, 82), device="cuda:0", dtype=torch.float32)
            obs_wp = wp.from_torch(obs_t, requires_grad=False)

            lidar.launch_ground_probe(B, pos_wp, below_wp, gy_wp, mask_wp, 0)
            lidar.launch_lidar(B, pos_wp, fwd_wp, right_wp, gy_wp, obs_wp, mask_wp, 0)
            wp.synchronize()
            out[mode] = (below_wp.numpy().copy(), obs_t[:, 58:80].cpu().numpy().copy())

        below_diff = float(np.max(np.abs(out["strict"][0] - out["fast"][0])))
        lidar_diff = float(np.max(np.abs(out["strict"][1] - out["fast"][1])))
        self.assertLess(below_diff, 1e-4, f"Ground probe strict vs fast max diff={below_diff}")
        self.assertLess(lidar_diff, 5e-3, f"RayGrid strict vs fast max diff={lidar_diff}")


if __name__ == "__main__":
    unittest.main()
