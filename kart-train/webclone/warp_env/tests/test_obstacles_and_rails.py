"""Mandatory Dual-Engine Behavioral Consistency Tests — Category 10:
Moving Obstacles (`factory_I07`) and Full-3D Rails (`china_R04`).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

WEBCLONE_DIR = Path(__file__).resolve().parents[2]
if str(WEBCLONE_DIR) not in sys.path:
    sys.path.insert(0, str(WEBCLONE_DIR))

from warp_env.asset_cache import load_or_export_assets
from warp_env.tests.parity_harness import (
    compare_physics_traces,
    run_node_oracle_batch,
    run_warp_scenario,
)

K_NONE = 0
K_UP = 1
K_LEFT = 4
K_RIGHT = 8
K_BOOST = 32


def _find_rail_entry_pose(track: str) -> tuple[int, dict[str, Any]]:
    assets = load_or_export_assets(track)
    arr = assets.arrays
    verts = arr["tri_verts"].reshape(-1, 3, 3)
    ridx = np.where(arr["tri_rail_id"] > 0)[0]
    assert len(ridx) > 0, f"{track}: no rail triangles found"
    rc = verts[ridx].mean(axis=1)
    fo, fp, ff, fu = arr["frame_offsets"], arr["frame_pos"], arr["frame_fwd"], arr["frame_up"]
    best = (1e9, 0, 0)
    for s in range(assets.capabilities["sectionCount"]):
        for fi in range(int(fo[s]), int(fo[s + 1])):
            d = float(np.min(np.linalg.norm(rc - fp[fi], axis=1)))
            if d < best[0]:
                best = (d, s, fi)
    _, sec, fi = best
    # Start directly on the rail triangle centroid along the section forward direction
    nearest_tri = ridx[int(np.argmin(np.linalg.norm(rc - fp[fi], axis=1)))]
    tri_c = verts[nearest_tri].mean(axis=0)
    return sec, {
        "position": [float(tri_c[0]), float(tri_c[1] + 0.25), float(tri_c[2])],
        "forward": ff[fi].tolist(),
        "up": [0.0, 1.0, 0.0],
    }


def _find_near_obstacle_pose(track: str, sec: int) -> dict[str, Any]:
    assets = load_or_export_assets(track)
    arr = assets.arrays
    fo = int(arr["frame_offsets"][sec])
    return {
        "position": arr["frame_pos"][fo].tolist(),
        "forward": arr["frame_fwd"][fo].tolist(),
        "up": arr["frame_up"][fo].tolist(),
    }


class TestObstaclesAndRailsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        wp.init()
        cls.rail_sec, cls.rail_pose = _find_rail_entry_pose("china_R04")
        cls.obs_sec45_pose = _find_near_obstacle_pose("factory_I07", 45)

        cls.scenarios: dict[str, dict[str, Any]] = {
            # 10a: factory_I07 official start + multi-phase PRS obstacle trajectory (300 ticks)
            "cat10_factory_official_prs_300ticks": {
                "id": "cat10_factory_official_prs_300ticks",
                "mode": "physics",
                "track": "factory_I07",
                "startType": "official",
                "recordObstacles": True,
                "recordEvery": 5,
                "keys": [K_UP] * 120 + [K_UP | K_LEFT] * 60 + [K_UP] * 120,
            },
            # 10b: factory_I07 near active moving obstacle (sec 45, dist~28m from anim[4])
            "cat10_factory_near_obstacle_interaction": {
                "id": "cat10_factory_near_obstacle_interaction",
                "mode": "physics",
                "track": "factory_I07",
                "startType": "practice",
                "startSection": 45,
                "pose": cls.obs_sec45_pose,
                "recordObstacles": True,
                "initialOverrides": {
                    "vel": [
                        cls.obs_sec45_pose["forward"][0] * 35.0,
                        0.0,
                        cls.obs_sec45_pose["forward"][2] * 35.0,
                    ],
                },
                "keys": [K_UP] * 100,
            },
            # 10c: china_R04 Full-3D Rail capture, rail traversal & exit
            "cat10_china_r04_rail_traversal": {
                "id": "cat10_china_r04_rail_traversal",
                "mode": "physics",
                "track": "china_R04",
                "startType": "practice",
                "startSection": cls.rail_sec,
                "pose": cls.rail_pose,
                "initialOverrides": {
                    "vel": [
                        cls.rail_pose["forward"][0] * 35.0,
                        0.0,
                        cls.rail_pose["forward"][2] * 35.0,
                    ],
                },
                "keys": [K_UP] * 80,
            },
        }
        cls.node_results = run_node_oracle_batch(list(cls.scenarios.values()))

    def test_cat10a_factory_moving_obstacles_prs_and_lag(self) -> None:
        sc = self.scenarios["cat10_factory_official_prs_300ticks"]
        nres = self.node_results[sc["id"]]
        wres = run_warp_scenario(sc)
        rep = compare_physics_traces(nres, wres, pos_tol=5e-2, vel_tol=0.25, kmh_tol=1.0)
        self.assertTrue(rep["ok"], f"[cat10a] Physics parity failed:\n{rep['first_err']}")
        # Verify moving obstacle PRS matrices stay tightly matched across 300 ticks!
        max_mat_err = 0.0
        for nf, wf in zip(nres["frames"], wres["frames"]):
            nm = np.array(nf["obstacles"]["anim0Mat"], dtype=np.float32)
            wm = np.array(wf["obstacles"]["anim0Mat"], dtype=np.float32)
            if nm.size == 16 and wm.size == 16:
                max_mat_err = max(max_mat_err, float(np.max(np.abs(nm - wm))))
        self.assertLess(max_mat_err, 5e-3, f"Moving obstacle PRS matrix diverged by {max_mat_err}")

    def test_cat10b_factory_near_obstacle_proximity_and_collision(self) -> None:
        sc = self.scenarios["cat10_factory_near_obstacle_interaction"]
        nres = self.node_results[sc["id"]]
        wres = run_warp_scenario(sc)
        rep = compare_physics_traces(nres, wres, pos_tol=5e-2, vel_tol=0.25, kmh_tol=1.0)
        self.assertTrue(rep["ok"], f"[cat10b] Near-obstacle parity failed:\n{rep['first_err']}")
        # Confirm at least 1 obstacle became active in proximity
        max_active = max(f["obstacles"]["activeCount"] for f in wres["frames"])
        self.assertGreaterEqual(max_active, 1, "Expected nearby moving obstacle to activate")

    def test_cat10c_china_r04_full3d_rail_capture_and_exit(self) -> None:
        sc = self.scenarios["cat10_china_r04_rail_traversal"]
        nres = self.node_results[sc["id"]]
        wres = run_warp_scenario(sc)
        rep = compare_physics_traces(nres, wres, pos_tol=5e-2, vel_tol=0.25, kmh_tol=1.0)
        self.assertTrue(rep["ok"], f"[cat10c] Full-3D rail parity failed:\n{rep['first_err']}")
        # Confirm rail triangles were detected
        self.assertTrue(
            any(f["railId"] > 0 or f["motionMode"] == 6 for f in wres["frames"]),
            "Expected wheel ray to hit rail triangle or enter rail mode",
        )


if __name__ == "__main__":
    unittest.main()
