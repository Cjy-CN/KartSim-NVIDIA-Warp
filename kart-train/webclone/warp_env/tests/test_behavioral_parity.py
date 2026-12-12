"""Mandatory Dual-Engine Behavioral Consistency Tests (Categories 1–9 & 11).

Compares GPU NVIDIA Warp physics & RL wrapper step-by-step against the
authoritative Node.js TypeScript engine (`bench/behavioral-oracle.mjs`) across
driving maneuvers, vehicles, builds, collisions, special surfaces, and RL
reward/observation/termination contracts.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

WEBCLONE_DIR = Path(__file__).resolve().parents[2]
if str(WEBCLONE_DIR) not in sys.path:
    sys.path.insert(0, str(WEBCLONE_DIR))

from warp_env.asset_cache import ensure_track_file, load_or_export_assets
from warp_env.tests.parity_harness import (
    compare_physics_traces,
    compare_rl_traces,
    run_node_oracle_batch,
    run_warp_scenario,
)

# 7-bit key mask constants matching kernels_input_frame.py / behavioral-oracle.ts
K_NONE = 0
K_UP = 1
K_DOWN = 2
K_LEFT = 4
K_RIGHT = 8
K_DRIFT = 16
K_BOOST = 32
K_EXCEED = 64


def _sec_pose(track: str, sec: int, frame_idx: int = 0) -> dict[str, Any]:
    assets = load_or_export_assets(track)
    arr = assets.arrays
    fo = int(arr["frame_offsets"][sec])
    f_end = int(arr["frame_offsets"][sec + 1])
    fi = min(fo + frame_idx, f_end - 1)
    return {
        "position": arr["frame_pos"][fi].tolist(),
        "forward": arr["frame_fwd"][fi].tolist(),
        "up": arr["frame_up"][fi].tolist(),
    }


def _find_surface_pose(track: str, *, surf_code: int | None = None, rf_not_one: bool = False) -> tuple[int, dict[str, Any]]:
    assets = load_or_export_assets(track)
    arr = assets.arrays
    verts = arr["tri_verts"].reshape(-1, 3, 3)
    if surf_code is not None:
        idx = np.where(arr["tri_surface_code"] == surf_code)[0]
    elif rf_not_one:
        idx = np.where(np.abs(arr["tri_road_factor"] - 1.0) > 1e-3)[0]
    else:
        raise ValueError("Specify surf_code or rf_not_one")
    assert len(idx) > 0, f"{track}: no matching surface triangles"
    centroids = verts[idx].mean(axis=1)
    fo, fp, ff, fu = arr["frame_offsets"], arr["frame_pos"], arr["frame_fwd"], arr["frame_up"]
    best = (1e9, 0, 0)
    for s in range(assets.capabilities["sectionCount"]):
        for fi in range(int(fo[s]), int(fo[s + 1])):
            d = float(np.min(np.linalg.norm(centroids - fp[fi], axis=1)))
            if d < best[0]:
                best = (d, s, fi)
    _, sec, fi = best
    # Place directly above the nearest matching triangle centroid (projected at floor height)
    # so all 4 wheels land on the special surface immediately while keeping valid section orientation.
    nearest_tri = idx[int(np.argmin(np.linalg.norm(centroids - fp[fi], axis=1)))]
    tri_c = verts[nearest_tri].mean(axis=0)
    pos = [float(tri_c[0]), float(tri_c[1] + 0.5), float(tri_c[2])]
    return sec, {"position": pos, "forward": ff[fi].tolist(), "up": [0.0, 1.0, 0.0]}


class TestBehavioralParity(unittest.TestCase):
    """Exhaustive 10-category suite (Cat 1–9 & Cat 11; Cat 10 in test_obstacles_and_rails.py)."""

    @classmethod
    def setUpClass(cls) -> None:
        wp.init()

        # Locate real special-terrain poses
        cls.slip_sec, cls.slip_pose = _find_surface_pose("wkc_R02", surf_code=4)
        cls.df_sec, cls.df_pose = _find_surface_pose("wkc_R02", rf_not_one=True)
        cls.bcharge_sec, cls.bcharge_pose = _find_surface_pose("beach_R01", surf_code=5)

        # Build a temporary synthetic KSV reference JSON for village_R01 (Category 11 KSV rewards)
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="kart-parity-ksv-")
        cls.ksv_ref_path = str(Path(cls._tmpdir.name) / "village_R01_ref.json")
        v_assets = load_or_export_assets("village_R01")
        v_fp = v_assets.arrays["frame_pos"]
        line_pts = []
        cum = 0.0
        prev = v_fp[0]
        for i in range(0, min(80, len(v_fp))):
            p = v_fp[i]
            cum += float(np.linalg.norm(p - prev))
            prev = p
            line_pts.append([round(cum, 3), round(float(p[0]), 3), round(float(p[2]), 3)])
        samples = [[i * 500, round(i * 15.0, 3)] for i in range(40)]
        Path(cls.ksv_ref_path).write_text(json.dumps({
            "format": "kart-ksv-reference-v1",
            "track": "village_R01",
            "timeMs": 20000,
            "finishProgress": 585.0,
            "finishSpeed": 30.0,
            "samples": samples,
            "line": line_pts,
        }), encoding="utf-8")

        # Locate village_R01 last section for finish-line & finishDriftGuard test
        v_last = int(v_assets.meta["routeMeta"]["lastSection"])
        cls.v_last_sec = v_last
        cls.v_last_pose = _sec_pose("village_R01", v_last, 0)
        # Locate mine_R01 shortcut section 25
        cls.mine_sc_sec = 25
        cls.mine_sc_pose = _sec_pose("mine_R01", 25, 0)
        # Locate wkc_R02 section 64 (steep banked/DF) & village_R01 section 2 (wide straight/curve)
        cls.v_sec2_pose = _sec_pose("village_R01", 2, 0)

        # Construct the full deterministic scenario batch and run Node oracle ONCE (fast!)
        cls.scenarios: dict[str, dict[str, Any]] = {}
        cls._build_scenarios()
        cls.node_results = run_node_oracle_batch(list(cls.scenarios.values()))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    @classmethod
    def _add(cls, sc: dict[str, Any]) -> None:
        cls.scenarios[sc["id"]] = sc

    @classmethod
    def _build_scenarios(cls) -> None:
        # ---- Category 1: Countdown settle & 100ms startRaceBooster vs late throttle ----
        cls._add({
            "id": "cat1_start_boost_hit",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "keys": [K_UP] * 70,  # frame 1 is 16ms <= 100ms -> triggers physicsState=1 (900ms)
        })
        cls._add({
            "id": "cat1_start_boost_late",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "keys": [K_NONE] * 8 + [K_UP] * 40,  # 8*16 = 128ms > 100ms -> no start boost!
        })
        cls._add({
            "id": "cat1_start_boost_keys_tick6_keep",
            "mode": "physics",
            "track": "village_R01",
            "dualBoost": "keys",
            "startType": "official",
            "keys": [K_UP] * 6 + [K_NONE],  # AI ranking stamps tick 6 at 96ms <= 100ms -> keeps physicsState=1
        })
        cls._add({
            "id": "cat1_start_boost_auto_tick6_cancel",
            "mode": "physics",
            "track": "village_R01",
            "dualBoost": "auto",
            "startType": "official",
            "keys": [K_UP] * 6 + [K_NONE],  # Page/training stamps tick 6 at 112ms > 100ms -> cancels physicsState=0
        })

        # ---- Category 2: Longitudinal dynamics, real CSV kart (1636), kartBuild & speed tier ----
        cls._add({
            "id": "cat2_practice_accel_coast_brake_rev",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "keys": [K_UP] * 55 + [K_NONE] * 25 + [K_DOWN] * 120,
        })
        cls._add({
            "id": "cat2_kart1636_build_speedtier",
            "mode": "physics",
            "track": "village_R01",
            "kartItemId": 1636,
            "kartBuild": "e30h30w30b30c132393",
            "speedVersion": "国服",
            "speedGrade": 7,
            "startType": "official",
            "keys": [K_UP] * 60 + [K_NONE] * 15 + [K_DOWN] * 30,
        })

        # ---- Category 3: Grip steering, left+right chord cancel, rapid alternation ----
        cls._add({
            "id": "cat3_steer_left_right_chord",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "keys": (
                [K_UP] * 20
                + [K_UP | K_LEFT] * 18
                + [K_UP | K_LEFT | K_RIGHT] * 15  # chord cancel
                + [K_UP | K_RIGHT] * 18
                + ([K_UP | K_LEFT] * 4 + [K_UP | K_RIGHT] * 4) * 3  # envelope oscillation
            ),
        })

        # ---- Category 4: Full drift lifecycle, counter-steer, nitro minting & mini-boost ----
        cls._add({
            "id": "cat4_drift_mint_miniboost",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "initialOverrides": {"committedGauge": 3800.0},  # near full (3860) so 1 drift fills & mints 1st nitro
            "keys": (
                [K_NONE] * 8  # skip startRaceBooster so post-drift mini-boost (physicsState=2) is visible
                + [K_UP] * 45
                + [K_UP | K_RIGHT | K_DRIFT] * 32
                + [K_UP | K_LEFT] * 18  # counter-steer / cut drift -> stops drift & mints nitro
                + [K_NONE] * 2
                + [K_UP] * 28  # tap UP within 500ms -> startDriftInstantBoost (physicsState=2)
            ),
        })
        cls._add({
            "id": "cat4_team_booster_mint",
            "mode": "physics",
            "track": "village_R01",
            "booster": True,  # team booster mode (team_queue)
            "startType": "official",
            "initialOverrides": {"committedGauge": 3500.0},
            "keys": [K_UP] * 30 + [K_UP | K_RIGHT | K_DRIFT] * 22 + [K_UP | K_LEFT] * 20 + [K_UP] * 20,
        })

        # ---- Category 5: Normal booster, Dual booster (auto & keys), KartAnimation timing ----
        cls._add({
            "id": "cat5_dual_booster_auto",
            "mode": "physics",
            "track": "village_R01",
            "kartItemId": 1636,
            "dualBoost": "auto",
            "startType": "official",
            "initialOverrides": {"speedSlots": [6, 6]},
            # Delay UP >100ms so startRaceBooster does not block normal booster; accelerate then fire booster!
            "keys": [K_NONE] * 8 + [K_UP] * 40 + [K_UP | K_BOOST] * 2 + [K_UP] * 160,
        })
        cls._add({
            "id": "cat5_dual_booster_keys_manual",
            "mode": "physics",
            "track": "village_R01",
            "kartItemId": 1636,
            "dualBoost": "keys",
            "startType": "official",
            "initialOverrides": {"speedSlots": [6, 6]},
            # Fire normal booster then tap boost again while dual booster is armed!
            "keys": [K_NONE] * 8 + [K_UP] * 40 + [K_UP | K_BOOST] * 2 + [K_UP] * 45 + [K_UP | K_BOOST] * 2 + [K_UP] * 100,
        })

        # ---- Category 6: Instant acceleration (exceed), ExceedRewardTracker & Charger ----
        cls._add({
            "id": "cat6_exceed_physics",
            "mode": "physics",
            "track": "village_R01",
            "kartItemId": 1587,  # xun kart with exceed=3
            "startType": "official",
            "initialOverrides": {"instantGauge": 1000.0},
            "keys": [K_UP] * 20 + [K_UP | K_EXCEED] * 3 + [K_UP] * 60,
        })
        cls._add({
            "id": "cat6_charger_expiry",
            "mode": "physics",
            "track": "village_R01",
            "kartItemId": 1636,
            "startType": "official",
            "initialOverrides": {
                "speedSlots": [6, -1],
                "chargerEnabled": True,
                "chargerActive": True,
                "chargerExpiryMs": 10880,
                "chargerDurationScale": 1.25,
            },
            "keys": [K_UP] * 10 + [K_UP | K_BOOST] * 2 + [K_UP] * 50,
        })

        # ---- Category 7: 3D Wall collision spectrum (scrape, >200km/h head-on, <36km/h escape) ----
        # Drive hard right into village_R01 right wall from official start (glancing & hard hit)
        cls._add({
            "id": "cat7_wall_highspeed_rebound",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            "initialOverrides": {"speedSlots": [6, 6]},
            "keys": [K_UP | K_BOOST] * 2 + [K_UP] * 30 + [K_UP | K_RIGHT] * 35 + [K_UP] * 25,
        })
        cls._add({
            "id": "cat7_wall_lowspeed_escape",
            "mode": "physics",
            "track": "village_R01",
            "startType": "official",
            # Slowly steer into wall at low speed (<36 km/h) then steer away
            "keys": [K_NONE] * 9 + [K_UP | K_RIGHT] * 55 + [K_UP | K_LEFT] * 30,
        })

        # ---- Category 8: Airborne drop, airborne drift cancel, partial wheel contact & landing ----
        cls._add({
            "id": "cat8_airborne_drift_cancel_and_land",
            "mode": "physics",
            "track": "village_R01",
            "startType": "practice",
            "startSection": 2,
            "pose": cls.v_sec2_pose,
            "initialOverrides": {
                "posOffset": [0.0, 2.8, 0.0],  # 2.8m airborne drop!
                "vel": [
                    cls.v_sec2_pose["forward"][0] * 35.0,
                    2.0,
                    cls.v_sec2_pose["forward"][2] * 35.0,
                ],
                "ang": [0.1, 0.6, 0.15],
            },
            # Attempt drift mid-air (must cancel/suppress while airborne) then land
            "keys": [K_UP | K_RIGHT | K_DRIFT] * 25 + [K_UP] * 35,
        })

        # ---- Category 9: Special terrain (slip, DF, bcharge) & basis alignment ----
        cls._add({
            "id": "cat9_slip_surface_wkc",
            "mode": "physics",
            "track": "wkc_R02",
            "startType": "practice",
            "startSection": cls.slip_sec,
            "pose": cls.slip_pose,
            "initialOverrides": {
                "vel": [cls.slip_pose["forward"][0] * 25.0, 0.0, cls.slip_pose["forward"][2] * 25.0],
            },
            "keys": [K_UP] * 20 + [K_UP | K_LEFT] * 25 + [K_UP | K_RIGHT] * 20,
        })
        cls._add({
            "id": "cat9_df_gravity_wkc",
            "mode": "physics",
            "track": "wkc_R02",
            "startType": "practice",
            "startSection": cls.df_sec,
            "pose": cls.df_pose,
            "initialOverrides": {
                "vel": [cls.df_pose["forward"][0] * 20.0, 0.0, cls.df_pose["forward"][2] * 20.0],
            },
            "keys": [K_UP] * 45,
        })
        cls._add({
            "id": "cat9_bcharge_beach",
            "mode": "physics",
            "track": "beach_R01",
            "startType": "practice",
            "startSection": cls.bcharge_sec,
            "pose": cls.bcharge_pose,
            "initialOverrides": {
                "vel": [cls.bcharge_pose["forward"][0] * 18.0, 0.0, cls.bcharge_pose["forward"][2] * 18.0],
            },
            "keys": [K_UP] * 40,
        })

        # ---- Category 11: RL contract (82-dim obs, rewards, outcomes, rescues, finishGuard, KSV, exceedReward) ----
        # 11a: Normal driving + wall penalty + gauge/miniBoost/KSV rewards + 82-dim obs parity
        cls._add({
            "id": "cat11_rl_obs_rewards_ksv",
            "mode": "rl",
            "track": "village_R01",
            "startType": "official",
            "rlOptions": {
                "repeat": 2,
                "maxSteps": 400,
                "officialProb": 1.0,
                "wallPenalty": 0.4,
                "wallSpeedPenalty": 0.05,
                "gaugeReward": 2.0,
                "miniBoostReward": 1.5,
                "ksvReference": cls.ksv_ref_path,
                "ksvTimeReward": 0.5,
                "ksvRouteReward": 0.5,
            },
            "actions": [[0, 1, 0, 0, 0]] * 25 + [[2, 1, 1, 0, 0]] * 12 + [[1, 1, 0, 0, 0]] * 12 + [[0, 1, 0, 0, 0]] * 20,
        })
        # 11b: Low-speed ExceedRewardTracker in RL mode
        cls._add({
            "id": "cat11_rl_exceed_reward",
            "mode": "rl",
            "track": "village_R01",
            "kartItemId": 1587,
            "startType": "official",
            "initialOverrides": {"instantGauge": 1000.0},
            "rlOptions": {
                "repeat": 2,
                "maxSteps": 200,
                "lowSpeedExceedReward": 0.2,
            },
            "actions": [[0, 1, 0, 0, 0]] * 5 + [[0, 1, 0, 0, 1]] * 2 + [[0, 1, 0, 0, 0]] * 35,
        })
        # 11c: Truncation (done == 2, outcome == 5) & auto-reset (practice start uses maxSteps=20)
        cls._add({
            "id": "cat11_rl_truncation_autoreset",
            "mode": "rl",
            "track": "village_R01",
            "startType": "practice",
            "startSection": 2,
            "pose": cls.v_sec2_pose,
            "rlOptions": {"repeat": 2, "maxSteps": 20, "officialProb": 0.0},
            "actions": [[0, 1, 0, 0, 0]] * 24,
        })
        # 11d: y < -5 rescue (-5m penalty) & off-track fell outcome
        cls._add({
            "id": "cat11_rl_low_y_rescue",
            "mode": "rl",
            "track": "village_R01",
            "startType": "practice",
            "startSection": 2,
            "pose": {
                "position": [cls.v_sec2_pose["position"][0], -10.0, cls.v_sec2_pose["position"][2]],
                "forward": cls.v_sec2_pose["forward"],
                "up": [0.0, 1.0, 0.0],
            },
            "rlOptions": {"repeat": 2, "maxSteps": 100, "officialProb": 1.0},
            "actions": [[0, 1, 0, 0, 0]] * 15,
        })
        # 11e: Final lap finish crossing (outcome == 1, repeat=2 early finish) + finishDriftGuard
        cls._add({
            "id": "cat11_rl_finish_and_drift_guard",
            "mode": "rl",
            "track": "village_R01",
            "laps": 2,
            "startType": "practice",
            "startSection": cls.v_last_sec,
            "pose": cls.v_last_pose,
            "initialOverrides": {
                "lap": 2,
                "vel": [cls.v_last_pose["forward"][0] * 55.0, 0.0, cls.v_last_pose["forward"][2] * 55.0],
                "speedSlots": [6, -1],
            },
            "rlOptions": {"repeat": 2, "maxSteps": 200, "finishAware": True, "finishDriftGuard": True},
            "autoReset": False,
            # Request drift near finish on final lap (should be guarded!) + drive across finish line
            "actions": [[2, 1, 1, 0, 0]] * 40,
        })
        # 11f: Shortcut fork reward/penalty on mine_R01 section 25
        cls._add({
            "id": "cat11_rl_shortcut_mine",
            "mode": "rl",
            "track": "mine_R01",
            "startType": "practice",
            "startSection": cls.mine_sc_sec,
            "pose": cls.mine_sc_pose,
            "initialOverrides": {
                "vel": [cls.mine_sc_pose["forward"][0] * 40.0, 0.0, cls.mine_sc_pose["forward"][2] * 40.0],
            },
            "rlOptions": {"repeat": 2, "maxSteps": 100, "shortcutReward": 12.0, "shortcutPenalty": 5.0},
            "actions": [[0, 1, 0, 0, 0]] * 35,
        })

    def _run_and_assert_physics(
        self,
        sc_id: str,
        *,
        pos_tol: float = 1e-2,
        vel_tol: float = 5e-2,
        kmh_tol: float = 0.2,
        gauge_tol: float = 2e-3,
        check_exact_ints: bool = True,
        parity: str = "fast",
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        sc = self.scenarios[sc_id]
        nres = self.node_results[sc_id]
        wres = run_warp_scenario(sc, parity=parity)
        rep = compare_physics_traces(
            nres, wres,
            pos_tol=pos_tol, vel_tol=vel_tol, kmh_tol=kmh_tol, gauge_tol=gauge_tol,
            check_exact_ints=check_exact_ints,
        )
        self.assertTrue(rep["ok"], f"[{sc_id}] Physics parity failed:\n{rep['first_err']}")
        return nres, wres, rep

    def _run_and_assert_rl(
        self,
        sc_id: str,
        *,
        obs_tol: float = 2e-2,
        rew_tol: float = 2e-2,
        pos_tol: float = 5e-2,
        parity: str = "fast",
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        sc = self.scenarios[sc_id]
        nres = self.node_results[sc_id]
        wres = run_warp_scenario(sc, parity=parity)
        rep = compare_rl_traces(nres, wres, obs_tol=obs_tol, rew_tol=rew_tol, pos_tol=pos_tol)
        self.assertTrue(rep["ok"], f"[{sc_id}] RL parity failed:\n{rep['first_err']}")
        return nres, wres, rep

    # ---- Category 1 ----
    def test_cat1_countdown_and_start_race_booster(self) -> None:
        n1, w1, _ = self._run_and_assert_physics("cat1_start_boost_hit", pos_tol=2e-3, vel_tol=5e-3, kmh_tol=0.05)
        self.assertIn(1, [f["physicsState"] for f in w1["frames"]], "Expected startRaceBooster (physicsState=1)")
        n2, w2, _ = self._run_and_assert_physics("cat1_start_boost_late", pos_tol=2e-3, vel_tol=5e-3, kmh_tol=0.05)
        self.assertNotIn(1, [f["physicsState"] for f in w2["frames"]], "Late throttle must NOT trigger startRaceBooster")
        _, w3, _ = self._run_and_assert_physics("cat1_start_boost_keys_tick6_keep", pos_tol=2e-3, vel_tol=5e-3, kmh_tol=0.05)
        self.assertEqual(w3["frames"][-1]["physicsState"], 1, "AI ranking keys rule must keep start boost on tick 6 release")
        _, w4, _ = self._run_and_assert_physics("cat1_start_boost_auto_tick6_cancel", pos_tol=2e-3, vel_tol=5e-3, kmh_tol=0.05)
        self.assertEqual(w4["frames"][-1]["physicsState"], 0, "Auto rule must cancel start boost on tick 6 release")

    # ---- Category 2 ----
    def test_cat2_longitudinal_karts_build_and_speed_tier(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat2_practice_accel_coast_brake_rev", pos_tol=5e-3, vel_tol=2e-2, kmh_tol=0.1)
        self.assertGreater(max(f["kmh"] for f in w1["frames"]), 150.0)
        self.assertLess(w1["frames"][-1]["numbers"][52], 0.0, "Expected reverse localForwardSpeed < 0")
        _, w2, _ = self._run_and_assert_physics("cat2_kart1636_build_speedtier", pos_tol=5e-3, vel_tol=2e-2, kmh_tol=0.1)
        self.assertGreater(max(f["kmh"] for f in w2["frames"]), 180.0)

    # ---- Category 3 ----
    def test_cat3_grip_steering_chord_and_envelope(self) -> None:
        self._run_and_assert_physics("cat3_steer_left_right_chord", pos_tol=1e-2, vel_tol=5e-2, kmh_tol=0.15)

    # ---- Category 4 ----
    def test_cat4_drift_lifecycle_nitro_mint_and_miniboost(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat4_drift_mint_miniboost", pos_tol=2e-2, vel_tol=1e-1, kmh_tol=0.3)
        self.assertGreaterEqual(max(f["nitro"] for f in w1["frames"]), 1, "Expected drift to mint >= 1 nitro card")
        self.assertIn(2, [f["physicsState"] for f in w1["frames"]], "Expected post-drift mini-boost (physicsState=2)")
        _, w2, _ = self._run_and_assert_physics("cat4_team_booster_mint", pos_tol=2e-2, vel_tol=1e-1, kmh_tol=0.3)
        self.assertIn(1, [f["drifting"] for f in w2["frames"]])

    # ---- Category 5 ----
    def test_cat5_normal_dual_booster_and_animation_timing(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat5_dual_booster_auto", pos_tol=2e-2, vel_tol=1e-1, kmh_tol=0.3)
        self.assertIn(10, [f["physicsState"] for f in w1["frames"]], "Expected dual booster (physicsState=10) in auto mode")
        _, w2, _ = self._run_and_assert_physics("cat5_dual_booster_keys_manual", pos_tol=2e-2, vel_tol=1e-1, kmh_tol=0.3)
        self.assertIn(3, [f["physicsState"] for f in w2["frames"]])

    # ---- Category 6 ----
    def test_cat6_exceed_and_charger(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat6_exceed_physics", pos_tol=1e-2, vel_tol=5e-2, kmh_tol=0.2)
        self.assertIn(1, [f["instantActive"] for f in w1["frames"]], "Expected exceed (instantAccelerationActive=1)")
        self._run_and_assert_physics("cat6_charger_expiry", pos_tol=1e-2, vel_tol=5e-2, kmh_tol=0.2)

    # ---- Category 7 ----
    def test_cat7_3d_wall_collision_spectrum(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat7_wall_highspeed_rebound", pos_tol=5e-2, vel_tol=0.25, kmh_tol=1.0)
        # Verify wall contact actually happened (crash anchor or angular kick)
        max_ang = max(float(np.linalg.norm(f["ang"])) for f in w1["frames"])
        self.assertGreater(max_ang, 0.2, "Expected wall rebound angular kick")
        self._run_and_assert_physics("cat7_wall_lowspeed_escape", pos_tol=3e-2, vel_tol=0.15, kmh_tol=0.5)

    # ---- Category 8 ----
    def test_cat8_airborne_drift_cancel_and_landing(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat8_airborne_drift_cancel_and_land", pos_tol=2e-2, vel_tol=1e-1, kmh_tol=0.3)
        grounded_seq = [f["grounded"] for f in w1["frames"]]
        self.assertIn(0, grounded_seq, "Expected airborne frames (grounded=0)")
        self.assertEqual(grounded_seq[-1], 1, "Expected landing back on track (grounded=1)")

    # ---- Category 9 ----
    def test_cat9_special_surfaces_slip_df_bcharge(self) -> None:
        _, w1, _ = self._run_and_assert_physics("cat9_slip_surface_wkc", pos_tol=3e-2, vel_tol=0.15, kmh_tol=0.5)
        self.assertIn(4, [f["surfaceCode"] for f in w1["frames"]], "Expected slip surface (code=4)")
        _, w2, _ = self._run_and_assert_physics("cat9_df_gravity_wkc", pos_tol=3e-2, vel_tol=0.15, kmh_tol=0.5)
        self.assertTrue(any(abs(f["roadFactor"] - 1.0) > 1e-3 for f in w2["frames"]), "Expected DF roadFactor != 1.0")
        _, w3, _ = self._run_and_assert_physics("cat9_bcharge_beach", pos_tol=3e-2, vel_tol=0.15, kmh_tol=0.5)
        self.assertIn(5, [f["surfaceCode"] for f in w3["frames"]], "Expected bcharge surface (code=5)")

    def test_sustained_steering_and_drift_match_every_frame(self) -> None:
        # Short straight-line tests hide one-ULP errors in steering, suspension
        # and wheel hits. Exercise these without embedding a player's inputs.
        cycle = (
            [K_UP] * 67 + [K_UP | K_LEFT] * 15 + [K_UP | K_LEFT | K_DRIFT] * 8
            + [K_UP | K_LEFT] * 7 + [K_UP | K_RIGHT] * 5 + [K_UP] * 6
            + [K_NONE] * 3 + [K_UP] * 36 + [K_UP | K_RIGHT] * 15
            + [K_UP | K_RIGHT | K_DRIFT] * 7 + [K_UP | K_RIGHT] * 8
            + [K_UP | K_LEFT] * 8 + [K_NONE] * 3 + [K_UP | K_BOOST] * 20
            + [K_UP] * 10 + [K_UP | K_EXCEED] * 12 + [K_UP] * 18
        )
        sc = {
            "id": "sustained", "mode": "physics", "track": "pirate_R01",
            "startType": "official", "kartItemId": 1587, "dualBoost": "keys",
            "keys": [K_UP | K_LEFT] * 6 + [K_UP | K_RIGHT] * 4 + [K_UP] * 4
                    + [K_UP | K_LEFT] * 8 + [K_UP] * 3 + [K_UP | K_RIGHT] * 6
                    + [K_UP] * 5 + cycle * 4,
        }
        ensure_track_file(sc["track"])
        ref = run_node_oracle_batch([sc])[sc["id"]]["frames"]
        self.assertFalse(ref[-1]["done"])
        self.assertTrue(any(frame["drifting"] for frame in ref))
        for mode in ("fast", "strict"):
            with self.subTest(mode=mode):
                frames = run_warp_scenario(sc, parity=mode)["frames"]
                self.assertEqual(len(ref), len(frames))
                for expected, actual in zip(ref, frames):
                    for key in ("pos", "vel", "ang", "right", "fwd", "up", "wheelHits",
                                "wheelComp", "physicsState", "boostTime", "boostGauge",
                                "drifting", "nitro", "rescues", "done", "raceMs"):
                        self.assertEqual(expected[key], actual[key],
                                         f"tick={expected['tick']} field={key} mode={mode}")

    def test_full_race_from_grid_matches_node_at_every_decision(self) -> None:
        # A complete straight course with a 160 ms throttle release. Keep the
        # first terminal state so an automatic reset cannot hide a mismatch.
        throttle = [0, 1, 0, 0, 0]
        sc = {
            "id": "full_race", "mode": "rl", "track": "village_I11",
            "kartItemId": 1587, "laps": 1, "dualBoost": "keys",
            "startType": "official", "autoReset": False,
            "rlOptions": {"repeat": 2, "maxSteps": 600, "officialProb": 1.0, "finishDriftGuard": False},
            "actions": [throttle] * 55 + [[0, 0, 0, 0, 0]] * 5 + [throttle] * 450,
        }
        ensure_track_file(sc["track"])
        ref = run_node_oracle_batch([sc])[sc["id"]]["steps"]
        self.assertEqual(ref[-1]["outcome"], 1)
        self.assertGreater(ref[-1]["raceMs"], 0)
        for mode in ("fast", "strict"):
            with self.subTest(mode=mode):
                steps = run_warp_scenario(sc, parity=mode)["steps"]
                self.assertEqual(len(ref), len(steps))
                for expected, actual in zip(ref, steps):
                    for key in ("pos", "vel", "kmh", "done", "outcome", "raceMs"):
                        self.assertEqual(expected[key], actual[key],
                                         f"step={expected['step']} field={key} mode={mode}")

    # ---- Category 11 ----
    def test_cat11_rl_contract_obs_rewards_rescues_outcomes(self) -> None:
        self._run_and_assert_rl("cat11_rl_obs_rewards_ksv", obs_tol=3e-2, rew_tol=3e-2, pos_tol=5e-2)
        _, w_ex, _ = self._run_and_assert_rl("cat11_rl_exceed_reward", obs_tol=3e-2, rew_tol=3e-2, pos_tol=5e-2)
        self.assertGreater(sum(s["reward"] for s in w_ex["steps"]), 0.0)
        _, w_tr, _ = self._run_and_assert_rl("cat11_rl_truncation_autoreset", obs_tol=3e-2, rew_tol=3e-2, pos_tol=5e-2)
        self.assertEqual(w_tr["steps"][19]["done"], 2, "Expected truncation (done=2) at step 20")
        self.assertEqual(w_tr["steps"][19]["outcome"], 5, "Expected truncated outcome=5")
        _, w_rs, _ = self._run_and_assert_rl("cat11_rl_low_y_rescue", obs_tol=3e-2, rew_tol=3e-2, pos_tol=5e-2)
        self.assertGreaterEqual(w_rs["steps"][0]["rescues"], 1, "Expected y < -5 rescue on first decision")
        for mode in ("fast", "strict"):
            n_fin, w_fin, _ = self._run_and_assert_rl(
                "cat11_rl_finish_and_drift_guard", obs_tol=5e-2, rew_tol=5e-2, pos_tol=0.1, parity=mode,
            )
            # The lateral rays run along a road seam here. Keep both the
            # wall ranges and cliff flags aligned at the original pose.
            np.testing.assert_allclose(w_fin["obs0"][58:80], n_fin["obs0"][58:80], rtol=0, atol=1e-5)
            self.assertEqual(w_fin["steps"][-1]["outcome"], 1, "Expected finished outcome=1")
        self._run_and_assert_rl("cat11_rl_shortcut_mine", obs_tol=5e-2, rew_tol=5e-2, pos_tol=0.1)


if __name__ == "__main__":
    unittest.main()
