#!/usr/bin/env python3
"""Full-Scale Xun-Series Speed-Track Foundation Base Model Trainer for KartSim.

Covers the complete Cartesian universe without static `max_entries` truncation:
  1. All trainable Speed tracks (`gameType == "speed"`, 130 canonical speed tracks; excludes item & `_I*_rvs` tracks)
  2. All Xun-series speed karts (`engineGrade == 9`, `kartType == 2`, 78 karts)
  3. All Xun garage-tuning dimensions — explicitly balancing BOTH:
       - WITHOUT tuning (`build == ""` / 原装车)
       - WITH tuning (full_max, charge/corner, boost/transform, all 10 Xun `exceed` types `x1..x10`,
         parts-only, skills-only, cube-only, mid-tier, and randomized legal garage loadouts)
  4. All 126 real-physics flying pets + WITHOUT flying pet (`pet == 0`) — explicitly stratified across all 4 quadrants:
       - Q00: 无改装 + 无飞宠 (`build == ""`, `pet == 0`)
       - Q01: 无改装 + 有飞宠 (`build == ""`, `pet > 0`)
       - Q10: 有改装 + 无飞宠 (`build != ""`, `pet == 0`)
       - Q11: 有改装 + 有飞宠 (`build != ""`, `pet > 0`)

Engineered for >=80GB VRAM GPUs (NVIDIA H100 80GB / A100 80GB):
  - `foundation_xl` (56.64M params) + native 9464-dim `foundation_obs_v1` dual-layer 24x13 BEV + 84-dim `VehicleTuning`
  - Pre-fits `VehPhysNormalizer` across the full deduplicated `(78 Xun karts x stock/tuned x pet=0/20 pet signatures)` space
  - Background CPU `WarpTrackAssets` prefetcher + LRU `.cache/warp-assets` disk cap + clean CUDA memory rotation
  - Two-stage Consensus curriculum (`gauge_reward` & `critic_stem_grad_scale`: `0.25 -> 0.10`)
  - Atomic checkpointing (`last.pt` & `best.pt`) compatible 1:1 with `kart_train.py lora`, `eval`, and `panel.py`
  - Non-blocking background child-process Hugging Face single-file replacement backup (`--hf-repo`, `--hf-filename`)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
ROOT = WEBCLONE.parent
for _p in (HERE, WEBCLONE, WEBCLONE / "farm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cohort_builder
import config
import flying_pet
import kart_build
import model_registry
import model_store
import newmap
import race_options
import train as base_train
import train_unified
import virtual_walls
import warp_backend
from action_space import HEADS
from foundation_model import (
    FOUNDATION_VEH_DIM,
    FOUNDATION_WINDOW,
    OBS_SCHEMA_NATIVE,
    SingleFrameHistoryBuffer,
    extract_veh_phys_84,
)

PET_STAT_KEYS: tuple[str, ...] = (
    "dragFactor",
    "forwardAccel",
    "driftEscapeForce",
    "cornerDrawFactor",
    "normalBoosterTime",
    "itemBoosterTime",
    "teamBoosterTime",
    "startForwardAccelItem",
    "startForwardAccelSpeed",
)

QUADRANT_NAMES: tuple[str, ...] = (
    "Q00_stock_nopet",
    "Q01_stock_pet",
    "Q10_tuned_nopet",
    "Q11_tuned_pet",
)


def _pet_physics_signature(stats: dict[str, Any] | None) -> tuple[float, ...]:
    if not isinstance(stats, dict):
        return (0.0,) * len(PET_STAT_KEYS)
    return tuple(round(float(stats.get(k, 0.0) or 0.0), 6) for k in PET_STAT_KEYS)


def discover_xun_speed_universe(client_dir: Path | None = None) -> dict[str, Any]:
    """Discover and validate all canonical speed tracks, Xun speed karts, build capabilities, and flying pets."""
    cdir = Path(client_dir or base_train.CLIENT)
    # Ensure authoritative kart-profiles.json, kart-builds.json, and flying-pets.json exist
    try:
        base_train.prepare("village_R01")
    except Exception:
        pass
    try:
        kart_build.ensure_catalog(cdir, config.BENCH)
    except Exception:
        pass
    try:
        flying_pet.ensure_catalog(cdir, config.BENCH)
    except Exception:
        pass

    all_maps = newmap.maps()
    speed_tracks = sorted(
        [
            row
            for row in all_maps
            if row.get("trainable")
            and not row.get("virtual")
            and str(row.get("gameType") or "").lower() == "speed"
        ],
        key=lambda r: r["track"],
    )
    if not speed_tracks:
        raise RuntimeError("未找到任何可训练竞速赛道（gameType=='speed'）。")

    _, valid_karts = train_unified._load_cli_catalogs(cdir)
    # Cross-check shop catalog + vehicle-details for authoritative kartType==2 & engineGrade==9
    shop_types: dict[int, tuple[int | None, int | None, str]] = {}
    shop_path = WEBCLONE / "api" / "api_shop_catalog.json"
    if shop_path.is_file():
        for item in json.loads(shop_path.read_text("utf-8")).get("items", []):
            if item.get("kind") == "kart" and isinstance(item.get("itemId"), int):
                shop_types[int(item["itemId"])] = (
                    item.get("engineGrade"),
                    item.get("kartType"),
                    str(item.get("name") or ""),
                )
    vd_path = ROOT.parent / "server-go" / "internal" / "data" / "economy" / "vehicle-details.json"
    if vd_path.is_file():
        for v in json.loads(vd_path.read_text("utf-8")).get("vehicles", []):
            ident = v.get("identity") or {}
            kid = ident.get("itemId")
            if isinstance(kid, int) and kid not in shop_types:
                shop_types[kid] = (
                    ident.get("engineGrade"),
                    ident.get("kartType"),
                    str(ident.get("title") or ""),
                )

    xun_speed_karts: list[dict[str, Any]] = []
    for kid in sorted(valid_karts):
        if kid <= 0:
            continue
        krow = valid_karts[kid]
        s_grade, s_type, s_name = shop_types.get(kid, (None, None, ""))
        grade = s_grade if s_grade is not None else krow.get("grade")
        ktype = s_type if s_type is not None else krow.get("type")
        if grade == 9 and ktype == 2:
            name = str(krow.get("name") or s_name or f"迅跑车 #{kid}")
            able = kart_build.kart_capability(cdir, kid, grade, name)
            xun_speed_karts.append({
                "id": kid,
                "name": name,
                "grade": 9,
                "type": 2,
                "able": able,
            })

    if not xun_speed_karts:
        raise RuntimeError("未找到任何迅系列竞速跑车（engineGrade==9 & kartType==2）。")

    pet_rows = flying_pet.entries(cdir)
    sig_groups: dict[tuple[float, ...], list[dict[str, Any]]] = {}
    for prow in pet_rows:
        sig = _pet_physics_signature(prow.get("stats"))
        sig_groups.setdefault(sig, []).append(prow)
    ordered_sigs = sorted(sig_groups.keys())

    return {
        "client_dir": cdir,
        "speed_tracks": speed_tracks,
        "xun_speed_karts": xun_speed_karts,
        "flying_pets": pet_rows,
        "pet_sig_groups": [sig_groups[s] for s in ordered_sigs],
        "pet_signatures_count": len(ordered_sigs),
    }


def generate_xun_tuned_build(kart_row: dict[str, Any], rng: random.Random, archetype_idx: int | None = None) -> str:
    """Generate a validated non-empty Xun garage build across 9 complementary tuning archetypes."""
    kid = int(kart_row["id"])
    able = kart_row.get("able")
    if not able:
        return ""

    locks = list(able.get("locks") or [False, False, False, False])
    can_parts = able.get("parts") == "xun" and not all(locks)
    can_xun_skills = able.get("progression") == "xun"
    can_cube = bool(able.get("cube"))

    choice = (archetype_idx % 9) if archetype_idx is not None else rng.randrange(9)
    build: dict[str, Any] = {"parts": {}}

    def _set_parts(level_val: int) -> None:
        if can_parts:
            for idx, slot in enumerate(kart_build.SLOTS):
                if not locks[idx]:
                    build["parts"][slot] = int(level_val)

    if choice == 0:
        # 满改毕业竞速套 (full_max: lv30 parts + 15pt speed/accel/drift + speed cube)
        _set_parts(30)
        if can_xun_skills:
            build["skills"] = [(1, 5), (3, 5), (8, 5)]
        if can_cube:
            build["cube"] = [(1, 3), (2, 3), (9, 3)]
    elif choice == 1:
        # 满改弯道集气套 (lv30 parts + 15pt corner/speed/charge + charge/boost cube)
        _set_parts(30)
        if can_xun_skills:
            build["skills"] = [(2, 5), (3, 5), (9, 5)]
        if can_cube:
            build["cube"] = [(1, 3), (5, 3), (8, 3)]
    elif choice == 2:
        # 满改氮气时长变形套 (lv30 parts + 15pt speed/boost_time/transform + corner/transform cube)
        _set_parts(30)
        if can_xun_skills:
            build["skills"] = [(3, 5), (4, 5), (7, 5)]
        if can_cube:
            build["cube"] = [(1, 3), (3, 3), (7, 3)]
    elif choice == 3:
        # 迅专属超负荷类型切换套 (exceed x1..x10 + full or mid parts/skills/cube)
        _set_parts(30 if rng.random() < 0.7 else 20)
        if able.get("parts") == "xun":
            build["exceed"] = rng.randint(1, 10)
        if can_xun_skills:
            build["skills"] = [(1, 5), (3, 5), (8, 5)] if rng.random() < 0.5 else [(2, 5), (3, 5), (9, 5)]
        if can_cube and rng.random() < 0.8:
            build["cube"] = [(1, 3), (2, 3), (9, 3)]
    elif choice == 4:
        # 仅满级部件（无强化、无魔方）
        _set_parts(30)
    elif choice == 5:
        # 仅满级迅强化（原装部件、无魔方）
        if can_xun_skills:
            skill_sets = (
                [(1, 5), (3, 5), (8, 5)],
                [(2, 5), (3, 5), (9, 5)],
                [(3, 5), (4, 5), (8, 5)],
            )
            build["skills"] = list(skill_sets[rng.randrange(len(skill_sets))])
    elif choice == 6:
        # 仅改装魔方（原装部件、无强化）
        if can_cube:
            cube_sets = (
                [(1, 3), (2, 3), (9, 3)],
                [(1, 3), (5, 3), (8, 3)],
                [(1, 3), (3, 3), (8, 3)],
            )
            build["cube"] = list(cube_sets[rng.randrange(len(cube_sets))])
    elif choice == 7:
        # 半改/过渡进阶套（部件 lv10~20 + 6~10 点强化 + 2级魔方）
        _set_parts(rng.choice((10, 15, 20)))
        if can_xun_skills:
            build["skills"] = [(1, 3), (3, 4), (8, 3)]
        if can_cube:
            build["cube"] = [(1, 2), (2, 2), (9, 2)]
    else:
        # 随机合法自由改装（覆盖任意玩家自定义车库组合）
        if can_parts:
            for idx, slot in enumerate(kart_build.SLOTS):
                if not locks[idx] and rng.random() < 0.85:
                    build["parts"][slot] = rng.choice((1, 5, 10, 15, 20, 25, 30))
        if able.get("parts") == "xun" and rng.random() < 0.45:
            build["exceed"] = rng.randint(1, 10)
        if can_xun_skills and rng.random() < 0.8:
            chosen_skills = sorted(rng.sample([1, 2, 3, 4, 6, 7, 8, 9], 3))
            budget = rng.choice((3, 6, 10, 15))
            pts = [0, 0, 0]
            for _ in range(budget):
                avail = [i for i in range(3) if pts[i] < 5]
                if not avail:
                    break
                pts[rng.choice(avail)] += 1
            if any(pts):
                build["skills"] = [(chosen_skills[i], pts[i]) for i in range(3) if pts[i] > 0]
        if can_cube and rng.random() < 0.75:
            chosen_funcs = sorted(rng.sample([1, 2, 3, 5, 6, 7, 8, 9], 3))
            build["cube"] = [(fn, rng.randint(1, 3)) for fn in chosen_funcs]

    code = kart_build.encode(build)
    if not code:
        # Fallback to full_max if a single-component archetype wasn't supported on this kart
        fallback = cohort_builder.preset_build_for_kart("full_max", kid, able)
        return fallback or ""
    try:
        return kart_build.check(code, able, kid)
    except ValueError:
        fallback = cohort_builder.preset_build_for_kart("full_max", kid, able)
        return fallback or ""


class XunSpeedFoundationSampler:
    """Epoch-shuffled, 4-quadrant stratified sampler over 130 Speed Tracks x 78 Xun Speed Karts x Builds x Flying Pets."""

    def __init__(
        self,
        universe: dict[str, Any],
        seed: int = 1,
        mode: str = race_options.DEFAULT_MODE,
        speed_version: str = race_options.DEFAULT_VERSION,
        speed_tier: str = race_options.DEFAULT_TIER,
    ) -> None:
        self.universe = universe
        self.client_dir: Path = universe["client_dir"]
        self.tracks: list[dict[str, Any]] = list(universe["speed_tracks"])
        self.karts: list[dict[str, Any]] = list(universe["xun_speed_karts"])
        self.pet_sig_groups: list[list[dict[str, Any]]] = list(universe["pet_sig_groups"])
        self.mode, self.speed_version, self.speed_tier = race_options.normalize(mode, speed_version, speed_tier)[:3]

        self.rng = random.Random(int(seed))
        self._track_deck: list[dict[str, Any]] = []
        self._kart_deck: list[dict[str, Any]] = []
        self._sig_deck: list[int] = []
        self._pet_cursors: list[int] = [0] * max(1, len(self.pet_sig_groups))
        self._archetype_cursor = 0
        self.quadrant_counts: dict[str, int] = {q: 0 for q in QUADRANT_NAMES}

    def _next_track(self) -> dict[str, Any]:
        if not self._track_deck:
            self._track_deck = list(self.tracks)
            self.rng.shuffle(self._track_deck)
        return self._track_deck.pop()

    def _next_kart(self) -> dict[str, Any]:
        if not self._kart_deck:
            self._kart_deck = list(self.karts)
            self.rng.shuffle(self._kart_deck)
        return self._kart_deck.pop()

    def _next_equipped_pet(self) -> dict[str, Any]:
        if not self.pet_sig_groups:
            return {"id": 0, "name": "无飞宠"}
        if not self._sig_deck:
            self._sig_deck = list(range(len(self.pet_sig_groups)))
            self.rng.shuffle(self._sig_deck)
        g_idx = self._sig_deck.pop()
        group = self.pet_sig_groups[g_idx]
        cur = self._pet_cursors[g_idx] % len(group)
        self._pet_cursors[g_idx] += 1
        return group[cur]

    def sample_batch(self, num_slots: int) -> list[dict[str, Any]]:
        """Sample `num_slots` distinct-track entries stratified across all 4 `(改装有无) x (飞宠有无)` quadrants."""
        m = max(1, int(num_slots))
        if m >= 4:
            q00 = max(1, round(m * 0.1667))  # 无改装 + 无飞宠 (~16.7%)
            q01 = max(1, round(m * 0.1667))  # 无改装 + 有飞宠 (~16.7%)
            q10 = max(1, round(m * 0.1667))  # 有改装 + 无飞宠 (~16.7%)
            q11 = max(1, m - q00 - q01 - q10)  # 有改装 + 有飞宠 (~50.0%)
            quads = (
                ["Q00_stock_nopet"] * q00
                + ["Q01_stock_pet"] * q01
                + ["Q10_tuned_nopet"] * q10
                + ["Q11_tuned_pet"] * q11
            )[:m]
        else:
            quads = [QUADRANT_NAMES[(sum(self.quadrant_counts.values()) + i) % 4] for i in range(m)]
        self.rng.shuffle(quads)

        batch: list[dict[str, Any]] = []
        used_tracks_in_batch: set[str] = set()
        for quad in quads:
            # Prefer distinct speed tracks inside each active GPU batch
            t_row = self._next_track()
            if len(self.tracks) >= m and t_row["track"] in used_tracks_in_batch:
                for _ in range(len(self.tracks)):
                    cand = self._next_track()
                    if cand["track"] not in used_tracks_in_batch:
                        t_row = cand
                        break
            used_tracks_in_batch.add(t_row["track"])

            k_row = self._next_kart()
            is_tuned = quad in ("Q10_tuned_nopet", "Q11_tuned_pet")
            has_pet = quad in ("Q01_stock_pet", "Q11_tuned_pet")

            if is_tuned:
                build_code = generate_xun_tuned_build(k_row, self.rng, archetype_idx=self._archetype_cursor)
                self._archetype_cursor += 1
            else:
                build_code = ""

            if has_pet:
                prow = self._next_equipped_pet()
                pet_id = int(prow["id"])
                pet_name = str(prow.get("name") or f"飞宠 #{pet_id}")
            else:
                pet_id = 0
                pet_name = "无飞宠"

            self.quadrant_counts[quad] += 1
            tid = t_row["track"]
            kid = int(k_row["id"])
            key = cohort_builder.entry_key(tid, kid, build_code, pet_id, self.mode, self.speed_version, self.speed_tier)
            batch.append({
                "key": key,
                "quadrant": quad,
                "track": tid,
                "trackName": str(t_row.get("name") or tid),
                "laps": int(t_row.get("laps") or 2),
                "kart": kid,
                "kartName": str(k_row.get("name") or f"车型 {kid}"),
                "build": build_code,
                "buildLabel": kart_build.short(build_code) if build_code else "原装",
                "pet": pet_id,
                "petName": pet_name,
                "mode": self.mode,
                "speedVersion": self.speed_version,
                "speedTier": self.speed_tier,
            })
        return batch


def build_fixed_validation_suite(universe: dict[str, Any]) -> list[dict[str, Any]]:
    """Build an 8-target deterministic Node V8 validation benchmark spanning all 4 quadrants & track mechanisms."""
    by_track = {r["track"].lower(): r for r in universe["speed_tracks"]}
    wanted_tracks = ["village_R01", "forest_R01", "mine_R01", "pirate_R01"]
    chosen_tracks: list[dict[str, Any]] = []
    for t in wanted_tracks:
        if t.lower() in by_track:
            chosen_tracks.append(by_track[t.lower()])
    for r in universe["speed_tracks"]:
        if len(chosen_tracks) >= 4:
            break
        if r not in chosen_tracks:
            chosen_tracks.append(r)

    karts_by_id = {int(k["id"]): k for k in universe["xun_speed_karts"]}
    # Representative iconic Xun speed karts (#1587 疾影 迅, #1518 棉花糖 迅, #1574 黑骑士 迅, #1616 等离子 迅)
    preferred_kids = [1587, 1518, 1574, 1616]
    chosen_karts = [karts_by_id[k] for k in preferred_kids if k in karts_by_id]
    for k in universe["xun_speed_karts"]:
        if len(chosen_karts) >= 4:
            break
        if k not in chosen_karts:
            chosen_karts.append(k)

    # Pick 2 distinct non-zero flying-pet physics signatures
    rep_pets: list[dict[str, Any]] = []
    for grp in sorted(universe["pet_sig_groups"], key=lambda g: -abs(float((g[0].get("stats") or {}).get("forwardAccel", 0)))):
        rep_pets.append(grp[0])
        if len(rep_pets) >= 2:
            break
    if not rep_pets:
        rep_pets = [{"id": 0, "name": "无飞宠"}]

    rng = random.Random(20261207)
    specs = [
        # All 4 quadrants x 2 complementary tracks/karts = 8 fixed validation benchmarks
        (chosen_tracks[0], chosen_karts[0], False, None, "Q00_stock_nopet"),
        (chosen_tracks[1 % len(chosen_tracks)], chosen_karts[1 % len(chosen_karts)], False, rep_pets[0], "Q01_stock_pet"),
        (chosen_tracks[2 % len(chosen_tracks)], chosen_karts[2 % len(chosen_karts)], True, None, "Q10_tuned_nopet"),
        (chosen_tracks[3 % len(chosen_tracks)], chosen_karts[3 % len(chosen_karts)], True, rep_pets[-1], "Q11_tuned_pet"),
        (chosen_tracks[0], chosen_karts[2 % len(chosen_karts)], True, rep_pets[0], "Q11_tuned_pet"),
        (chosen_tracks[2 % len(chosen_tracks)], chosen_karts[0], False, None, "Q00_stock_nopet"),
        (chosen_tracks[1 % len(chosen_tracks)], chosen_karts[3 % len(chosen_karts)], True, None, "Q10_tuned_nopet"),
        (chosen_tracks[3 % len(chosen_tracks)], chosen_karts[1 % len(chosen_karts)], False, rep_pets[-1], "Q01_stock_pet"),
    ]
    suite: list[dict[str, Any]] = []
    for idx, (t_row, k_row, tuned, prow, qname) in enumerate(specs):
        bcode = generate_xun_tuned_build(k_row, rng, archetype_idx=(idx % 3)) if tuned else ""
        pid = int(prow["id"]) if prow else 0
        pname = str(prow.get("name") or f"飞宠 #{pid}") if pid else "无飞宠"
        suite.append({
            "key": cohort_builder.entry_key(
                t_row["track"], int(k_row["id"]), bcode, pid,
                race_options.DEFAULT_MODE, race_options.DEFAULT_VERSION, race_options.DEFAULT_TIER,
            ),
            "quadrant": qname,
            "track": t_row["track"],
            "trackName": str(t_row.get("name") or t_row["track"]),
            "laps": int(t_row.get("laps") or 2),
            "kart": int(k_row["id"]),
            "kartName": str(k_row.get("name") or k_row["id"]),
            "build": bcode,
            "buildLabel": kart_build.short(bcode) if bcode else "原装",
            "pet": pid,
            "petName": pname,
            "mode": race_options.DEFAULT_MODE,
            "speedVersion": race_options.DEFAULT_VERSION,
            "speedTier": race_options.DEFAULT_TIER,
        })
    return suite


def _export_entry_assets(entry: dict[str, Any], dual_boost: str = "keys") -> tuple[str, Any]:
    """Export/load cached `WarpTrackAssets` on CPU (thread-safe for background prefetch & calibration)."""
    from warp_env.asset_cache import load_or_export_assets

    track_file, about = base_train.prepare(entry["track"])
    laps = int(entry.get("laps") or about.get("laps") or 2)
    vwall = virtual_walls.wall_file(entry["track"])
    race_setting = race_options.normalize(
        entry.get("mode", race_options.DEFAULT_MODE),
        entry.get("speedVersion", race_options.DEFAULT_VERSION),
        entry.get("speedTier", race_options.DEFAULT_TIER),
        entry.get("build", ""),
        entry.get("pet", 0),
    )
    assets = load_or_export_assets(
        str(base_train.CLIENT / track_file),
        laps=laps,
        kart_item_id=int(entry.get("kart", 0)),
        kart_build=race_options.build_of(race_setting),
        speed_version=str(race_setting[1]),
        speed_grade=int(race_options.speed(*race_setting)),
        booster=bool(race_options.booster(race_setting[0])),
        virtual_walls=str(vwall) if vwall else "",
        dual_boost=dual_boost,
        flying_pet=race_options.pet_of(race_setting),
    )
    return assets.cache_key, assets


def calibrate_full_xun_veh_normalizer(
    policy: nn.Module,
    universe: dict[str, Any],
    cache_path: Path,
    workers: int = 8,
) -> int:
    """Fit `policy.veh_normalizer` across all 78 Xun speed karts x stock/tuned/exceed x pet=0/20 pet signatures."""
    from warp_env.asset_cache import ensure_exporter_bundle
    from warp_env.state import build_vehicle_tuning

    if cache_path.is_file():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(saved, torch.Tensor) and saved.ndim == 2 and saved.shape[1] == FOUNDATION_VEH_DIM and saved.shape[0] >= 32:
            uniq = policy.veh_normalizer.fit_deduplicated(saved)
            print(f"[VehPhysNormalizer] Loaded cached {saved.shape[0]} calibration samples -> {uniq} unique 84D physics vectors.", flush=True)
            return uniq

    ref_track = universe["speed_tracks"][0]
    base_train.prepare(ref_track["track"])
    ensure_exporter_bundle(base_train.CLIENT)

    rng = random.Random(424242)
    rep_pets = [0] + [int(grp[0]["id"]) for grp in universe["pet_sig_groups"]]
    calib_entries: list[dict[str, Any]] = []
    # 1) Every one of the 78 Xun speed karts in BOTH stock+pet0 and full_max+pet
    for idx, k_row in enumerate(universe["xun_speed_karts"]):
        calib_entries.append({
            "track": ref_track["track"],
            "laps": int(ref_track.get("laps") or 2),
            "kart": int(k_row["id"]),
            "build": "",
            "pet": 0,
            "mode": race_options.DEFAULT_MODE,
            "speedVersion": race_options.DEFAULT_VERSION,
            "speedTier": race_options.DEFAULT_TIER,
        })
        tuned_code = generate_xun_tuned_build(k_row, rng, archetype_idx=(idx % 9))
        pet_choice = rep_pets[(idx % (len(rep_pets) - 1)) + 1] if len(rep_pets) > 1 else 0
        calib_entries.append({
            "track": ref_track["track"],
            "laps": int(ref_track.get("laps") or 2),
            "kart": int(k_row["id"]),
            "build": tuned_code,
            "pet": pet_choice,
            "mode": race_options.DEFAULT_MODE,
            "speedVersion": race_options.DEFAULT_VERSION,
            "speedTier": race_options.DEFAULT_TIER,
        })
    # 2) Sweep all 10 exceed types (x1..x10) and all unique flying-pet signatures across anchor Xun karts
    anchor_kart = universe["xun_speed_karts"][0]
    for ex in range(1, 11):
        able = anchor_kart.get("able")
        code = ""
        if able and able.get("parts") == "xun":
            try:
                code = kart_build.check(f"e30h30w30b30x{ex}s153585c132393", able, int(anchor_kart["id"]))
            except ValueError:
                code = generate_xun_tuned_build(anchor_kart, rng, archetype_idx=0)
        calib_entries.append({
            "track": ref_track["track"],
            "laps": int(ref_track.get("laps") or 2),
            "kart": int(anchor_kart["id"]),
            "build": code,
            "pet": rep_pets[ex % len(rep_pets)],
            "mode": race_options.DEFAULT_MODE,
            "speedVersion": race_options.DEFAULT_VERSION,
            "speedTier": race_options.DEFAULT_TIER,
        })
    for pid in rep_pets:
        calib_entries.append({
            "track": ref_track["track"],
            "laps": int(ref_track.get("laps") or 2),
            "kart": int(anchor_kart["id"]),
            "build": "",
            "pet": int(pid),
            "mode": race_options.DEFAULT_MODE,
            "speedVersion": race_options.DEFAULT_VERSION,
            "speedTier": race_options.DEFAULT_TIER,
        })

    print(f"[VehPhysNormalizer] Exporting {len(calib_entries)} full-envelope Xun vehicle+build+pet physics configs...", flush=True)
    t0 = time.time()
    vecs: list[torch.Tensor] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex_pool:
        futs = [ex_pool.submit(_export_entry_assets, e, "keys") for e in calib_entries]
        for fut in concurrent.futures.as_completed(futs):
            _, assets = fut.result()
            vt = build_vehicle_tuning(assets)
            vecs.append(extract_veh_phys_84(vt))

    batch = torch.stack(vecs, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = cache_path.with_suffix(".tmp")
    torch.save(batch, tmp_c)
    tmp_c.replace(cache_path)
    uniq = policy.veh_normalizer.fit_deduplicated(batch)
    print(
        f"[VehPhysNormalizer] Fitted {uniq} deduplicated 84D physics signatures from {batch.shape[0]} samples in {time.time() - t0:.1f}s.",
        flush=True,
    )
    return uniq


def prune_warp_asset_cache(protected_keys: set[str], max_mb: float = 1500.0) -> None:
    """Keep `.cache/warp-assets` disk footprint bounded via mtime LRU while protecting active & prefetched keys."""
    from warp_env.asset_cache import CACHE_DIR

    if not CACHE_DIR.is_dir() or max_mb <= 0:
        return
    limit_bytes = int(max_mb * 1024 * 1024)
    files: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for p in CACHE_DIR.iterdir():
        if not p.is_file() or p.name.endswith(".tmp"):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        total_bytes += st.st_size
        files.append((st.st_mtime, st.st_size, p))
    if total_bytes <= limit_bytes:
        return
    files.sort(key=lambda x: x[0])  # oldest first
    for _, sz, p in files:
        if total_bytes <= int(limit_bytes * 0.75):
            break
        stem = p.name.split(".", 1)[0]
        key_tail = stem.rsplit("-", 1)[-1] if "-" in stem else ""
        if key_tail in protected_keys:
            continue
        try:
            p.unlink(missing_ok=True)
            total_bytes -= sz
        except OSError:
            pass


class DynamicXunWarpPool:
    """Multi-slot GPU/CPU vectorized pool with background CPU `WarpTrackAssets` prefetching & zero-leak rotation."""

    def __init__(
        self,
        sampler: XunSpeedFoundationSampler,
        total_envs: int,
        active_slots: int,
        use_warp: bool,
        device: torch.device,
        args: argparse.Namespace,
        spec: model_registry.BackboneSpec,
    ) -> None:
        self.sampler = sampler
        self.active_slots = max(1, int(active_slots))
        self.envs_per_slot = max(1, int(total_envs) // self.active_slots)
        self.use_warp = bool(use_warp)
        self.device = device
        self.args = args
        self.spec = spec
        self.slots: list[dict[str, Any]] = []
        self.total = 0
        self.obs_dim = spec.obs_dim
        self.rotation = 0
        self.active_cache_keys: set[str] = set()

        self._prefetch_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self._next_batch_future: concurrent.futures.Future | None = None

        initial_entries = self.sampler.sample_batch(self.active_slots)
        initial_prepared = self._prepare_batch_sync(initial_entries)
        self._activate_prepared(initial_prepared, seed_offset=0)
        self._schedule_next_prefetch()

    def _prepare_batch_sync(self, entries: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str, Any]]:
        if not self.use_warp:
            return [(e, "", None) for e in entries]
        from warp_env.asset_cache import ensure_exporter_bundle

        base_train.prepare(entries[0]["track"])
        ensure_exporter_bundle(base_train.CLIENT)
        out: list[tuple[dict[str, Any], str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(entries))) as pool:
            futs = [pool.submit(_export_entry_assets, e, "keys") for e in entries]
            for e, fut in zip(entries, futs):
                ckey, assets = fut.result()
                out.append((e, ckey, assets))
        return out

    def _schedule_next_prefetch(self) -> None:
        if not self.use_warp:
            return
        next_entries = self.sampler.sample_batch(self.active_slots)
        self._next_batch_future = self._prefetch_executor.submit(self._prepare_batch_sync, next_entries)

    def _build_one_slot(self, entry: dict[str, Any], assets: Any, seed: int, gauge_reward: float):
        track_file, about = base_train.prepare(entry["track"])
        laps = int(entry.get("laps") or about.get("laps") or 2)
        vwall = virtual_walls.wall_file(entry["track"])
        race_setting = race_options.normalize(
            entry.get("mode", race_options.DEFAULT_MODE),
            entry.get("speedVersion", race_options.DEFAULT_VERSION),
            entry.get("speedTier", race_options.DEFAULT_TIER),
            entry.get("build", ""),
            entry.get("pet", 0),
        )
        if self.use_warp:
            WarpKartVecEnv, _, _ = warp_backend.load_warp_components()
            return WarpKartVecEnv(
                str(base_train.CLIENT / track_file),
                self.envs_per_slot,
                seed=seed,
                mode="train",
                repeat=self.args.repeat,
                max_steps=self.args.episode_steps,
                official_prob=self.args.official,
                laps=laps,
                gauge_reward=float(gauge_reward),
                flying_start=bool(self.args.flying_start),
                wall_penalty=float(self.args.wall_penalty),
                start_section=-1,
                kart=int(entry["kart"]),
                kart_build=race_options.build_of(race_setting),
                flying_pet=race_options.pet_of(race_setting),
                finish_aware=True,
                finish_drift_guard=False,
                wall_speed_penalty=float(self.args.wall_speed_penalty),
                race_booster=bool(race_options.booster(race_setting[0])),
                race_speed=int(race_options.speed(*race_setting)),
                race_version=str(race_setting[1]),
                virtual_wall_file=str(vwall) if vwall else "",
                dual_boost="keys",
                min_repress_ticks=int(self.spec.min_repress_ticks),
                pro_obs=True,
                foundation_obs=True,
                time_penalty=float(self.args.time_penalty),
                kinetic_shaping=float(self.args.kinetic_shaping),
                nitro_shaping=float(self.args.nitro_shaping),
                shaping_gamma=0.9992,
                parity="fast",
                device=self.device,
                assets=assets,
            )
        ns_copy = argparse.Namespace(**vars(self.args))
        ns_copy.gauge_reward = float(gauge_reward)
        return train_unified._make_node_env(
            entry, self.envs_per_slot, seed, "train", ns_copy, self.spec, use_native_obs=True
        )

    def _activate_prepared(
        self,
        prepared: list[tuple[dict[str, Any], str, Any]],
        seed_offset: int,
        gauge_reward: float | None = None,
    ) -> None:
        self._release_slots()
        g_rew = float(self.args.gauge_reward if gauge_reward is None else gauge_reward)
        new_keys = {ckey for _, ckey, _ in prepared if ckey}
        self.slots = []
        total = 0
        veh_parts: list[torch.Tensor] = []
        pres_parts: list[torch.Tensor] = []

        for idx, (entry, ckey, assets) in enumerate(prepared):
            seed = int(self.args.seed) * 10007 + seed_offset * 131 + idx * 29
            env = self._build_one_slot(entry, assets, seed, g_rew)
            self.slots.append({"entry": entry, "env": env, "size": env.total, "cache_key": ckey})
            total += env.total
            sim_obj = getattr(env, "sim", None)
            tuning_obj = getattr(sim_obj, "tuning", None) if sim_obj is not None else None
            if tuning_obj is not None:
                v84 = extract_veh_phys_84(tuning_obj).to(self.device).unsqueeze(0).expand(env.total, FOUNDATION_VEH_DIM)
                veh_parts.append(v84)
                pres_parts.append(torch.ones((env.total,), dtype=torch.bool, device=self.device))
            else:
                veh_parts.append(torch.zeros((env.total, FOUNDATION_VEH_DIM), dtype=torch.float32, device=self.device))
                pres_parts.append(torch.zeros((env.total,), dtype=torch.bool, device=self.device))

        self.active_cache_keys = new_keys
        self.total = total
        self.obs_dim = self.slots[0]["env"].obs_dim
        self.veh_phys = torch.cat(veh_parts, dim=0)
        self.veh_present = torch.cat(pres_parts, dim=0)
        if self.use_warp:
            prune_warp_asset_cache(self.active_cache_keys, max_mb=float(self.args.asset_cache_max_mb))

    def rotate(self, gauge_reward: float) -> None:
        self.rotation += 1
        if self._next_batch_future is not None:
            prepared = self._next_batch_future.result()
            self._next_batch_future = None
        else:
            prepared = self._prepare_batch_sync(self.sampler.sample_batch(self.active_slots))
        self._activate_prepared(prepared, seed_offset=self.rotation, gauge_reward=gauge_reward)
        self._schedule_next_prefetch()

    def reset_all(self) -> torch.Tensor:
        obs_list = []
        for slot in self.slots:
            env = slot["env"]
            if self.use_warp:
                env.rl.stat_ep_count.zero_()
                env.rl.stat_outcomes.zero_()
                env.rl.stat_ep_m_sum.zero_()
                env.rl.stat_ep_s_sum.zero_()
                o = env.reset_gpu(force_mode=1)
            else:
                o = torch.from_numpy(env.reset()).to(self.device)
            obs_list.append(o)
        return torch.cat(obs_list, dim=0)

    def zero_round_stats(self) -> None:
        if not self.use_warp:
            return
        for slot in self.slots:
            rl = slot["env"].rl
            rl.stat_ep_count.zero_()
            rl.stat_outcomes.zero_()
            rl.stat_ep_m_sum.zero_()
            rl.stat_ep_s_sum.zero_()

    def collect_warp_round_stats(self) -> tuple[int, list[int], float, float]:
        if not self.use_warp:
            return 0, [0] * 6, 0.0, 0.0
        total_ep = 0
        outcomes = [0] * 6
        m_sum = 0.0
        s_sum = 0.0
        for slot in self.slots:
            rl = slot["env"].rl
            cnt = int(rl.stat_ep_count.numpy()[0])
            outs = rl.stat_outcomes.numpy()
            total_ep += cnt
            for i in range(min(6, len(outs))):
                outcomes[i] += int(outs[i])
            m_sum += float(rl.stat_ep_m_sum.numpy()[0])
            s_sum += float(rl.stat_ep_s_sum.numpy()[0])
        return total_ep, outcomes, m_sum, s_sum

    def step_all(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        nxt_parts, rew_parts, done_parts, final_parts = [], [], [], []
        ep_summaries: list[dict] = []
        offset = 0
        for slot in self.slots:
            n = slot["size"]
            act_slice = actions[offset : offset + n]
            offset += n
            env = slot["env"]
            if self.use_warp:
                nxt_obs, final_obs, rew, done = env.step_gpu(act_slice)
                nxt_parts.append(nxt_obs)
                rew_parts.append(rew)
                done_parts.append(done.to(torch.int64))
                final_parts.append(final_obs)
            else:
                from action_space import encode_actions

                enc = encode_actions(act_slice.detach().cpu().numpy())
                nxt_np, final_np, tail = env.step(enc)
                nxt_parts.append(torch.from_numpy(nxt_np).to(self.device))
                final_parts.append(torch.from_numpy(final_np).to(self.device))
                rew_parts.append(torch.from_numpy(tail[:, 0].copy()).to(self.device))
                done_parts.append(torch.from_numpy(tail[:, 1].astype(np.int64)).to(self.device))
                for i in range(n):
                    if tail[i, 1] != 0:
                        ep_summaries.append({
                            "outcome": int(tail[i, 2]),
                            "progress": float(tail[i, 3]),
                            "steps": float(tail[i, 4]),
                        })
        return (
            torch.cat(nxt_parts, dim=0),
            torch.cat(rew_parts, dim=0),
            torch.cat(done_parts, dim=0),
            torch.cat(final_parts, dim=0),
            ep_summaries,
        )

    def _release_slots(self) -> None:
        for slot in self.slots:
            try:
                slot["env"].close()
            except Exception:
                pass
        self.slots = []
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def close(self) -> None:
        if self._next_batch_future is not None:
            self._next_batch_future.cancel()
            self._next_batch_future = None
        self._prefetch_executor.shutdown(wait=False, cancel_futures=True)
        self._release_slots()


class NonBlockingHfBackupSpawner:
    """Non-blocking OS-subprocess single-file Hugging Face Hub backup uploader (every 30 minutes)."""

    def __init__(self, repo_id: str, filename_in_repo: str, interval_sec: float = 1800.0) -> None:
        self.repo_id = str(repo_id or "").strip()
        self.filename_in_repo = str(filename_in_repo or "kartsim_xun_speed_foundation.pt").strip()
        self.interval_sec = max(60.0, float(interval_sec))
        self.last_trigger_ts = time.time()
        self._active_proc: subprocess.Popen | None = None
        self._staging_file: Path | None = None

    def enabled(self) -> bool:
        return bool(self.repo_id)

    def _reap(self) -> bool:
        if self._active_proc is None:
            return True
        rc = self._active_proc.poll()
        if rc is None:
            return False
        if self._staging_file is not None:
            self._staging_file.unlink(missing_ok=True)
            self._staging_file = None
        self._active_proc = None
        return True

    def maybe_backup(self, ckpt_path: Path, round_num: int, steps: int, force: bool = False) -> bool:
        if not self.enabled() or not ckpt_path.is_file():
            return False
        now = time.time()
        if not force and (now - self.last_trigger_ts) < self.interval_sec:
            return False
        if not self._reap():
            if not force:
                return False
            # Only wait if `force=True` at final trainer shutdown
            self._active_proc.wait(timeout=300)
            self._reap()

        fd, tmp_name = tempfile.mkstemp(prefix="hf_stage_", suffix=".pt")
        os.close(fd)
        stage_path = Path(tmp_name)
        shutil.copy2(ckpt_path, stage_path)
        self._staging_file = stage_path
        self.last_trigger_ts = now

        uploader_code = (
            "import os, sys\n"
            "from pathlib import Path\n"
            "from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi\n"
            "repo_id, dst_name, src_path, r_num, steps_s = sys.argv[1:6]\n"
            "api = HfApi()\n"
            "api.create_repo(repo_id=repo_id, repo_type='model', private=True, exist_ok=True)\n"
            "info = api.repo_info(repo_id=repo_id, repo_type='model')\n"
            "ops = [CommitOperationAdd(path_in_repo=dst_name, path_or_fileobj=src_path)]\n"
            "for sib in (info.siblings or []):\n"
            "    fn = sib.rfilename\n"
            "    if fn != dst_name and fn != '.gitattributes':\n"
            "        ops.append(CommitOperationDelete(path_in_repo=fn))\n"
            "api.create_commit(repo_id=repo_id, repo_type='model', operations=ops,\n"
            "    commit_message=f'Update single foundation checkpoint (round {r_num}, steps {steps_s})')\n"
            "print(f'[HF-BACKUP] Replaced {repo_id}/{dst_name} (round={r_num}, steps={steps_s})', flush=True)\n"
        )
        self._active_proc = subprocess.Popen(
            [sys.executable, "-c", uploader_code, self.repo_id, self.filename_in_repo, str(stage_path), str(round_num), str(steps)],
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        if force:
            self._active_proc.wait(timeout=600)
            self._reap()
        return True


def _hardlink_or_copy_atomic(src: Path, dst: Path) -> None:
    """Atomically materialize an independent-inode copy `dst` from checkpoint `src` via kernel sendfile + rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _apply_eval_summary_and_update_best(
    *,
    eval_round: int,
    eval_steps: int,
    eval_hours: float,
    per_target: list[dict[str, Any]],
    quadrant_counts: dict[str, int],
    state: dict[str, Any],
    weight_dir: Path,
    metrics_path: Path,
    manifest_base: dict[str, Any],
    save_best_fn: Any,
    async_tag: str = "",
) -> tuple[str, str, str, str, bool]:
    """Format 8-target Node V8 results, elect & persist `best.pt` if improved, and append `metrics.jsonl`."""
    lines: list[str] = []
    for r in per_target:
        lines.append(
            f"  VAL [{r['quadrant']}] {r['track']} k{r['kart']} "
            f"build={r['build'] or 'stock'} pet={r['pet']} -> {r['outcome']} {r['seconds']:.2f}s ({r['progress']:.0f}m)"
        )
    finished_list = [r for r in per_target if r["outcome"] == "finished"]
    v_fin_rate = len(finished_list) / max(1, len(per_target))
    v_mean_m = float(np.mean([r["progress"] for r in per_target])) if per_target else 0.0
    v_mean_s = (
        float(np.mean([r["seconds"] for r in finished_list]))
        if finished_list
        else (float(np.mean([r["seconds"] for r in per_target])) if per_target else 0.0)
    )
    val_fin_txt = f"{v_fin_rate:.3f}"
    val_s_txt = f"{v_mean_s:.2f}"
    val_m_txt = f"{v_mean_m:.0f}"

    prev_best_fr = float(state.get("best_finish_rate", 0.0) or 0.0)
    prev_best_s = state.get("best")
    is_better = (
        (v_fin_rate > prev_best_fr)
        or (v_fin_rate > 0 and math.isclose(v_fin_rate, prev_best_fr) and (prev_best_s is None or v_mean_s < prev_best_s))
        or (prev_best_fr == 0.0 and v_mean_m > float(state.get("farthest_m", 0.0)))
    )
    if v_mean_m > float(state.get("farthest_m", 0.0)):
        state["farthest_m"] = round(v_mean_m, 1)
    if is_better:
        state["best_finish_rate"] = round(v_fin_rate, 4)
        if finished_list:
            state["best"] = round(v_mean_s, 3)
        save_best_fn()

    tag_suffix = f" {async_tag}" if async_tag else ""
    lines.append(
        f"VAL_SUMMARY round={eval_round} hours={eval_hours:.2f} finish_rate={len(finished_list)}/{len(per_target)} "
        f"mean_s={v_mean_s:.2f}s mean_m={v_mean_m:.0f}m | best_fr={state['best_finish_rate']} best_s={state['best']}{tag_suffix}"
    )
    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps({
            "round": eval_round,
            "steps": eval_steps,
            "hours": round(eval_hours, 4),
            "valFinishRate": round(v_fin_rate, 4),
            "valMeanSeconds": round(v_mean_s, 3),
            "valMeanProgress": round(v_mean_m, 1),
            "bestSeconds": state["best"],
            "quadrantCounts": dict(quadrant_counts),
            "targets": per_target,
        }, ensure_ascii=False) + "\n")

    model_store.write_manifest(weight_dir, {
        **manifest_base,
        "rounds": state["rounds"],
        "steps": state["steps"],
        "bestSeconds": state["best"],
        "bestFinishRate": state.get("best_finish_rate", 0.0),
        "farthestM": round(float(state.get("farthest_m", 0.0)), 1),
        "quadrantCounts": dict(quadrant_counts),
    })
    return "\n".join(lines), val_fin_txt, val_s_txt, val_m_txt, is_better


def _run_async_eval_shard_worker(job_json_path: str) -> int:
    """Isolated CPU-only (`CUDA_VISIBLE_DEVICES=''`), `SCHED_IDLE` low-priority background benchmark worker."""
    job = json.loads(Path(job_json_path).read_text("utf-8"))
    nice_inc = int(job.get("nice", 15))
    cpu_threads = max(1, int(job.get("cpu_threads", 2)))

    # 1) Drop OS CPU scheduling priority to Linux SCHED_IDLE + positive nice so GPU dispatch never stalls
    if hasattr(os, "SCHED_IDLE") and hasattr(os, "sched_setscheduler"):
        try:
            os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
        except OSError:
            pass
    if hasattr(os, "nice") and nice_inc > 0:
        try:
            os.nice(nice_inc)
        except OSError:
            pass

    # 2) Strictly cap PyTorch intra/inter-op CPU threads
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ckpt_path = Path(job["ckpt_path"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(job["arch"])
    heads = [int(x) for x in job["heads"]]
    spec = model_registry.get_backbone(arch)
    cpu_dev = torch.device("cpu")
    policy = model_registry.build_policy(arch, heads=heads).to(cpu_dev)
    policy.load_state_dict(ckpt["policy"], strict=True)
    policy.obs_schema = OBS_SCHEMA_NATIVE
    policy.eval()

    eval_ns = argparse.Namespace(**job["eval_args"])
    eval_ns.window = int(job.get("window", FOUNDATION_WINDOW))
    eval_ns.obs_mode = "native"

    t0 = time.time()
    shard_results: list[dict[str, Any]] = []
    for item in job["indexed_targets"]:
        idx = int(item["index"])
        tgt = item["target"]
        out_t, sec_t, prog_t, _ = train_unified._eval_one_target(policy, spec, tgt, cpu_dev, eval_ns)
        shard_results.append({
            "index": idx,
            "result": {
                "quadrant": tgt["quadrant"],
                "track": tgt["track"],
                "kart": tgt["kart"],
                "build": tgt["build"],
                "pet": tgt["pet"],
                "outcome": out_t,
                "seconds": round(float(sec_t), 3),
                "progress": round(float(prog_t), 1),
            },
        })

    out_path = Path(job["out_path"])
    tmp_out = out_path.with_suffix(".tmp")
    tmp_out.write_text(
        json.dumps({"ok": True, "elapsedSec": round(time.time() - t0, 2), "items": shard_results}, ensure_ascii=False),
        "utf-8",
    )
    tmp_out.replace(out_path)
    return 0


class AsyncCpuBenchmarkRunner:
    """Runs 25-round 8-target Node V8 benchmarks asynchronously on idle CPU cores (`0 MiB` VRAM, `0.0ms` GPU block)."""

    def __init__(self, out_dir: Path, shards: int = 0, cpu_threads: int = 3, nice_inc: int = 15) -> None:
        self.out_dir = out_dir
        total_cpus = max(1, int(os.cpu_count() or 2))
        if shards <= 0:
            self.shards = 2 if total_cpus >= 8 else 1
        else:
            self.shards = max(1, shards)
        # Never allow total worker threads across shards to exceed half of host vCPUs (at least 1 on 2-core VMs)
        max_budget = max(1, total_cpus // 2)
        self.cpu_threads = max(1, min(int(cpu_threads), max(1, max_budget // self.shards)))
        self.nice_inc = max(0, int(nice_inc))
        self._active: dict[str, Any] | None = None

    def is_running(self) -> bool:
        return self._active is not None

    def _cleanup_files(self, job_state: dict[str, Any]) -> None:
        for p in job_state.get("temp_files", []):
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass

    def cancel(self) -> None:
        if self._active is None:
            return
        for proc in self._active.get("procs", []):
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._cleanup_files(self._active)
        self._active = None

    def poll_and_harvest(
        self,
        *,
        state: dict[str, Any],
        weight_dir: Path,
        metrics_path: Path,
        manifest_base: dict[str, Any],
        wait: bool = False,
        timeout_sec: float = 900.0,
    ) -> str:
        """Harvest finished async CPU benchmark if ready; returns log block (empty string if none ready)."""
        if self._active is None:
            return ""
        procs: list[subprocess.Popen] = self._active["procs"]
        if not wait:
            if any(p.poll() is None for p in procs):
                return ""
        else:
            deadline = time.time() + timeout_sec
            for p in procs:
                rem = max(1.0, deadline - time.time())
                try:
                    p.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    p.kill()

        job_state = self._active
        self._active = None
        eval_round = int(job_state["eval_round"])
        snap_ckpt = Path(job_state["snap_ckpt"])

        try:
            bad_rc = [p.returncode for p in procs if p.returncode != 0]
            if bad_rc:
                return f"[ASYNC-EVAL WARN] round={eval_round} background CPU worker exited with rc={bad_rc}"

            indexed_out: list[tuple[int, dict[str, Any]]] = []
            for out_f in job_state["out_files"]:
                op = Path(out_f)
                if not op.is_file():
                    return f"[ASYNC-EVAL WARN] round={eval_round} missing shard output {op.name}"
                payload = json.loads(op.read_text("utf-8"))
                for item in payload.get("items", []):
                    indexed_out.append((int(item["index"]), item["result"]))

            indexed_out.sort(key=lambda pair: pair[0])
            per_target = [pair[1] for pair in indexed_out]
            wall_s = time.time() - float(job_state["t0"])

            def _promote_snapshot_to_best() -> None:
                if snap_ckpt.is_file():
                    _hardlink_or_copy_atomic(snap_ckpt, weight_dir / "best.pt")

            block, _, _, _, _ = _apply_eval_summary_and_update_best(
                eval_round=eval_round,
                eval_steps=int(job_state["eval_steps"]),
                eval_hours=float(job_state["eval_hours"]),
                per_target=per_target,
                quadrant_counts=job_state["quadrant_counts"],
                state=state,
                weight_dir=weight_dir,
                metrics_path=metrics_path,
                manifest_base=manifest_base,
                save_best_fn=_promote_snapshot_to_best,
                async_tag=f"[async-cpu {wall_s:.1f}s, 0ms GPU block]",
            )
            return block
        finally:
            self._cleanup_files(job_state)

    def submit(
        self,
        *,
        last_ckpt_path: Path,
        eval_round: int,
        eval_steps: int,
        eval_hours: float,
        arch: str,
        heads: list[int],
        val_suite: list[dict[str, Any]],
        eval_args: argparse.Namespace,
        quadrant_counts: dict[str, int],
    ) -> str:
        """Snapshot `last.pt` via O(1) hardlink and spawn `CUDA_VISIBLE_DEVICES=''` `SCHED_IDLE` CPU workers."""
        snap_ckpt = self.out_dir / f".async_eval_r{eval_round}.pt"
        _hardlink_or_copy_atomic(last_ckpt_path, snap_ckpt)

        eff_shards = min(self.shards, max(1, len(val_suite)))
        eval_args_dict = {
            k: v for k, v in vars(eval_args).items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
        temp_files: list[Path] = [snap_ckpt]
        out_files: list[Path] = []
        procs: list[subprocess.Popen] = []

        worker_env = dict(os.environ)
        worker_env["CUDA_VISIBLE_DEVICES"] = ""
        worker_env["OMP_NUM_THREADS"] = str(self.cpu_threads)
        worker_env["MKL_NUM_THREADS"] = str(self.cpu_threads)
        worker_env["OPENBLAS_NUM_THREADS"] = str(self.cpu_threads)
        worker_env["NUMEXPR_NUM_THREADS"] = str(self.cpu_threads)
        worker_env["TORCH_NUM_THREADS"] = str(self.cpu_threads)
        worker_env["PYTHONUNBUFFERED"] = "1"

        for s_idx in range(eff_shards):
            shard_items = [
                {"index": i, "target": val_suite[i]}
                for i in range(s_idx, len(val_suite), eff_shards)
            ]
            job_f = self.out_dir / f".async_eval_r{eval_round}_s{s_idx}_job.json"
            out_f = self.out_dir / f".async_eval_r{eval_round}_s{s_idx}_out.json"
            out_f.unlink(missing_ok=True)
            job_f.write_text(
                json.dumps({
                    "ckpt_path": str(snap_ckpt),
                    "out_path": str(out_f),
                    "arch": arch,
                    "heads": list(heads),
                    "window": int(getattr(eval_args, "window", FOUNDATION_WINDOW)),
                    "eval_args": eval_args_dict,
                    "indexed_targets": shard_items,
                    "cpu_threads": self.cpu_threads,
                    "nice": self.nice_inc,
                }, ensure_ascii=False),
                "utf-8",
            )
            temp_files.extend([job_f, out_f])
            out_files.append(out_f)
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--run-async-eval-worker", str(job_f)],
                env=worker_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(proc)

        self._active = {
            "eval_round": eval_round,
            "eval_steps": eval_steps,
            "eval_hours": eval_hours,
            "quadrant_counts": dict(quadrant_counts),
            "snap_ckpt": snap_ckpt,
            "out_files": out_files,
            "temp_files": temp_files,
            "procs": procs,
            "t0": time.time(),
        }
        return (
            f"[ASYNC-EVAL] Spawned round={eval_round} 8-target Node V8 CPU benchmark "
            f"(shards={eff_shards} x threads={self.cpu_threads}, SCHED_IDLE nice=+{self.nice_inc}, 0 MiB VRAM, 0.0ms GPU block)"
        )


def verify_gpu_vram_requirement(device: torch.device, min_vram_gb: float, smoke_test: bool) -> dict[str, Any]:
    if smoke_test:
        if device.type == "cuda" and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device)
            gib = props.total_memory / (1024 ** 3)
            return {"gpu_name": props.name, "total_gib": round(gib, 2), "total_gb_decimal": round(props.total_memory / 1e9, 2)}
        return {"gpu_name": "CPU (smoke-test)", "total_gib": 0.0, "total_gb_decimal": 0.0}

    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit(
            f"[FATAL] 当前未检测到 CUDA GPU（要求 >= 80GB 显存显卡，min_vram_gib={min_vram_gb}）。严格遵守规则：未抢到 >=80G 显卡绝不开始训练！"
        )
    props = torch.cuda.get_device_properties(device)
    total_gib = props.total_memory / (1024 ** 3)
    total_gb_dec = props.total_memory / 1e9
    if total_gib < float(min_vram_gb):
        raise SystemExit(
            f"[FATAL] 当前显卡 {props.name} 显存仅为 {total_gib:.2f} GiB ({total_gb_dec:.1f} GB)，低于 >=80GB 规格门槛（{min_vram_gb:.1f} GiB）！拒绝降级训练！"
        )
    return {"gpu_name": props.name, "total_gib": round(total_gib, 2), "total_gb_decimal": round(total_gb_dec, 2)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="xun_speed_foundation_v1", help="Foundation model directory name under models/")
    ap.add_argument("--arch", choices=("foundation_xl", "foundation_base"), default="foundation_xl")
    ap.add_argument("--hours", type=float, default=24.0, help="Target training duration in hours (0 = unlimited)")
    ap.add_argument("--max-rounds", type=int, default=0, help="Optional hard cap on PPO rounds (0 = unlimited)")
    ap.add_argument("--active-slots", type=int, default=42, help="Concurrent WarpKartVecEnv slots resident in 80GB+ VRAM")
    ap.add_argument("--total-envs", type=int, default=5376, help="Total parallel GPU environments across active slots")
    ap.add_argument("--rollout", type=int, default=128, help="Decision steps per rollout round")
    ap.add_argument("--window", type=int, default=FOUNDATION_WINDOW, help="Temporal history window frames (Foundation standard = 32)")
    ap.add_argument("--repeat", type=int, default=2, help="Physics frames per decision (2 = 31.25 Hz standard)")
    ap.add_argument("--episode-steps", type=int, default=1100, help="Max steps per training episode before truncation bootstrap")
    ap.add_argument("--rotate-every", type=int, default=4, help="Rotate all active track/kart/build/pet slots every N rounds")
    ap.add_argument("--save-every", type=int, default=5, help="Atomically persist last.pt every N rounds")
    ap.add_argument("--eval-every", type=int, default=25, help="Run fixed 8-target Node V8 authoritative benchmark every N rounds")
    ap.add_argument("--async-eval", action="store_true", default=True, help="Run Node V8 benchmark in SCHED_IDLE CPU subprocesses with 0ms GPU block (default)")
    ap.add_argument("--sync-eval", dest="async_eval", action="store_false", help="Run Node V8 benchmark synchronously on main process")
    ap.add_argument("--eval-shards", type=int, default=0, help="Parallel CPU benchmark subprocesses (0 = auto: 2 on >=8 vCPUs else 1)")
    ap.add_argument("--eval-cpu-threads", type=int, default=3, help="Max PyTorch CPU threads per async eval shard")
    ap.add_argument("--eval-nice", type=int, default=15, help="OS nice increment (+ SCHED_IDLE) for async CPU eval workers")
    ap.add_argument("--run-async-eval-worker", default="", help=argparse.SUPPRESS)
    ap.add_argument("--lr", type=float, default=2.5e-4, help="Initial AdamW learning rate")
    ap.add_argument("--min-lr", type=float, default=3.0e-5, help="Lower bound for KL-adaptive learning rate")
    ap.add_argument("--max-lr", type=float, default=5.0e-4, help="Initial cosine upper ceiling for KL-adaptive learning rate")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--microbatch", type=int, default=4096, help="Activation microbatch chunk inside each minibatch")
    ap.add_argument("--amp-bf16", action="store_true", default=True, help="Enable native Ampere/Hopper BF16 Tensor Core autocast (FP32 heads/weights)")
    ap.add_argument("--no-amp-bf16", dest="amp_bf16", action="store_false")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--desired-kl", type=float, default=0.015, help="Target PPO KL divergence for bidirectional adaptive LR (0 = disable)")
    ap.add_argument("--max-kl", type=float, default=0.03)
    ap.add_argument("--official", type=float, default=0.30, help="Fraction of resets from official start grid vs mid-track sections")
    ap.add_argument("--flying-start", action="store_true", default=True)
    ap.add_argument("--no-flying-start", dest="flying_start", action="store_false")
    ap.add_argument("--gauge-reward", type=float, default=40.0, help="Stage-1 drift gauge shaping reward (anneals to 0 in Stage 2)")
    ap.add_argument("--stage1-rounds", type=int, default=180, help="Rounds in Stage-1 representation & drift warm-start before Stage-2 pure speed")
    ap.add_argument("--wall-penalty", type=float, default=0.4)
    ap.add_argument("--wall-speed-penalty", type=float, default=0.0)
    ap.add_argument("--time-penalty", type=float, default=6.0)
    ap.add_argument("--kinetic-shaping", type=float, default=0.35)
    ap.add_argument("--nitro-shaping", type=float, default=14.0)
    ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
    ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
    ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
    ap.add_argument("--min-vram-gb", type=float, default=75.0, help="Minimum required physical GPU GiB (~79.1+ GiB on 80GB A100/H100)")
    ap.add_argument("--asset-cache-max-mb", type=float, default=1500.0, help="LRU cap on .cache/warp-assets disk usage")
    ap.add_argument("--resume", default="auto", help="Resume checkpoint path, 'auto' for models/<name>/last.pt, or 'none'")
    ap.add_argument("--init", default="", help="Optional initial weights .pt path")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--hf-repo", default="", help="Optional Hugging Face private repo id for non-blocking 30m single-file backup")
    ap.add_argument("--hf-filename", default="kartsim_xun_speed_foundation.pt")
    ap.add_argument("--hf-interval-sec", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--workers", type=int, default=2, help="Node worker count when running CPU smoke-test")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
    ap.add_argument("--dry-run", action="store_true", help="Discover universe, audit all 4 quadrants, print JSON summary, and exit")
    ap.add_argument("--smoke-test", action="store_true", help="Allow local small-batch verification test without 80GB GPU")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.run_async_eval_worker:
        return _run_async_eval_shard_worker(args.run_async_eval_worker)
    universe = discover_xun_speed_universe()
    sampler = XunSpeedFoundationSampler(
        universe,
        seed=args.seed,
        mode=args.mode,
        speed_version=args.speed_version,
        speed_tier=args.speed_tier,
    )
    val_suite = build_fixed_validation_suite(universe)

    if args.dry_run:
        preview_batch = sampler.sample_batch(args.active_slots)
        q_dist: dict[str, int] = {}
        for item in preview_batch:
            q_dist[item["quadrant"]] = q_dist.get(item["quadrant"], 0) + 1
        summary = {
            "name": args.name,
            "arch": args.arch,
            "minVramGiB": args.min_vram_gb,
            "speedTracksCount": len(universe["speed_tracks"]),
            "xunSpeedKartsCount": len(universe["xun_speed_karts"]),
            "flyingPetsCount": len(universe["flying_pets"]),
            "flyingPetsIncludingNone": len(universe["flying_pets"]) + 1,
            "uniqueFlyingPetPhysicsSignatures": universe["pet_signatures_count"] + 1,
            "activeSlots": args.active_slots,
            "totalEnvs": args.total_envs,
            "rollout": args.rollout,
            "decisionsPerRound": (args.total_envs // args.active_slots) * args.active_slots * args.rollout,
            "batchQuadrantBreakdown": q_dist,
            "sampleBatchFirst8": [
                {
                    "quadrant": e["quadrant"],
                    "track": e["track"],
                    "kart": e["kart"],
                    "kartName": e["kartName"],
                    "build": e["build"] or "(stock/无改装)",
                    "pet": e["pet"],
                    "petName": e["petName"],
                }
                for e in preview_batch[:8]
            ],
            "validationSuite": [
                {
                    "quadrant": e["quadrant"],
                    "track": e["track"],
                    "kart": e["kart"],
                    "build": e["build"] or "(stock/无改装)",
                    "pet": e["pet"],
                }
                for e in val_suite
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    gpu_info = verify_gpu_vram_requirement(device, args.min_vram_gb, smoke_test=args.smoke_test)
    if device.type == "cuda":
        # Enable Ampere / Hopper TF32 Tensor Cores identically across rollout & PPO update (keeps epoch-0 ratio == 1.0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.set_num_threads(4)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed) % (2**32 - 1))

    name = model_store.safe_name(args.name)
    meta_hint = {"train_mode": "base", "arch": args.arch}
    weight_dir = model_store.resolve_model_dir(name, meta_hint, models_dir=args.models_dir or None, create=True)
    out_dir = model_store.output_dir(name, meta_hint, models_dir=args.models_dir or None, create=True)
    (out_dir / "records").mkdir(parents=True, exist_ok=True)

    spec = model_registry.get_backbone(args.arch)
    heads = [4, *HEADS[1:]]
    policy = model_registry.build_policy(args.arch, heads=heads).to(device)
    policy.obs_schema = OBS_SCHEMA_NATIVE

    resume_path: Path | None = None
    if args.resume and args.resume.lower() not in ("none", "0", "false"):
        if args.resume.lower() in ("auto", "last"):
            cand = weight_dir / "last.pt"
            if cand.is_file():
                resume_path = cand
        else:
            p = Path(args.resume)
            if not p.is_file():
                raise FileNotFoundError(f"找不到续训检查点：{p}")
            resume_path = p

    resumed_state: dict[str, Any] | None = None
    if resume_path is not None:
        r_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(r_ckpt["policy"], strict=True)
        optim = torch.optim.AdamW(
            policy.build_optimizer_param_groups(args.lr, weight_decay=1e-4),
            lr=args.lr,
            eps=1e-5,
        )
        if isinstance(r_ckpt.get("optim"), dict):
            try:
                optim.load_state_dict(r_ckpt["optim"])
            except Exception:
                pass
        resumed_state = r_ckpt.get("state") if isinstance(r_ckpt.get("state"), dict) else None
    else:
        if args.init:
            init_ckpt = torch.load(Path(args.init), map_location="cpu", weights_only=False)
            policy.load_state_dict(init_ckpt["policy"], strict=True)
        if not bool(policy.veh_normalizer.fitted.item()):
            calib_cache = out_dir / "xun_veh_phys_calib_84d.pt"
            if args.smoke_test:
                # Fast 6-sample calibration in smoke test
                mini_u = {
                    **universe,
                    "xun_speed_karts": universe["xun_speed_karts"][:3],
                    "pet_sig_groups": universe["pet_sig_groups"][:2],
                }
                calibrate_full_xun_veh_normalizer(policy, mini_u, calib_cache, workers=2)
            else:
                calibrate_full_xun_veh_normalizer(policy, universe, calib_cache, workers=8)
            policy.to(device)
        optim = torch.optim.AdamW(
            policy.build_optimizer_param_groups(args.lr, weight_decay=1e-4),
            lr=args.lr,
            eps=1e-5,
        )

    if args.env_backend == "warp":
        use_warp = True
    elif args.env_backend == "node":
        use_warp = False
    else:
        use_warp = (device.type == "cuda") and warp_backend.warp_available()

    graceful_stop = False

    def _on_signal(signum, _frame):
        nonlocal graceful_stop
        print(f"\n[SIGNAL {signum}] Received stop signal, finishing current step and saving atomic checkpoint...", flush=True)
        graceful_stop = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def _curriculum_for_round(r_idx: int) -> tuple[float, float, float]:
        """Return `(gauge_reward, critic_stem_grad_scale, lr_ceiling)` for round `r_idx`."""
        s1 = max(1, int(args.stage1_rounds))
        if r_idx < s1:
            frac = r_idx / float(s1)
            # Smoothly decay gauge_reward in second half of Stage 1 -> 0 in Stage 2
            g_rew = float(args.gauge_reward) * (1.0 if frac < 0.5 else max(0.0, 1.0 - (frac - 0.5) * 2.0))
            stem_scale = 0.25
        else:
            g_rew = 0.0
            stem_scale = 0.10
        # Cosine upper-ceiling envelope over expected horizon (keeps late-stage KL-adaptive LR smooth)
        horizon = max(args.max_rounds if args.max_rounds > 0 else 2400, s1 + 100)
        prog = min(1.0, r_idx / float(horizon))
        late_cap = max(float(args.min_lr) * 3.0, min(float(args.max_lr), 1.5e-4))
        lr_ceiling = late_cap + 0.5 * (float(args.max_lr) - late_cap) * (1.0 + math.cos(math.pi * prog))
        return g_rew, stem_scale, lr_ceiling

    start_round = int((resumed_state or {}).get("rounds", 0))
    # Advance sampler deterministically on resume so track/kart deck continues without repeating early rounds
    for _ in range(start_round // max(1, int(args.rotate_every))):
        sampler.sample_batch(args.active_slots)

    init_gauge, init_stem, _ = _curriculum_for_round(start_round)
    policy.set_critic_stem_grad_scale(init_stem)

    pool = DynamicXunWarpPool(
        sampler=sampler,
        total_envs=args.total_envs,
        active_slots=args.active_slots,
        use_warp=use_warp,
        device=device,
        args=args,
        spec=spec,
    )

    cohort_summary = {
        "totalEntries": len(universe["speed_tracks"]) * len(universe["xun_speed_karts"]) * (len(universe["flying_pets"]) + 1) * 10,
        "tracksCount": len(universe["speed_tracks"]),
        "kartsCount": len(universe["xun_speed_karts"]),
        "buildsCount": 10,  # stock + 9 Xun tuning archetypes
        "petsCount": len(universe["flying_pets"]) + 1,  # 0 (no pet) + 126 flying pets
        "uniquePetPhysicsSignatures": universe["pet_signatures_count"] + 1,
        "quadrants": list(QUADRANT_NAMES),
    }
    first_entry = pool.slots[0]["entry"]
    manifest_base = {
        "name": name,
        "kind": "base",
        "arch": args.arch,
        "baseModel": None,
        "map": first_entry["track"],
        "kart": int(first_entry["kart"]),
        "build": str(first_entry.get("build") or ""),
        "pet": int(first_entry.get("pet") or 0),
        "cohortSummary": cohort_summary,
        "gpu": gpu_info,
        "modelDir": model_store.rel_display(weight_dir),
        "outputDir": model_store.rel_display(out_dir),
    }
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), "utf-8")
    (out_dir / "universe_summary.json").write_text(
        json.dumps(
            {
                "cohortSummary": cohort_summary,
                "gpu": gpu_info,
                "tracks": [r["track"] for r in universe["speed_tracks"]],
                "xunSpeedKarts": [{"id": k["id"], "name": k["name"]} for k in universe["xun_speed_karts"]],
                "validationSuite": val_suite,
            },
            indent=2,
            ensure_ascii=False,
        ),
        "utf-8",
    )
    model_store.write_manifest(weight_dir, manifest_base)

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    tee_handle = (out_dir / "log.txt").open("a", encoding="utf-8")
    sys.stdout = train_unified._TeeStream(orig_stdout, tee_handle)  # type: ignore[assignment]
    sys.stderr = train_unified._TeeStream(orig_stderr, tee_handle)  # type: ignore[assignment]

    B, T, D = pool.total, int(args.rollout), pool.obs_dim
    minibatch = max(32, min(int(args.minibatch), B * T))
    use_bf16 = bool(args.amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    hf_backup = NonBlockingHfBackupSpawner(args.hf_repo, args.hf_filename, args.hf_interval_sec)

    print(
        f"XUN_SPEED_FOUNDATION arch={args.arch} gpu='{gpu_info['gpu_name']}' vram={gpu_info['total_gib']}GiB "
        f"backend={'warp' if use_warp else 'node'} precision={'bf16_amp' if use_bf16 else 'fp32'} "
        f"speedTracks={len(universe['speed_tracks'])} xunSpeedKarts={len(universe['xun_speed_karts'])} "
        f"flyingPets=0+{len(universe['flying_pets'])} activeSlots={len(pool.slots)} envs={B} rollout={T} "
        f"obsDim={D} minibatch={minibatch} microbatch={min(int(args.microbatch), minibatch)} "
        f"modelDir={model_store.rel_display(weight_dir)}",
        flush=True,
    )

    csv_path = out_dir / "progress.csv"
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if new_csv:
        csv_writer.writerow([
            "round", "decisions", "hours", "fps", "episode_m_per_s", "episode_m", "finished_rate", "fell", "stalled",
            "entropy", "kl", "value_loss", "lr", "gauge_reward", "val_finish_rate", "val_mean_s", "val_mean_m", "best_score",
        ])
    metrics_path = out_dir / "metrics.jsonl"

    state: dict[str, Any] = {
        "steps": 0,
        "rounds": 0,
        "best": None,
        "best_finish_rate": 0.0,
        "farthest_m": 0.0,
        "ret_var": 1.0,
        "ret_count": 1e-4,
        "lr": float(args.lr),
        "reward_protocol": "legacy_scalar_pbrs",
    }
    if isinstance(resumed_state, dict):
        for k in ("steps", "rounds", "best", "best_finish_rate", "farthest_m", "ret_var", "ret_count", "lr"):
            if k in resumed_state:
                state[k] = resumed_state[k]
        print(f"RESUMED from {resume_path} at round={state['rounds']} steps={state['steps']} lr={float(state['lr']):.2e} best={state['best']}", flush=True)

    # Create initial `last.pt` & `best.pt` if absent so external backup monitors immediately see valid schema
    if not (weight_dir / "last.pt").is_file():
        train_unified._save_checkpoints(policy, optim, state, args, heads, args.arch, "base", "", None, weight_dir, "last")
    if not (weight_dir / "best.pt").is_file():
        shutil.copy2(weight_dir / "last.pt", weight_dir / "best.pt")

    started = time.time()
    deadline = started + float(args.hours) * 3600.0 if float(args.hours) > 0 else float("inf")

    win_frames = max(1, int(getattr(args, "window", FOUNDATION_WINDOW) or FOUNDATION_WINDOW))
    args.window = win_frames
    obs = pool.reset_all()
    f_hist = SingleFrameHistoryBuffer(B, window=win_frames, device=device)
    win, hvalid = f_hist.reset_all(obs)

    # Pre-allocate rollout tensors ONCE in GPU HBM to eliminate per-round allocation churn
    obs_buf = torch.zeros((T, B, D), dtype=torch.float32, device=device)
    act_buf = torch.zeros((T, B, 5), dtype=torch.int64, device=device)
    logp_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, B, 2), dtype=torch.float32, device=device)
    trunc_buf = torch.zeros((T, B, 2), dtype=torch.float32, device=device)

    def _stop_requested() -> bool:
        return graceful_stop or (weight_dir / "STOP").exists() or (out_dir / "STOP").exists()

    # Create a compatible eval args namespace for `_eval_one_target`
    eval_args = argparse.Namespace(**vars(args))
    eval_args.window = win_frames
    eval_args.obs_mode = "native"
    eval_args.steer_choices = 4
    eval_args.finish_drift_guard = False
    eval_args.start_section = -1

    microbatch = max(32, min(int(args.microbatch), minibatch))
    async_eval = AsyncCpuBenchmarkRunner(
        out_dir=out_dir,
        shards=int(getattr(args, "eval_shards", 0)),
        cpu_threads=int(getattr(args, "eval_cpu_threads", 3)),
        nice_inc=int(getattr(args, "eval_nice", 15)),
    )
    completed_cleanly = False

    try:
        while not _stop_requested() and time.time() < deadline:
            if args.max_rounds > 0 and state["rounds"] >= args.max_rounds:
                break
            round_t0 = time.time()
            cur_gauge, cur_stem, lr_ceiling = _curriculum_for_round(state["rounds"])
            cur_lr = min(max(float(state.get("lr", args.lr)), float(args.min_lr)), lr_ceiling)
            state["lr"] = cur_lr
            policy.set_critic_stem_grad_scale(cur_stem)
            for pg in optim.param_groups:
                pg["lr"] = cur_lr

            if state["rounds"] > start_round and state["rounds"] % max(1, int(args.rotate_every)) == 0:
                pool.rotate(gauge_reward=cur_gauge)
                obs = pool.reset_all()
                f_hist = SingleFrameHistoryBuffer(B, window=FOUNDATION_WINDOW, device=device)
                win, hvalid = f_hist.reset_all(obs)
            else:
                if use_warp:
                    for slot in pool.slots:
                        slot["env"].update_reward_weights(
                            cur_gauge,
                            float(args.time_penalty),
                            float(args.kinetic_shaping),
                            float(args.nitro_shaping),
                        )
                pool.zero_round_stats()

            f_hist.begin_rollout(T)
            trunc_buf.zero_()
            node_ep_m, node_ep_s, node_outcomes = [], [], [0] * 6

            policy.eval()
            for t in range(T):
                obs_buf[t].copy_(obs)
                win, hvalid = f_hist.record_step(t)
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    act, logp, val = policy.act(
                        obs,
                        win,
                        deterministic=False,
                        veh_phys=pool.veh_phys,
                        veh_present=pool.veh_present,
                        history_valid_frame=hvalid,
                    )
                act_buf[t].copy_(act)
                logp_buf[t].copy_(logp)
                val_buf[t].copy_(val)

                nxt_obs, rew, done, final_obs, summaries = pool.step_all(act)
                for s in summaries:
                    if 0 <= s["outcome"] < 6:
                        node_outcomes[s["outcome"]] += 1
                    node_ep_m.append(s["progress"])
                    node_ep_s.append(s["steps"] * args.repeat * base_train.TICK_S)

                rew_buf[t].copy_(rew)
                done_buf[t].copy_((done != 0).to(torch.float32))

                trunc_mask = done == 2
                if bool(trunc_mask.any()):
                    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        f_win, f_valid = f_hist.build_final_window(final_obs[trunc_mask], env_mask=trunc_mask)
                        bval = policy.value(
                            final_obs[trunc_mask],
                            f_win,
                            veh_phys=pool.veh_phys[trunc_mask],
                            veh_present=pool.veh_present[trunc_mask],
                            history_valid_frame=f_valid,
                        )
                        trunc_buf[t, trunc_mask] = bval

                obs = nxt_obs
                win, hvalid = f_hist.step(obs, done)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                last_val = policy.value(
                    obs,
                    win,
                    veh_phys=pool.veh_phys,
                    veh_present=pool.veh_present,
                    history_valid_frame=hvalid,
                )

            adv_s, ret_s = train_unified._compute_gae_single(
                rew_buf, done_buf, val_buf[..., 0], last_val[..., 0], trunc_buf[..., 0], 0.995, 0.95
            )
            adv_l, ret_l = train_unified._compute_gae_single(
                rew_buf, done_buf, val_buf[..., 1], last_val[..., 1], trunc_buf[..., 1], 0.9992, 0.98
            )
            adv = (adv_l - adv_l.mean()) / (adv_l.std() + 1e-8)
            ret = torch.stack([ret_s, ret_l], dim=-1)

            flat_obs = obs_buf.reshape(-1, D)
            flat_act = act_buf.reshape(-1, 5)
            flat_logp = logp_buf.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1, 2)
            N = flat_obs.shape[0]

            policy.critic.update_popart(flat_ret, optim=optim)
            flat_ret_target = policy.critic.normalize_target(flat_ret)

            policy.train()
            kls, v_losses, entropies = [], [], []
            stop_early = False
            for _ in range(int(args.epochs)):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, minibatch):
                    mb_idx = perm[start : start + minibatch]
                    mb_len = int(mb_idx.shape[0])
                    if mb_len == 0:
                        continue
                    while True:
                        try:
                            optim.zero_grad(set_to_none=True)
                            mb_kl = 0.0
                            mb_vl = 0.0
                            mb_ent = 0.0
                            for sub_s in range(0, mb_len, microbatch):
                                idx = mb_idx[sub_s : sub_s + microbatch]
                                w = float(idx.shape[0]) / float(mb_len)
                                env_idx = idx % B
                                mb_win, mb_hvalid = f_hist.gather_windows(idx)
                                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    new_logp, ent, val = policy.evaluate(
                                        flat_obs[idx],
                                        mb_win,
                                        flat_act[idx],
                                        veh_phys=pool.veh_phys[env_idx],
                                        veh_present=pool.veh_present[env_idx],
                                        history_valid_frame=mb_hvalid,
                                        return_normalized_value=True,
                                    )
                                log_ratio = (new_logp - flat_logp[idx]).clamp(-20.0, 20.0)
                                ratio = log_ratio.exp()
                                kl = ((ratio - 1.0) - log_ratio).mean()
                                mb_adv = flat_adv[idx]
                                pg_loss = -torch.min(ratio * mb_adv, ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * mb_adv).mean()
                                v_loss = (val - flat_ret_target[idx]).pow(2).mean()
                                ent_m = ent.mean()
                                loss = (pg_loss + 0.5 * v_loss - float(args.entropy) * ent_m) * w
                                loss.backward()
                                mb_kl += float(kl.item()) * w
                                mb_vl += float(v_loss.item()) * w
                                mb_ent += float(ent_m.item()) * w
                            break
                        except torch.OutOfMemoryError:
                            optim.zero_grad(set_to_none=True)
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            if microbatch <= 1024:
                                raise
                            new_mb = max(1024, (microbatch - 512) if microbatch > 2048 else (microbatch // 2))
                            print(f"[VRAM AUTO-TUNE] Adjusted microbatch {microbatch} -> {new_mb} to fit peak 80GB VRAM.", flush=True)
                            microbatch = new_mb

                    if float(args.max_kl) > 0 and mb_kl > float(args.max_kl) * 1.5:
                        optim.zero_grad(set_to_none=True)
                        stop_early = True
                        break
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optim.step()
                    kls.append(mb_kl)
                    v_losses.append(mb_vl)
                    entropies.append(mb_ent)
                if stop_early:
                    break

            state["steps"] += T * B
            state["rounds"] += 1
            round_s = max(1e-6, time.time() - round_t0)
            fps = (T * B) / round_s
            hours = (time.time() - started) / 3600.0

            if use_warp:
                ep_cnt, outcomes, ep_m_sum, ep_s_sum = pool.collect_warp_round_stats()
                episodes = max(1, ep_cnt)
                mean_ep_m = ep_m_sum / episodes if ep_cnt > 0 else 0.0
                speed_mps = ep_m_sum / max(ep_s_sum, 1e-6) if ep_cnt > 0 else 0.0
            else:
                ep_cnt = len(node_ep_m)
                outcomes = node_outcomes
                episodes = max(1, ep_cnt)
                mean_ep_m = float(np.mean(node_ep_m)) if node_ep_m else 0.0
                speed_mps = float(np.sum(node_ep_m) / max(np.sum(node_ep_s), 1e-6)) if node_ep_m else 0.0

            fin_rate = outcomes[1] / episodes if ep_cnt > 0 else 0.0
            fell_rate = outcomes[2] / episodes if ep_cnt > 0 else 0.0
            stall_rate = (outcomes[3] + outcomes[4]) / episodes if ep_cnt > 0 else 0.0
            avg_ent = float(np.mean(entropies)) if entropies else 0.0
            avg_kl = float(np.mean(kls)) if kls else 0.0
            avg_vl = float(np.mean(v_losses)) if v_losses else 0.0

            # Bidirectional KL-adaptive learning rate bounded by [min_lr, cosine lr_ceiling]
            desired_kl = float(args.desired_kl)
            next_lr = cur_lr
            if desired_kl > 0.0:
                if stop_early or avg_kl > desired_kl * 2.0:
                    next_lr = max(float(args.min_lr), cur_lr / 1.5)
                elif avg_kl > 0.0 and avg_kl < desired_kl * 0.5:
                    next_lr = min(lr_ceiling, cur_lr * 1.25)
                next_lr = min(max(next_lr, float(args.min_lr)), lr_ceiling)
            state["lr"] = next_lr

            vram_str = ""
            if device.type == "cuda":
                alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                vram_str = f" vramPeak={alloc_gb:.1f}GiB"

            line = (
                f"round {state['rounds']:4d} decisions={state['steps'] / 1e6:7.2f}M fps={fps:6.0f} "
                f"speed={speed_mps * 3.6:5.1f}km/h ep={mean_ep_m:5.0f}m fin={fin_rate:.2f} fell={fell_rate:.2f} "
                f"ent={avg_ent:.2f} kl={avg_kl:.4f} vl={avg_vl:.4f} lr={cur_lr:.2e} gauge={cur_gauge:.0f}{vram_str}"
            )

            # Periodic atomic save of `last.pt` + non-blocking 30m HF backup check
            is_last_round = args.max_rounds > 0 and state["rounds"] >= args.max_rounds
            do_save = (state["rounds"] % max(1, int(args.save_every)) == 0) or is_last_round
            do_eval = (not args.smoke_test) and ((state["rounds"] % max(1, int(args.eval_every)) == 0) or is_last_round)

            val_fin_txt = ""
            val_s_txt = ""
            val_m_txt = ""

            # Harvest any previously completed background CPU benchmark (0.05ms non-blocking check)
            harvested_block = async_eval.poll_and_harvest(
                state=state,
                weight_dir=weight_dir,
                metrics_path=metrics_path,
                manifest_base=manifest_base,
                wait=False,
            )
            if harvested_block:
                line += f"\n{harvested_block}"

            if do_save or do_eval:
                train_unified._save_checkpoints(
                    policy, optim, state, args, heads, args.arch, "base", "", None, weight_dir, "last"
                )
                model_store.write_manifest(weight_dir, {
                    **manifest_base,
                    "rounds": state["rounds"],
                    "steps": state["steps"],
                    "bestSeconds": state["best"],
                    "bestFinishRate": state.get("best_finish_rate", 0.0),
                    "farthestM": round(float(state.get("farthest_m", 0.0)), 1),
                    "quadrantCounts": dict(sampler.quadrant_counts),
                })

            if do_eval:
                if bool(getattr(args, "async_eval", True)) and not is_last_round:
                    if async_eval.is_running():
                        # Drain prior job if still finishing so benchmarks never stack up
                        prev_block = async_eval.poll_and_harvest(
                            state=state,
                            weight_dir=weight_dir,
                            metrics_path=metrics_path,
                            manifest_base=manifest_base,
                            wait=True,
                        )
                        if prev_block:
                            line += f"\n{prev_block}"
                    spawn_msg = async_eval.submit(
                        last_ckpt_path=weight_dir / "last.pt",
                        eval_round=state["rounds"],
                        eval_steps=state["steps"],
                        eval_hours=hours,
                        arch=args.arch,
                        heads=list(heads),
                        val_suite=val_suite,
                        eval_args=eval_args,
                        quadrant_counts=dict(sampler.quadrant_counts),
                    )
                    line += f"\n{spawn_msg}"
                else:
                    if async_eval.is_running():
                        prev_block = async_eval.poll_and_harvest(
                            state=state,
                            weight_dir=weight_dir,
                            metrics_path=metrics_path,
                            manifest_base=manifest_base,
                            wait=True,
                        )
                        if prev_block:
                            line += f"\n{prev_block}"
                    policy.eval()
                    per_target = []
                    for tgt in val_suite:
                        out_t, sec_t, prog_t, _ = train_unified._eval_one_target(policy, spec, tgt, device, eval_args)
                        per_target.append({
                            "quadrant": tgt["quadrant"],
                            "track": tgt["track"],
                            "kart": tgt["kart"],
                            "build": tgt["build"],
                            "pet": tgt["pet"],
                            "outcome": out_t,
                            "seconds": round(sec_t, 3),
                            "progress": round(prog_t, 1),
                        })

                    def _save_sync_best() -> None:
                        train_unified._save_checkpoints(
                            policy, optim, state, args, heads, args.arch, "base", "", None, weight_dir, "best"
                        )

                    sync_block, val_fin_txt, val_s_txt, val_m_txt, _ = _apply_eval_summary_and_update_best(
                        eval_round=state["rounds"],
                        eval_steps=state["steps"],
                        eval_hours=hours,
                        per_target=per_target,
                        quadrant_counts=dict(sampler.quadrant_counts),
                        state=state,
                        weight_dir=weight_dir,
                        metrics_path=metrics_path,
                        manifest_base=manifest_base,
                        save_best_fn=_save_sync_best,
                    )
                    line += f"\n{sync_block}"

            if (weight_dir / "last.pt").is_file():
                hf_backup.maybe_backup(weight_dir / "last.pt", state["rounds"], state["steps"], force=False)

            csv_writer.writerow([
                state["rounds"], state["steps"], f"{hours:.4f}", f"{fps:.0f}",
                f"{speed_mps:.2f}", f"{mean_ep_m:.0f}", f"{fin_rate:.3f}", f"{fell_rate:.3f}", f"{stall_rate:.3f}",
                f"{avg_ent:.3f}", f"{avg_kl:.4f}", f"{avg_vl:.4f}", f"{cur_lr:.2e}", f"{cur_gauge:.1f}",
                val_fin_txt, val_s_txt, val_m_txt, state["best"] or "",
            ])
            csv_file.flush()
            print(line, flush=True)
        completed_cleanly = True
    finally:
        if completed_cleanly and async_eval.is_running() and not graceful_stop:
            final_block = async_eval.poll_and_harvest(
                state=state,
                weight_dir=weight_dir,
                metrics_path=metrics_path,
                manifest_base=manifest_base,
                wait=True,
            )
            if final_block:
                print(final_block, flush=True)
        else:
            async_eval.cancel()
        if state["rounds"] > start_round or completed_cleanly:
            train_unified._save_checkpoints(
                policy, optim, state, args, heads, args.arch, "base", "", None, weight_dir, "last"
            )
            model_store.write_manifest(weight_dir, {
                **manifest_base,
                "rounds": state["rounds"],
                "steps": state["steps"],
                "bestSeconds": state["best"],
                "bestFinishRate": state.get("best_finish_rate", 0.0),
                "farthestM": round(float(state.get("farthest_m", 0.0)), 1),
                "quadrantCounts": dict(sampler.quadrant_counts),
            })
            if (weight_dir / "last.pt").is_file():
                hf_backup.maybe_backup(weight_dir / "last.pt", state["rounds"], state["steps"], force=True)
        csv_file.close()
        pool.close()
        status_tag = "COMPLETED_CLEANLY" if completed_cleanly else "CRASHED_OR_ABORTED"
        print(
            f"RESULT XUN_SPEED_FOUNDATION {status_tag} at round={state['rounds']} steps={state['steps']} "
            f"best_fr={state.get('best_finish_rate')} best_s={state['best']}",
            flush=True,
        )
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        try:
            tee_handle.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
