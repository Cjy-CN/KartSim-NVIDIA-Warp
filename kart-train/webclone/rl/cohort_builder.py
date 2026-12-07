"""Batch training matrix builder (CohortSpec) for Base Model & Multi-Target LoRA training.

Supports:
- Batch selection of tracks, karts, generation-adapted garage-build presets, and flying pets;
- Manual custom loadouts (`customLoadouts`) and per-combination exclusions (`excludedKeys`);
- Deterministic deduplication, validation against real garage rules & flying-pet catalog,
  and balanced sampling weights.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import flying_pet
import kart_build
import race_options

BUILD_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("stock", "原装车", "不做车库改装，保持商店原厂物理"),
    ("max_parts", "满级部件", "按车型代数自动装配最高数值引擎/方向盘/车轮/加速器（跳过锁定槽）"),
    ("max_strengthen", "满级强化", "1–9 代自动分配 10/10/10/5 强化点；迅车自动满 15 点核心技能"),
    ("cube_speed", "竞速魔方", "支持魔方的车型自动装配 最高速度3 + 加速度3 + 漂移最佳化3 (c132393)"),
    ("cube_boost", "集气魔方", "支持魔方的车型自动装配 最高速度3 + 个人加速3 + 集气速度3 (c135383)"),
    ("full_max", "满改毕业套", "自动拉满该车代数支持的最高部件 + 满级强化 + 竞速魔方"),
)
BUILD_PRESET_IDS = {row[0] for row in BUILD_PRESETS}


def list_build_presets() -> list[dict[str, str]]:
    return [{"id": pid, "label": label, "description": desc} for pid, label, desc in BUILD_PRESETS]


def _max_parts_dict(able: dict) -> dict[str, int]:
    family = able.get("parts")
    locks = able.get("locks") or [False, False, False, False]
    parts: dict[str, int] = {}
    if family == "xun":
        for idx, slot in enumerate(kart_build.SLOTS):
            if not locks[idx]:
                parts[slot] = 30
    elif family in ("x", "v1"):
        for idx, slot in enumerate(kart_build.SLOTS):
            if not locks[idx]:
                vals = kart_build.part_values(family, slot)
                if vals:
                    parts[slot] = int(vals[-1])
    return parts


def preset_build_for_kart(preset_id: str, kart_id: int, able: dict | None) -> str | None:
    """Resolve one garage-build preset to a canonical build code for `kart_id`, or None if inapplicable."""
    if preset_id not in BUILD_PRESET_IDS:
        raise ValueError(f"未知的改装预设：{preset_id}")
    if preset_id == "stock":
        return ""
    if kart_id == 0 or not able:
        return None

    build: dict[str, Any] = {"parts": {}}
    if preset_id in ("max_parts", "full_max"):
        build["parts"] = _max_parts_dict(able)
    if preset_id in ("max_strengthen", "full_max"):
        prog = able.get("progression")
        if prog == "classic":
            build["points"] = [10, 10, 10, 5]
        elif prog == "xun":
            # 1: 普通行驶加速度 5, 3: 最高速度 5, 8: 漂移最佳化 5 (total = 15)
            build["skills"] = [(1, 5), (3, 5), (8, 5)]
    if preset_id in ("cube_speed", "full_max") and able.get("cube"):
        build["cube"] = [(1, 3), (2, 3), (9, 3)]
    elif preset_id == "cube_boost" and able.get("cube"):
        build["cube"] = [(1, 3), (5, 3), (8, 3)]

    code = kart_build.encode(build)
    if not code:
        return None
    return kart_build.check(code, able, kart_id)


def entry_key(track: str, kart: int, build: str, pet: int, mode: str, speed_version: str, speed_tier: str) -> str:
    return f"{track.lower()}|{int(kart)}|{build}|{int(pet)}|{mode}|{speed_version}|{speed_tier}"


def build_cohort(
    spec_input: dict,
    trainable_tracks: dict[str, dict],
    valid_karts: dict[int, dict],
    client_dir: Path,
    max_entries: int = 256,
) -> dict:
    """Expand & validate a batch matrix + custom fine-tuning spec into a canonical `CohortSpec`."""
    if not isinstance(spec_input, dict):
        raise ValueError("训练矩阵配置必须是 JSON 对象。")

    base_race = race_options.normalize(
        spec_input.get("mode") or race_options.DEFAULT_MODE,
        spec_input.get("speedVersion") or race_options.DEFAULT_VERSION,
        spec_input.get("speedTier") or race_options.DEFAULT_TIER,
    )
    mode, speed_version, speed_tier = base_race[:3]

    raw_tracks = list(spec_input.get("tracks") or [])
    raw_karts = list(spec_input.get("karts") or [])
    raw_presets = list(spec_input.get("buildPresets") or ["stock"])
    raw_pets = list(spec_input.get("flyingPets") if spec_input.get("flyingPets") is not None else [0])
    custom_loadouts = list(spec_input.get("customLoadouts") or [])
    excluded = {str(k).lower() for k in (spec_input.get("excludedKeys") or [])}

    tracks_by_lower = {k.lower(): v for k, v in trainable_tracks.items()}
    warnings: list[str] = []

    resolved_tracks: list[dict] = []
    seen_tracks = set()
    for t in raw_tracks:
        row = tracks_by_lower.get(str(t or "").lower())
        if not row:
            warnings.append(f"跳过不可训练赛道：{t}")
            continue
        if row["track"].lower() not in seen_tracks:
            seen_tracks.add(row["track"].lower())
            resolved_tracks.append(row)

    resolved_karts: list[dict] = []
    seen_karts = set()
    for k in raw_karts:
        try:
            kid = int(k)
        except (TypeError, ValueError):
            warnings.append(f"跳过无效车型：{k}")
            continue
        if kid not in valid_karts:
            warnings.append(f"跳过不可训练车型：#{kid}")
            continue
        if kid not in seen_karts:
            seen_karts.add(kid)
            resolved_karts.append(valid_karts[kid])

    resolved_presets = []
    for p in raw_presets:
        pid = str(p or "").strip()
        if pid in BUILD_PRESET_IDS and pid not in resolved_presets:
            resolved_presets.append(pid)
    if not resolved_presets and resolved_tracks and resolved_karts:
        resolved_presets = ["stock"]

    resolved_pets: list[int] = []
    for p in raw_pets:
        try:
            pid = flying_pet.check(p, client_dir)
        except ValueError as err:
            warnings.append(str(err))
            continue
        if pid not in resolved_pets:
            resolved_pets.append(pid)
    if not resolved_pets and resolved_tracks and resolved_karts:
        resolved_pets = [0]

    entries: list[dict] = []
    seen_keys: set[str] = set()

    def _add_entry(track_row: dict, kart_row: dict, build_code: str, pet_id: int, source: str, weight: float = 1.0):
        tid = track_row["track"]
        kid = int(kart_row["id"])
        key = entry_key(tid, kid, build_code, pet_id, mode, speed_version, speed_tier)
        if key in excluded or key in seen_keys:
            return
        seen_keys.add(key)
        entries.append({
            "key": key,
            "track": tid,
            "trackName": track_row.get("name") or tid,
            "laps": int(track_row.get("laps") or 2),
            "kart": kid,
            "kartName": kart_row.get("name") or f"车型 {kid}",
            "build": build_code,
            "buildLabel": kart_build.short(build_code) if build_code else "原装",
            "pet": pet_id,
            "petName": flying_pet.short(pet_id, client_dir) if pet_id else "无飞宠",
            "mode": mode,
            "speedVersion": speed_version,
            "speedTier": speed_tier,
            "source": source,
            "weight": max(0.05, float(weight)),
        })

    # 1. Expand batch matrix
    for track_row in resolved_tracks:
        for kart_row in resolved_karts:
            kid = int(kart_row["id"])
            able = kart_build.kart_capability(client_dir, kid, kart_row.get("grade"), kart_row.get("name", ""))
            kart_builds: list[str] = []
            for preset_id in resolved_presets:
                code = preset_build_for_kart(preset_id, kid, able)
                if code is not None and code not in kart_builds:
                    kart_builds.append(code)
            if not kart_builds:
                kart_builds = [""]
            for build_code in kart_builds:
                for pet_id in resolved_pets:
                    _add_entry(track_row, kart_row, build_code, pet_id, "matrix", 1.0)

    # 2. Append explicit custom loadouts
    for item in custom_loadouts:
        if not isinstance(item, dict):
            continue
        track_row = tracks_by_lower.get(str(item.get("track") or "").lower())
        if not track_row:
            warnings.append(f"自定义组合赛道不可训练：{item.get('track')}")
            continue
        try:
            kid = int(item.get("kart") or 0)
        except (TypeError, ValueError):
            warnings.append(f"自定义组合车型无效：{item.get('kart')}")
            continue
        kart_row = valid_karts.get(kid)
        if not kart_row:
            warnings.append(f"自定义组合车型不可训练：#{kid}")
            continue
        raw_build = str(item.get("build") or "").strip()
        try:
            able = kart_build.kart_capability(client_dir, kid, kart_row.get("grade"), kart_row.get("name", ""))
            build_code = kart_build.check(raw_build, able, kid) if raw_build else ""
        except ValueError as err:
            warnings.append(f"自定义组合改装无效（#{kid} {raw_build}）：{err}")
            continue
        try:
            pet_id = flying_pet.check(item.get("pet", 0), client_dir)
        except ValueError as err:
            warnings.append(f"自定义组合飞宠无效：{err}")
            continue
        _add_entry(track_row, kart_row, build_code, pet_id, "custom", float(item.get("weight") or 1.0))

    if len(entries) > max_entries:
        warnings.append(f"组合总数 {len(entries)} 超过单次上限 {max_entries}，已截取前 {max_entries} 项；建议精简矩阵或排除部分组合。")
        entries = entries[:max_entries]

    total_w = sum(e["weight"] for e in entries) or 1.0
    for e in entries:
        e["prob"] = round(e["weight"] / total_w, 6)

    unique_tracks = sorted({e["track"] for e in entries})
    unique_karts = sorted({e["kart"] for e in entries})
    unique_builds = sorted({e["build"] for e in entries})
    unique_pets = sorted({e["pet"] for e in entries})

    return {
        "version": 1,
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "totalEntries": len(entries),
        "tracksCount": len(unique_tracks),
        "kartsCount": len(unique_karts),
        "buildsCount": len(unique_builds),
        "petsCount": len(unique_pets),
        "tracks": unique_tracks,
        "karts": unique_karts,
        "pets": unique_pets,
        "entries": entries,
        "warnings": warnings,
    }


def single_entry_cohort(
    track: str,
    kart: int = 0,
    build: str = "",
    pet: int = 0,
    laps: int = 2,
    race=race_options.DEFAULT,
    track_name: str = "",
    kart_name: str = "",
    client_dir: Path | None = None,
) -> dict:
    """Build a 1-entry canonical `CohortSpec` for Single or single-target LoRA runs."""
    norm_race = race_options.normalize(*race[:3], build, pet)
    mode, speed_version, speed_tier = norm_race[:3]
    build_code = race_options.build_of(norm_race)
    pet_id = race_options.pet_of(norm_race)
    entry = {
        "key": entry_key(track, kart, build_code, pet_id, mode, speed_version, speed_tier),
        "track": track,
        "trackName": track_name or track,
        "laps": int(laps or 2),
        "kart": int(kart),
        "kartName": kart_name or (f"车型 {kart}" if kart else "练习用卡丁车 V1"),
        "build": build_code,
        "buildLabel": kart_build.short(build_code) if build_code else "原装",
        "pet": pet_id,
        "petName": flying_pet.short(pet_id, client_dir) if pet_id else "无飞宠",
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "source": "single",
        "weight": 1.0,
        "prob": 1.0,
    }
    return {
        "version": 1,
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "totalEntries": 1,
        "tracksCount": 1,
        "kartsCount": 1,
        "buildsCount": 1,
        "petsCount": 1,
        "tracks": [track],
        "karts": [int(kart)],
        "pets": [pet_id],
        "entries": [entry],
        "warnings": [],
    }
