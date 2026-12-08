#!/usr/bin/env python3
"""Unified Multi-Backbone / Base-Model / LoRA PPO Trainer for KartSim.

Supports all three training modes across any backbone registered in `model_registry.py`:
  1. `single` — Single track + kart + garage build + flying pet (any backbone: mlp_82, mlp_82_wide, pro_137, pro_137_xl)
  2. `base`   — Multi-track / multi-kart / multi-build / multi-pet Cohort pretraining with active slot rotation
  3. `lora`   — Low-Rank Adaptation from any Base Model, saving BOTH lightweight `*_lora.pt` adapters and
                merged full checkpoints (`best.pt` / `last.pt`) under `models/<base>/loras/<lora>/`.

Runs seamlessly on both NVIDIA Warp GPU (`--env-backend warp`) and Node V8 (`--env-backend node`),
while always evaluating on authoritative Node V8 (`env-server.mjs`) for official `.ksv` and standard fingering JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _cand in (HERE, HERE.parent):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import cohort_builder
import fingering
import flying_pet
import kart_build
import lora as lora_mod
import model_registry
import model_store
import race_options
import virtual_walls
import warp_backend
from action_space import HEADS, checkpoint_heads, encode_actions
from foundation_model import (
    FOUNDATION_VEH_DIM,
    FOUNDATION_WINDOW,
    OBS_SCHEMA_BRIDGE,
    OBS_SCHEMA_NATIVE,
    SingleFrameHistoryBuffer,
    extract_veh_phys_84,
)
from pro_model import DEFAULT_WINDOW, HistoryWindowBuffer, verify_fingering_cooldown


def _resolve_cohort_file(raw_path: str) -> Path:
    import train as base
    path = Path(raw_path)
    if path.is_file():
        return path
    candidates = [
        HERE / raw_path,
        base.CLIENT / raw_path,
        HERE.parent / "farm" / "pack" / raw_path,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"找不到训练矩阵文件：{raw_path}")


def _resolve_base_checkpoint(base_model: str, init_arg: str, models_dir: str = "") -> tuple[Path, str]:
    """Return `(checkpoint_path, canonical_base_name)` for LoRA or init loading."""
    import train as base
    candidates: list[tuple[Path, str]] = []
    if init_arg:
        p = Path(init_arg)
        base_name = model_store._normalize_base_name(base_model or init_arg) or "base"
        if p.is_file():
            return p, base_name
        for root in (HERE, base.CLIENT, HERE.parent / "farm" / "pack"):
            cand = root / init_arg
            if cand.is_file():
                return cand, base_name
    if base_model:
        base_name = model_store._normalize_base_name(base_model)
        if base_name:
            for which in ("best.pt", "last.pt"):
                cand = model_store.weight_path(base_name, which, models_dir=models_dir or None)
                if cand.is_file():
                    return cand, base_name
            pack_cand = HERE.parent / "farm" / "pack" / f"base-{base_name}.pt"
            if pack_cand.is_file():
                return pack_cand, base_name
        raw_p = Path(base_model)
        if raw_p.is_file():
            return raw_p, model_store._normalize_base_name(str(raw_p)) or "base"
    raise FileNotFoundError(f"找不到底模权重文件（base_model={base_model!r}, init={init_arg!r}）")


class _TeeStream:
    """Mirror stdout/stderr into `<model_dir>/output/log.txt` for standalone CLI runs."""

    def __init__(self, primary, log_handle):
        self._primary = primary
        self._log = log_handle

    def write(self, text: str):
        written = self._primary.write(text)
        try:
            self._log.write(text)
            self._log.flush()
        except OSError:
            pass
        return written

    def flush(self) -> None:
        self._primary.flush()
        try:
            self._log.flush()
        except OSError:
            pass

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def __getattr__(self, attr: str):
        return getattr(self._primary, attr)


def _split_csv(raw: str | list | tuple | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = raw
    else:
        items = [raw]
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            text = part.strip()
            if text:
                out.append(text)
    return out


def _load_cli_catalogs(client_dir: Path) -> tuple[dict[str, dict], dict[int, dict]]:
    """Load trainable tracks & valid karts without importing panel.py (safe for standalone CLI & workers)."""
    import newmap

    trainable = {row["track"]: row for row in newmap.maps() if row.get("trainable")}
    shop_names: dict[int, dict] = {}
    shop_path = HERE.parent / "api" / "api_shop_catalog.json"
    if shop_path.is_file():
        try:
            for item in json.loads(shop_path.read_text("utf-8")).get("items", []):
                if item.get("kind") == "kart" and isinstance(item.get("itemId"), int):
                    shop_names[int(item["itemId"])] = item
        except (OSError, ValueError):
            pass

    valid_karts: dict[int, dict] = {
        0: {"id": 0, "name": "练习用卡丁车 V1", "grade": 8, "type": 2},
    }
    profiles_path = client_dir / "kart-profiles.json"
    if profiles_path.is_file():
        try:
            profiles = json.loads(profiles_path.read_text("utf-8")).get("profiles") or {}
            for raw_id, prof in profiles.items():
                try:
                    kid = int(raw_id)
                except ValueError:
                    continue
                shop = shop_names.get(kid, {})
                valid_karts[kid] = {
                    "id": kid,
                    "name": str(shop.get("name") or (prof.get("name") if isinstance(prof, dict) else "") or f"车型 {kid}"),
                    "grade": shop.get("engineGrade") if shop.get("engineGrade") is not None else (
                        prof.get("engineGrade") if isinstance(prof, dict) else None
                    ),
                    "type": shop.get("kartType") if shop.get("kartType") is not None else 2,
                }
        except (OSError, ValueError):
            pass
    for kid, shop in shop_names.items():
        if kid not in valid_karts:
            valid_karts[kid] = {
                "id": kid,
                "name": str(shop.get("name") or f"车型 {kid}"),
                "grade": shop.get("engineGrade"),
                "type": shop.get("kartType") if shop.get("kartType") is not None else 2,
            }
    return trainable, valid_karts


def resolve_build_or_preset(raw_build: str, kart_id: int, client_dir: Path, kart_row: dict | None = None) -> str:
    """Resolve either a build preset name (`full_max`, `cube_speed`, `stock`) or a raw `kart_build` code."""
    text = str(raw_build or "").strip()
    if not text or text == "stock":
        return ""
    if text in cohort_builder.BUILD_PRESET_IDS:
        able = kart_build.kart_capability(
            client_dir,
            int(kart_id),
            (kart_row or {}).get("grade"),
            (kart_row or {}).get("name", ""),
        )
        code = cohort_builder.preset_build_for_kart(text, int(kart_id), able)
        return code or ""
    if kart_build.catalog(client_dir):
        able = kart_build.kart_capability(
            client_dir,
            int(kart_id),
            (kart_row or {}).get("grade"),
            (kart_row or {}).get("name", ""),
        )
        return kart_build.check(text, able, int(kart_id))
    return kart_build.normalize(text)


def parse_target_spec(raw: str | dict, client_dir: Path, valid_karts: dict[int, dict]) -> dict:
    """Parse `--add-target 'village_R01:kart=1442:build=full_max:pet=1:weight=2'` or a dict."""
    if isinstance(raw, dict):
        item = dict(raw)
    else:
        text = str(raw or "").strip()
        if text.startswith("{"):
            item = json.loads(text)
        else:
            parts = [p.strip() for p in text.split(":") if p.strip()]
            if not parts:
                raise ValueError(f"无效的目标组合描述：{raw!r}")
            item = {"track": parts[0]}
            for token in parts[1:]:
                if "=" not in token:
                    raise ValueError(f"目标组合字段缺少 '='：{token!r}（格式：track:kart=ID:build=CODE:pet=ID:weight=1）")
                k, v = token.split("=", 1)
                key = k.strip().lower()
                val = v.strip()
                if key in ("kart", "k"):
                    item["kart"] = int(val)
                elif key in ("build", "b"):
                    item["build"] = val
                elif key in ("pet", "p", "flying_pet"):
                    item["pet"] = int(val)
                elif key in ("weight", "w"):
                    item["weight"] = float(val)
                else:
                    raise ValueError(f"目标组合中存在未知字段：{k!r}")
    kid = int(item.get("kart") or 0)
    raw_b = str(item.get("build") or "").strip()
    if raw_b:
        item["build"] = resolve_build_or_preset(raw_b, kid, client_dir, valid_karts.get(kid))
    item["kart"] = kid
    item["pet"] = int(item.get("pet") or 0)
    item["weight"] = float(item.get("weight") or 1.0)
    return item


def _load_or_build_cohort(args) -> dict:
    import train as base
    if getattr(args, "cohort_spec", ""):
        spec_path = _resolve_cohort_file(args.cohort_spec)
        data = json.loads(spec_path.read_text("utf-8"))
        if not isinstance(data, dict) or not data.get("entries"):
            raise ValueError(f"训练矩阵文件 {spec_path} 为空或缺少 entries。")
        return data

    inline_tracks = _split_csv(getattr(args, "tracks", ""))
    inline_karts = _split_csv(getattr(args, "karts", ""))
    inline_presets = _split_csv(getattr(args, "build_presets", ""))
    inline_pets = _split_csv(getattr(args, "pets", ""))
    add_targets = list(getattr(args, "add_target", None) or [])
    excludes = list(getattr(args, "exclude", None) or [])

    if inline_tracks or inline_karts or inline_presets or inline_pets or add_targets:
        trainable, valid_karts = _load_cli_catalogs(base.CLIENT)
        tracks_list = inline_tracks or ([args.map] if getattr(args, "map", "") else [])
        karts_list = [int(k) for k in inline_karts] if inline_karts else [int(getattr(args, "kart", 0) or 0)]
        presets_list = inline_presets or ["stock"]
        pets_list = [int(p) for p in inline_pets] if inline_pets else [int(getattr(args, "flying_pet", 0) or 0)]
        custom_loadouts = [parse_target_spec(spec, base.CLIENT, valid_karts) for spec in add_targets]
        cohort = cohort_builder.build_cohort(
            {
                "mode": getattr(args, "mode", race_options.DEFAULT_MODE),
                "speedVersion": getattr(args, "speed_version", race_options.DEFAULT_VERSION),
                "speedTier": getattr(args, "speed_tier", race_options.DEFAULT_TIER),
                "tracks": tracks_list,
                "karts": karts_list,
                "buildPresets": presets_list,
                "flyingPets": pets_list,
                "customLoadouts": custom_loadouts,
                "excludedKeys": excludes,
            },
            trainable,
            valid_karts,
            base.CLIENT,
        )
        if not cohort["entries"]:
            raise ValueError("根据命令行矩阵参数未生成任何有效训练组合，请检查赛道、车型、改装和飞宠参数。")
        return cohort

    kart_id = int(getattr(args, "kart", 0) or 0)
    raw_build = str(getattr(args, "kart_build", "") or "").strip()
    if raw_build in cohort_builder.BUILD_PRESET_IDS:
        _, valid_karts = _load_cli_catalogs(base.CLIENT)
        raw_build = resolve_build_or_preset(raw_build, kart_id, base.CLIENT, valid_karts.get(kart_id))
    race_setting = race_options.normalize(
        getattr(args, "mode", race_options.DEFAULT_MODE),
        getattr(args, "speed_version", race_options.DEFAULT_VERSION),
        getattr(args, "speed_tier", race_options.DEFAULT_TIER),
        raw_build,
        getattr(args, "flying_pet", 0),
    )
    _, about = base.prepare(args.map)
    laps = int(getattr(args, "laps", 0) or about.get("laps") or 2)
    return cohort_builder.single_entry_cohort(
        track=args.map,
        kart=kart_id,
        build=race_options.build_of(race_setting),
        pet=race_options.pet_of(race_setting),
        laps=laps,
        race=race_setting,
        track_name=str(about.get("name") or args.map),
        client_dir=base.CLIENT,
    )


def _compute_gae_single(
    rew: torch.Tensor,
    done: torch.Tensor,
    val: torch.Tensor,
    last_val: torch.Tensor,
    trunc_boot: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = rew.shape
    r_adj = rew + gamma * trunc_boot
    adv = torch.zeros_like(rew)
    gae = torch.zeros(B, dtype=rew.dtype, device=rew.device)
    for t in range(T - 1, -1, -1):
        next_v = last_val if t == T - 1 else val[t + 1]
        alive = 1.0 - done[t]
        delta = r_adj[t] + gamma * next_v * alive - val[t]
        gae = delta + gamma * lam * alive * gae
        adv[t] = gae
    return adv, adv + val


def _resolve_use_native_obs(
    spec: model_registry.BackboneSpec,
    args,
    ckpt_hint: dict | None = None,
) -> bool:
    """Resolve whether to run native 9464-dim `foundation_obs_v1` sensors or 137-dim `pro137_bridge_v1`."""
    if not spec.foundation_obs:
        return False
    mode = str(getattr(args, "obs_mode", "auto") or "auto").strip().lower()
    if mode == "native":
        return True
    if mode == "bridge":
        return False
    if isinstance(ckpt_hint, dict) and ckpt_hint.get("obs_schema") == OBS_SCHEMA_BRIDGE:
        return False
    return True


def _make_node_env(
    entry: dict,
    num_envs: int,
    seed: int,
    mode: str,
    args,
    spec: model_registry.BackboneSpec,
    ksv_path: Path | None = None,
    traj_path: Path | None = None,
    driver_name: str = "AI",
    use_native_obs: bool | None = None,
):
    import train as base
    track_file, about = base.prepare(entry["track"])
    laps = int(entry.get("laps") or about.get("laps") or 2)
    vwall = virtual_walls.wall_file(entry["track"])
    race_setting = race_options.normalize(
        entry.get("mode", race_options.DEFAULT_MODE),
        entry.get("speedVersion", race_options.DEFAULT_VERSION),
        entry.get("speedTier", race_options.DEFAULT_TIER),
        entry.get("build", ""),
        entry.get("pet", 0),
    )
    native_fnd = _resolve_use_native_obs(spec, args) if use_native_obs is None else bool(use_native_obs)
    env_vars = dict(os.environ)
    if native_fnd:
        env_vars["KART_FOUNDATION_OBS"] = "1"
    else:
        env_vars.pop("KART_FOUNDATION_OBS", None)
    if spec.pro_obs:
        env_vars["KART_PRO_OBS"] = "1"
        env_vars["KART_MIN_REPRESS_TICKS"] = str(getattr(args, "min_repress_ticks", spec.min_repress_ticks))
        env_vars["KART_DUAL_BOOST"] = "keys"
        if mode == "train":
            env_vars["KART_TIME_PENALTY"] = str(getattr(args, "time_penalty", 6.0))
            env_vars["KART_KINETIC_SHAPING"] = str(getattr(args, "kinetic_shaping", 0.35))
            env_vars["KART_NITRO_SHAPING"] = str(getattr(args, "nitro_shaping", 14.0))
            env_vars["KART_SHAPING_GAMMA"] = "0.9992"
    look = base.CLIENT / "result_r01.ksv"
    if mode == "eval" and ksv_path is not None and look.is_file():
        env_vars["KART_KSV"] = str(ksv_path.resolve())
        env_vars["KART_KSV_LOOK"] = str(look.resolve())
        env_vars["KART_KSV_NAME"] = driver_name
        env_vars["KART_KSV_KART"] = str(int(entry.get("kart", 0)))
    if mode == "eval" and traj_path is not None:
        env_vars["KART_TRAJECTORY"] = str(traj_path.resolve())
        env_vars["KART_TRAJECTORY_PARTIAL"] = "1"

    max_steps = int(300.0 / (args.repeat * base.TICK_S)) if mode == "eval" else int(args.episode_steps)
    workers_n = 1 if mode == "eval" else max(1, min(int(args.workers), num_envs))
    envs_per_worker = 1 if mode == "eval" else max(1, num_envs // workers_n)
    workers = [
        base.Worker(
            track_file,
            envs_per_worker,
            seed + i * 31,
            mode,
            args.repeat,
            max_steps,
            1.0 if mode == "eval" else float(args.official),
            laps,
            gauge_reward=0.0 if mode == "eval" else float(getattr(args, "gauge_reward", 0.0)),
            flying=False if mode == "eval" else bool(getattr(args, "flying_start", False)),
            wall_penalty=float(getattr(args, "wall_penalty", 0.4)),
            start_section=-1 if mode == "eval" else int(getattr(args, "start_section", -1)),
            kart=int(entry.get("kart", 0)),
            env=env_vars,
            wall_speed_penalty=float(getattr(args, "wall_speed_penalty", 0.0)),
            steer_choices=int(getattr(args, "steer_choices", 4) or 4),
            finish_aware=True,
            finish_drift_guard=bool(getattr(args, "finish_drift_guard", False)),
            race=race_setting,
            virtual_wall_file=str(vwall) if vwall else "",
        )
        for i in range(workers_n)
    ]
    return base.VecEnv(workers)


class CohortEnvPool:
    """Manages M active vectorized environments over an N-entry CohortSpec with optional rotation."""

    def __init__(
        self,
        entries: list[dict],
        total_envs: int,
        max_active_slots: int,
        use_warp: bool,
        device: torch.device,
        args,
        spec: model_registry.BackboneSpec,
        use_native_obs: bool | None = None,
    ):
        self.entries = list(entries)
        self.total_requested = max(1, int(total_envs))
        self.max_slots = max(1, min(len(self.entries), int(max_active_slots)))
        self.use_warp = bool(use_warp)
        self.device = device
        self.args = args
        self.spec = spec
        self.use_native_obs = _resolve_use_native_obs(spec, args) if use_native_obs is None else bool(use_native_obs)
        self.cursor = 0
        self.rotation = 0
        self.slots: list[dict[str, Any]] = []
        self.obs_dim = spec.obs_dim
        self.total = 0
        self.load_active_slots(seed_offset=0)

    def _build_slot(self, entry: dict, slot_envs: int, seed: int):
        import train as base
        track_file, about = base.prepare(entry["track"])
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
                str(base.CLIENT / track_file),
                slot_envs,
                seed=seed,
                mode="train",
                repeat=self.args.repeat,
                max_steps=self.args.episode_steps,
                official_prob=self.args.official,
                laps=laps,
                gauge_reward=float(getattr(self.args, "gauge_reward", 0.0)),
                flying_start=bool(getattr(self.args, "flying_start", False)),
                wall_penalty=float(getattr(self.args, "wall_penalty", 0.4)),
                start_section=int(getattr(self.args, "start_section", -1)),
                kart=int(entry.get("kart", 0)),
                kart_build=race_options.build_of(race_setting),
                flying_pet=race_options.pet_of(race_setting),
                finish_aware=True,
                finish_drift_guard=bool(getattr(self.args, "finish_drift_guard", False)),
                wall_speed_penalty=float(getattr(self.args, "wall_speed_penalty", 0.0)),
                race_booster=bool(race_options.booster(race_setting[0])),
                race_speed=int(race_options.speed(*race_setting)),
                race_version=str(race_setting[1]),
                virtual_wall_file=str(vwall) if vwall else "",
                dual_boost="keys" if self.spec.pro_obs else "auto",
                min_repress_ticks=int(getattr(self.args, "min_repress_ticks", self.spec.min_repress_ticks)),
                pro_obs=self.spec.pro_obs,
                foundation_obs=self.use_native_obs,
                time_penalty=float(getattr(self.args, "time_penalty", 6.0 if self.spec.pro_obs else 0.0)),
                kinetic_shaping=float(getattr(self.args, "kinetic_shaping", 0.35 if self.spec.pro_obs else 0.0)),
                nitro_shaping=float(getattr(self.args, "nitro_shaping", 14.0 if self.spec.pro_obs else 0.0)),
                shaping_gamma=0.9992,
                parity=str(getattr(self.args, "warp_parity", "fast")),
                device=self.device,
            )
        return _make_node_env(entry, slot_envs, seed, "train", self.args, self.spec, use_native_obs=self.use_native_obs)

    def load_active_slots(self, seed_offset: int = 0) -> None:
        self.close()
        per_slot = max(1, self.total_requested // self.max_slots)
        chosen = []
        for _ in range(self.max_slots):
            chosen.append(self.entries[self.cursor % len(self.entries)])
            self.cursor += 1
        self.slots = []
        total = 0
        veh_parts: list[torch.Tensor] = []
        pres_parts: list[torch.Tensor] = []
        for idx, entry in enumerate(chosen):
            seed = int(self.args.seed) * 1000 + seed_offset * 97 + idx * 17
            env = self._build_slot(entry, per_slot, seed)
            self.slots.append({"entry": entry, "env": env, "size": env.total})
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
        self.total = total
        self.obs_dim = self.slots[0]["env"].obs_dim
        self.veh_phys = torch.cat(veh_parts, dim=0)
        self.veh_present = torch.cat(pres_parts, dim=0)

    def can_rotate(self) -> bool:
        return len(self.entries) > self.max_slots

    def reset_all(self) -> torch.Tensor:
        obs_list = []
        for slot in self.slots:
            env = slot["env"]
            if self.use_warp:
                o = env.reset_gpu(force_mode=1)
            else:
                o = torch.from_numpy(env.reset()).to(self.device)
            obs_list.append(o)
        return torch.cat(obs_list, dim=0)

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

    def close(self) -> None:
        for slot in self.slots:
            try:
                slot["env"].close()
            except Exception:
                pass
        self.slots = []


def _eval_one_target(
    policy: nn.Module,
    spec: model_registry.BackboneSpec,
    entry: dict,
    device: torch.device,
    args,
    ksv_path: Path | None = None,
    traj_path: Path | None = None,
    driver_name: str = "AI",
) -> tuple[str, float, float, str]:
    import train as base
    use_native_obs = (
        getattr(policy, "obs_schema", "") == OBS_SCHEMA_NATIVE
        if spec.foundation_obs and hasattr(policy, "obs_schema")
        else _resolve_use_native_obs(spec, args)
    )
    eval_env = _make_node_env(
        entry, 1, 999, "eval", args, spec,
        ksv_path=ksv_path, traj_path=traj_path, driver_name=driver_name,
        use_native_obs=use_native_obs,
    )
    try:
        raw_obs = eval_env.reset()
        obs_t = torch.from_numpy(raw_obs).to(device)
        win_len = int(getattr(args, "window", spec.default_window))
        f_hist = SingleFrameHistoryBuffer(1, window=win_len, device=device) if spec.is_foundation else None
        hist = HistoryWindowBuffer(1, window=win_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
        if f_hist is not None:
            win_t, hvalid_t = f_hist.reset_all(obs_t)
        elif hist is not None:
            win_t, hvalid_t = hist.reset_all(obs_t), None
        else:
            win_t, hvalid_t = None, None

        counts = {"boosters": 0, "mini": 0, "dual": 0, "exceeds": 0}
        was = {k: 0.0 for k in counts}
        collisions, touching = 0, False
        steps = drifting = 0
        speed_sum = 0.0
        while True:
            with torch.no_grad():
                if spec.is_foundation and hasattr(policy, "predict_actor"):
                    action, _ = policy.predict_actor(obs_t, win_t, deterministic=True, history_valid_frame=hvalid_t)
                elif spec.uses_window:
                    action, _, _ = policy.act(obs_t, win_t, deterministic=True)
                else:
                    action, _, _ = policy.act(obs_t, deterministic=True)
            nxt_np, final_np, tail = eval_env.step(encode_actions(action.cpu().numpy()))
            cur = final_np[0] if tail[0, 1] != 0 else nxt_np[0]
            contact = bool(cur[15] > 0.5)
            collisions += int(contact and not touching)
            touching = contact
            steps += 1
            drifting += int(cur[7] > 0.5)
            speed_sum += max(0.0, float(cur[0]) * 60.0 * 3.6)
            for key, idx in (("boosters", 17), ("mini", 16), ("dual", 18), ("exceeds", 21)):
                counts[key] += int(cur[idx] > 0.5 and was[key] <= 0.5)
                was[key] = float(cur[idx])
            if tail[0, 1] != 0:
                outcome = base.OUTCOMES[int(tail[0, 2])]
                sec = float(tail[0, 5]) / 1000.0 if outcome == "finished" else float(tail[0, 4]) * args.repeat * base.TICK_S
                prog = float(tail[0, 3])
                did = (
                    f"boosters={counts['boosters']} dual={counts['dual']} mini={counts['mini']} "
                    f"exceeds={counts['exceeds']} drifting={drifting / max(steps, 1):.0%} "
                    f"collisions={collisions} mean_kmh={speed_sum / max(steps, 1):.1f}"
                )
                return outcome, sec, prog, did
            obs_t = torch.from_numpy(nxt_np).to(device)
            if f_hist is not None:
                win_t, hvalid_t = f_hist.step(obs_t)
            elif hist is not None:
                win_t = hist.step(obs_t)
    finally:
        eval_env.close()


def _save_checkpoints(
    policy: nn.Module,
    optim: torch.optim.Optimizer | None,
    state: dict,
    args,
    heads: list[int],
    arch: str,
    train_mode: str,
    base_name: str,
    lora_cfg: lora_mod.LoRAConfig | None,
    weight_dir: Path,
    stem: str,
) -> None:
    import train as base
    is_lora = train_mode == "lora" and lora_mod.is_lora_policy(policy)
    merged_policy_sd = (
        lora_mod.export_merged_state_dict(policy)
        if is_lora
        else base.to_cpu(policy.state_dict())
    )
    full_payload = {
        "policy": merged_policy_sd,
        "optim": base.to_cpu(optim.state_dict()) if optim is not None and not is_lora else None,
        "state": state,
        "args": vars(args),
        "heads": heads,
        "arch": arch,
        "model_kind": train_mode,
        "base_model": base_name if is_lora else "",
        "lora_merged": is_lora,
        **({"pro_version": 1} if arch.startswith("pro_") else {}),
        **({"foundation_version": 1, "obs_schema": getattr(policy, "obs_schema", OBS_SCHEMA_BRIDGE)} if arch.startswith("foundation_") else {}),
    }
    full_path = weight_dir / f"{stem}.pt"
    tmp = full_path.with_suffix(".tmp")
    torch.save(full_payload, tmp)
    tmp.replace(full_path)

    if is_lora and stem in ("best", "last"):
        lora_payload = lora_mod.extract_lora_state(
            policy,
            lora_cfg,
            base_meta={
                "base_model": base_name,
                "base_sha256": str(state.get("base_sha256") or ""),
                "arch": arch,
                "obs_schema": getattr(policy, "obs_schema", OBS_SCHEMA_BRIDGE if arch.startswith("foundation_") else ""),
                "heads": heads,
                "state": state,
                "args": vars(args),
            },
        )
        if stem == "last" and optim is not None:
            lora_payload["optim"] = base.to_cpu(optim.state_dict())
        lora_path = weight_dir / f"{stem}_lora.pt"
        tmp_l = lora_path.with_suffix(".tmp")
        torch.save(lora_payload, tmp_l)
        tmp_l.replace(lora_path)


def main(args=None) -> None:
    import train as base

    if args is None:
        epilog = (
            "底模与 LoRA 选型速查（完整指南见 `python kart-train/kart_train.py guide`）：\n"
            "  • 底模预训练 (--train-mode base)：主力推荐 `--arch foundation_base`（18.1M，9464维原生双层 BEV + 84维车宠条件，8GB显存友好）\n"
            "    或 `--arch foundation_xl`（56.6M，≥16GB显存大规模矩阵）；建议选 6–16 张机制互补赛道 + `--build-presets stock,full_max`。\n"
            "  • LoRA 微调 (--train-mode lora)：Foundation 底模单图冲榜选 `--lora-scope foundation_track`（默认，含 2 轮 Critic PopArt 暖机）；\n"
            "    跨世代新车/新改装/新飞宠迁移选 `--lora-scope foundation_full_adapt`；Pro/MLP 底模优先选 `--lora-scope actor_only`。"
        )
        ap = argparse.ArgumentParser(
            description=__doc__,
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        ap.add_argument("--train-mode", choices=("single", "base", "lora"), default="single")
        ap.add_argument("--arch", default="")
        ap.add_argument("--map", default="village_R01")
        ap.add_argument("--name", default="")
        ap.add_argument("--kart", type=int, default=0)
        ap.add_argument("--laps", type=int, default=0)
        ap.add_argument("--hours", type=float, default=1.0)
        ap.add_argument("--max-rounds", type=int, default=0)
        ap.add_argument("--workers", type=int, default=4)
        ap.add_argument("--envs", type=int, default=16)
        ap.add_argument("--rollout", type=int, default=128)
        ap.add_argument("--repeat", type=int, default=2)
        ap.add_argument("--episode-steps", type=int, default=1000)
        ap.add_argument("--official", type=float, default=0.25)
        ap.add_argument("--gauge-reward", type=float, default=0.0)
        ap.add_argument("--flying-start", action="store_true")
        ap.add_argument("--wall-penalty", type=float, default=0.4)
        ap.add_argument("--wall-speed-penalty", type=float, default=0.0)
        ap.add_argument("--start-section", type=int, default=-1)
        ap.add_argument("--finish-drift-guard", action=argparse.BooleanOptionalAction, default=False)
        ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
        ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
        ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
        ap.add_argument("--kart-build", default="")
        ap.add_argument("--flying-pet", type=int, default=0)
        ap.add_argument("--cohort-spec", default="")
        ap.add_argument("--tracks", default="", help="Comma-separated track IDs for inline Base/LoRA cohort")
        ap.add_argument("--karts", default="", help="Comma-separated kart IDs for inline Base/LoRA cohort")
        ap.add_argument("--build-presets", default="", help="Comma-separated garage build presets (stock,full_max,...)")
        ap.add_argument("--pets", default="", help="Comma-separated flying-pet IDs (0 for none)")
        ap.add_argument("--add-target", action="append", default=[], help="Extra target spec: track:kart=ID[:build=PRESET_OR_CODE][:pet=ID][:weight=W]")
        ap.add_argument("--exclude", action="append", default=[], help="Cohort entry key to exclude")
        ap.add_argument("--resume", default="", help="Resume checkpoint path, or 'auto'/'last' for this model's last.pt")
        ap.add_argument("--max-active-slots", type=int, default=4)
        ap.add_argument("--rotate-every", type=int, default=5)
        ap.add_argument("--eval-targets", type=int, default=4)
        ap.add_argument("--base-model", default="")
        ap.add_argument("--init", default="")
        ap.add_argument("--lora-rank", type=int, default=16)
        ap.add_argument("--lora-alpha", type=float, default=32.0)
        ap.add_argument("--lora-dropout", type=float, default=0.0)
        ap.add_argument("--lora-scope", choices=(*lora_mod.LORA_SCOPES, ""), default="")
        ap.add_argument("--lora-lr", type=float, default=5e-4)
        ap.add_argument("--lora-warmup-rounds", type=int, default=-1)
        ap.add_argument("--lora-update-norm", action="store_true")
        ap.add_argument("--critic-stem-grad-scale", type=float, default=0.25)
        ap.add_argument("--lr", type=float, default=3e-4)
        ap.add_argument("--gamma", type=float, default=0.997)
        ap.add_argument("--lam", type=float, default=0.95)
        ap.add_argument("--clip", type=float, default=0.2)
        ap.add_argument("--entropy", type=float, default=0.01)
        ap.add_argument("--epochs", type=int, default=4)
        ap.add_argument("--minibatch", type=int, default=4096)
        ap.add_argument("--eval-every", type=int, default=10)
        ap.add_argument("--max-kl", type=float, default=0.03)
        ap.add_argument("--seed", type=int, default=1)
        ap.add_argument("--torch-threads", type=int, default=2)
        ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
        ap.add_argument("--warp-parity", choices=("fast", "strict"), default="fast")
        ap.add_argument(
            "--obs-mode",
            choices=("auto", "native", "bridge"),
            default="auto",
            help="Foundation sensor mode: native 9464-dim foundation_obs_v1 (default) or legacy 137-dim pro137_bridge_v1",
        )
        ap.add_argument("--models-dir", default="")
        ap.add_argument("--race", action="store_true")
        ap.add_argument("--ksv", default="")
        ap.add_argument("--trajectory", default="")
        ap.add_argument("--ksv-name", default="AI")
        ap.add_argument("--steer-choices", type=int, choices=(3, 4), default=4)
        args = ap.parse_args()

    train_mode = str(getattr(args, "train_mode", "single") or "single")
    models_dir = str(getattr(args, "models_dir", "") or "")
    name = str(getattr(args, "name", "") or getattr(args, "map", "model"))
    setattr(args, "name", name)

    # Resolve base checkpoint for LoRA (or --race)
    base_ckpt = None
    base_name = model_store._normalize_base_name(getattr(args, "base_model", ""))
    if train_mode == "lora" and not getattr(args, "race", False):
        base_path, base_name = _resolve_base_checkpoint(
            getattr(args, "base_model", ""), getattr(args, "init", ""), models_dir=models_dir
        )
        base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        args.base_model = base_name

    # Resolve backbone architecture
    arch = str(getattr(args, "arch", "") or "")
    if not arch:
        if base_ckpt is not None:
            arch = model_registry.infer_arch(base_ckpt)
        elif getattr(args, "init", "") and Path(args.init).is_file():
            arch = model_registry.infer_arch(torch.load(args.init, map_location="cpu", weights_only=False))
        else:
            arch = "pro_137" if train_mode == "base" else "mlp_82"
    args.arch = arch
    spec = model_registry.get_backbone(arch)

    # Resolve model root & output dir (canonical `models/` + `output/` when not packed; flat `pack/runs/<name>` when packed)
    if base.PACKED:
        weight_dir = HERE / "runs" / name
        out_dir = weight_dir
        weight_dir.mkdir(parents=True, exist_ok=True)
    else:
        weight_dir = model_store.resolve_model_dir(name, vars(args), models_dir=models_dir or None, create=True)
        out_dir = model_store.output_dir(name, vars(args), models_dir=models_dir or None, create=True)
    records_path = out_dir / "records"
    records_path.mkdir(parents=True, exist_ok=True)

    device = base.choose_device(getattr(args, "device", "auto"), racing=bool(getattr(args, "race", False)))
    if isinstance(device, tuple):
        device = device[0]
    torch.set_num_threads(max(1, int(getattr(args, "torch_threads", 2) or 2)))
    torch.manual_seed(int(getattr(args, "seed", 1)))
    np.random.seed(int(getattr(args, "seed", 1)))

    cohort = _load_or_build_cohort(args)
    entries = cohort["entries"]
    args.map = entries[0]["track"]
    args.kart = int(entries[0]["kart"])
    args.kart_build = str(entries[0].get("build") or "")
    args.flying_pet = int(entries[0].get("pet") or 0)
    heads = [int(getattr(args, "steer_choices", 4) or 4), *HEADS[1:]]

    # Fast `--race` evaluation path for any registered backbone (single / base / merged LoRA)
    if getattr(args, "race", False):
        ckpt_path = Path(args.init) if getattr(args, "init", "") else (weight_dir / "best.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
        arch = model_registry.infer_arch(ckpt)
        spec = model_registry.get_backbone(arch)
        heads = list(checkpoint_heads(ckpt))
        policy = model_registry.build_policy(arch, heads=heads).to(device)
        policy.load_state_dict(ckpt["policy"], strict=True)
        if spec.is_foundation:
            policy.obs_schema = OBS_SCHEMA_NATIVE if _resolve_use_native_obs(spec, args, ckpt) else OBS_SCHEMA_BRIDGE
        if not int(getattr(args, "window", 0) or 0):
            args.window = int(ckpt_args.get("window") or spec.default_window)
        if getattr(args, "min_repress_ticks", None) is None:
            args.min_repress_ticks = int(ckpt_args.get("min_repress_ticks", spec.min_repress_ticks))
        policy.eval()
        ksv_out = Path(args.ksv) if getattr(args, "ksv", "") else None
        traj_out = Path(args.trajectory) if getattr(args, "trajectory", "") else None
        outcome, sec, prog, did = _eval_one_target(
            policy, spec, entries[0], device, args,
            ksv_path=ksv_out, traj_path=traj_out, driver_name=str(getattr(args, "ksv_name", "AI") or "AI"),
        )
        print(f"RESULT map={entries[0]['track']} laps={entries[0]['laps']} deterministic: outcome={outcome} time={sec:.2f} s progress={prog:.0f} m {did}", flush=True)
        return

    # Build policy and optionally load base weights + inject LoRA
    policy = model_registry.build_policy(arch, heads=heads).to(device)
    lora_cfg: lora_mod.LoRAConfig | None = None
    lora_info: dict | None = None
    resumed_state: dict | None = None
    resume_arg = str(getattr(args, "resume", "") or "").strip()
    resume_path: Path | None = None
    if resume_arg:
        if resume_arg in ("auto", "last", "1", "true"):
            cand_lora = weight_dir / "last_lora.pt"
            cand_full = weight_dir / "last.pt"
            resume_path = cand_lora if (train_mode == "lora" and cand_lora.is_file()) else (cand_full if cand_full.is_file() else None)
        else:
            p = Path(resume_arg)
            if not p.is_file():
                raise FileNotFoundError(f"找不到续训权重文件：{resume_arg}")
            resume_path = p

    base_sha256 = ""
    raw_warmup_arg = int(getattr(args, "lora_warmup_rounds", -1))
    lora_warmup_rounds = (2 if spec.is_foundation else 0) if raw_warmup_arg < 0 else max(0, raw_warmup_arg)
    lora_lr = float(getattr(args, "lora_lr", 5e-4) or 5e-4)
    base_lr = float(getattr(args, "lr", 3e-4) or 3e-4)

    if train_mode == "lora":
        assert base_ckpt is not None
        base_sha256 = lora_mod.compute_state_dict_sha256(base_ckpt["policy"])
        if list(checkpoint_heads(base_ckpt)) != heads:
            heads = list(checkpoint_heads(base_ckpt))
            policy = model_registry.build_policy(arch, heads=heads).to(device)
        policy.load_state_dict(base_ckpt["policy"], strict=True)
        raw_scope = str(getattr(args, "lora_scope", "") or "").strip()
        chosen_scope = raw_scope or ("foundation_track" if spec.is_foundation else "actor_only")
        args.lora_scope = chosen_scope
        lora_cfg = lora_mod.LoRAConfig(
            rank=int(getattr(args, "lora_rank", 16)),
            alpha=float(getattr(args, "lora_alpha", 32.0)),
            dropout=float(getattr(args, "lora_dropout", 0.0)),
            scope=chosen_scope,
        ).validate()
        lora_info = lora_mod.inject_lora(policy, lora_cfg)
        if spec.is_foundation and getattr(policy, "critic", None) is not None and resume_path is None:
            policy.critic.reset_domain_count()
        if resume_path is not None:
            r_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            if "lora_tensors" in r_ckpt:
                lora_mod.load_lora_state(policy, r_ckpt)
                resumed_state = (r_ckpt.get("base_meta") or {}).get("state")
            elif isinstance(r_ckpt.get("state"), dict):
                resumed_state = r_ckpt["state"]
        start_rounds = int((resumed_state or {}).get("rounds", 0))
        if spec.is_foundation:
            init_phase = "warmup" if start_rounds < lora_warmup_rounds else "adapt"
            lora_mod.set_foundation_lora_phase(policy, init_phase)
            optim = torch.optim.AdamW(
                policy.build_optimizer_param_groups(lora_lr, weight_decay=1e-4),
                lr=lora_lr,
                eps=1e-5,
            )
        else:
            optim = torch.optim.AdamW(lora_mod.trainable_parameters(policy), lr=lora_lr, eps=1e-5, weight_decay=1e-4)
    else:
        if spec.is_foundation and hasattr(policy, "set_critic_stem_grad_scale"):
            policy.set_critic_stem_grad_scale(float(getattr(args, "critic_stem_grad_scale", 0.25)))
        if resume_path is not None:
            r_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            policy.load_state_dict(r_ckpt["policy"], strict=True)
            param_groups = (
                policy.build_optimizer_param_groups(base_lr, weight_decay=1e-4)
                if spec.is_foundation and hasattr(policy, "build_optimizer_param_groups")
                else policy.parameters()
            )
            optim = torch.optim.AdamW(param_groups, lr=base_lr, eps=1e-5, weight_decay=1e-4)
            if isinstance(r_ckpt.get("optim"), dict):
                try:
                    optim.load_state_dict(r_ckpt["optim"])
                except Exception:
                    pass
            resumed_state = r_ckpt.get("state") if isinstance(r_ckpt.get("state"), dict) else None
        else:
            if getattr(args, "init", ""):
                init_path, _ = _resolve_base_checkpoint("", args.init, models_dir=models_dir)
                init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
                policy.load_state_dict(init_ckpt["policy"], strict=True)
            param_groups = (
                policy.build_optimizer_param_groups(base_lr, weight_decay=1e-4)
                if spec.is_foundation and hasattr(policy, "build_optimizer_param_groups")
                else policy.parameters()
            )
            optim = torch.optim.AdamW(param_groups, lr=base_lr, eps=1e-5, weight_decay=1e-4)

    # Resolve backend (Warp GPU or Node CPU) and Foundation sensor mode
    schema_hint_ckpt = base_ckpt
    if schema_hint_ckpt is None and resume_path is not None:
        schema_hint_ckpt = r_ckpt if "r_ckpt" in locals() else None
    elif schema_hint_ckpt is None and getattr(args, "init", "") and "init_ckpt" in locals():
        schema_hint_ckpt = init_ckpt
    use_native_obs = _resolve_use_native_obs(spec, args, schema_hint_ckpt)
    if spec.is_foundation:
        policy.obs_schema = OBS_SCHEMA_NATIVE if use_native_obs else OBS_SCHEMA_BRIDGE

    try:
        resolved_backend = warp_backend.resolve_env_backend(
            str(getattr(args, "env_backend", "auto")), device=device, racing=False,
        )
    except ValueError:
        resolved_backend = "node"
    use_warp = resolved_backend == "warp"

    total_envs = int(args.workers) * int(args.envs)
    if use_warp and total_envs < 64 and not any(f in sys.argv for f in ("--envs", "--workers")):
        total_envs = 256
    pool = CohortEnvPool(
        entries=entries,
        total_envs=total_envs,
        max_active_slots=int(getattr(args, "max_active_slots", 4)),
        use_warp=use_warp,
        device=device,
        args=args,
        spec=spec,
        use_native_obs=use_native_obs,
    )

    # Write config.json, cohort_spec.json, and initial manifest.json
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), "utf-8")
    (out_dir / "cohort_spec.json").write_text(json.dumps(cohort, indent=2, ensure_ascii=False), "utf-8")
    cohort_summary = {
        "totalEntries": cohort["totalEntries"],
        "tracksCount": cohort["tracksCount"],
        "kartsCount": cohort["kartsCount"],
        "buildsCount": cohort["buildsCount"],
        "petsCount": cohort["petsCount"],
    }
    manifest_base = {
        "name": name,
        "kind": train_mode,
        "arch": arch,
        "baseModel": base_name if train_mode == "lora" else None,
        "loraConfig": lora_cfg.to_dict() if lora_cfg is not None else None,
        "loraRank": lora_cfg.rank if lora_cfg is not None else None,
        "loraScope": lora_cfg.scope if lora_cfg is not None else None,
        "loraStats": {k: v for k, v in (lora_info or {}).items() if k != "adapted_modules"} if lora_info else None,
        "map": entries[0]["track"],
        "kart": int(entries[0]["kart"]),
        "build": str(entries[0].get("build") or ""),
        "pet": int(entries[0].get("pet") or 0),
        "cohortSummary": cohort_summary,
        "modelDir": model_store.rel_display(weight_dir),
        "outputDir": model_store.rel_display(out_dir),
    }
    model_store.write_manifest(weight_dir, manifest_base)

    B, T, D = pool.total, int(args.rollout), pool.obs_dim
    hint_args = (
        schema_hint_ckpt.get("args")
        if isinstance(schema_hint_ckpt, dict) and isinstance(schema_hint_ckpt.get("args"), dict)
        else {}
    )
    window_len = int(getattr(args, "window", 0) or hint_args.get("window") or spec.default_window)
    gamma = float(getattr(args, "gamma", None) or 0.997)
    lam = float(getattr(args, "lam", None) or 0.95)
    clip = float(getattr(args, "clip", 0.2))
    entropy_coef = float(getattr(args, "entropy", 0.01))
    epochs = int(getattr(args, "epochs", 4))
    minibatch = max(32, min(int(getattr(args, "minibatch", 4096)), B * T))
    eval_every = max(1, int(getattr(args, "eval_every", 10)))
    max_rounds = int(getattr(args, "max_rounds", 0) or 0)
    rotate_every = max(1, int(getattr(args, "rotate_every", 5)))
    eval_targets_n = max(1, min(len(entries), int(getattr(args, "eval_targets", 4))))

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    tee_handle = None
    if not base.PACKED:
        tee_handle = (out_dir / "log.txt").open("a", encoding="utf-8")
        sys.stdout = _TeeStream(orig_stdout, tee_handle)  # type: ignore[assignment]
        sys.stderr = _TeeStream(orig_stderr, tee_handle)  # type: ignore[assignment]

    print(
        f"UNIFIED_TRAIN mode={train_mode} arch={arch} backend={resolved_backend} "
        f"targets={len(entries)} activeSlots={len(pool.slots)} envs={B} rollout={T} obsDim={D} "
        f"modelDir={model_store.rel_display(weight_dir)} outputDir={model_store.rel_display(out_dir)}"
        + (f" base={base_name} loraRank={lora_cfg.rank} trainable={lora_info['trainable_params']}/{lora_info['total_params']}" if lora_cfg and lora_info else ""),
        flush=True,
    )

    csv_path = out_dir / "progress.csv"
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if new_csv:
        csv_writer.writerow([
            "round", "decisions", "hours", "fps", "episode_m_per_s", "episode_m", "fell", "stalled",
            "entropy", "kl", "value_loss", "race_outcome", "race_s", "race_m", "best_s",
        ])
    metrics_path = out_dir / "metrics.jsonl"

    state: dict[str, Any] = {
        "steps": 0,
        "rounds": 0,
        "best": None,
        "farthest_m": 0.0,
        "ret_var": 1.0,
        "ret_count": 1e-4,
        "base_sha256": base_sha256,
        "reward_protocol": "legacy_scalar_pbrs" if spec.is_foundation else "standard",
    }
    if isinstance(resumed_state, dict):
        for k in ("steps", "rounds", "best", "farthest_m", "ret_var", "ret_count"):
            if k in resumed_state:
                state[k] = resumed_state[k]
        print(f"RESUMED from {resume_path} at round={state['rounds']} steps={state['steps']} best={state['best']}", flush=True)
    started = time.time()
    deadline = started + float(args.hours) * 3600.0 if float(args.hours) > 0 else float("inf")

    obs = pool.reset_all()
    if (
        spec.is_foundation
        and train_mode != "lora"
        and resume_path is None
        and not getattr(args, "init", "")
        and hasattr(policy, "veh_normalizer")
        and not bool(policy.veh_normalizer.fitted.item())
    ):
        veh_samples = None
        if use_native_obs and obs.shape[-1] == 9464:
            veh_samples = obs[:, 123:207]
        elif bool(pool.veh_present.any()):
            veh_samples = pool.veh_phys[pool.veh_present]
        if veh_samples is not None:
            uniq_n = torch.unique(torch.round(veh_samples.detach().float().cpu() * 1e6), dim=0).shape[0]
            if uniq_n >= 2:
                policy.veh_normalizer.fit_deduplicated(veh_samples)
    f_hist = SingleFrameHistoryBuffer(B, window=window_len, device=device) if spec.is_foundation else None
    hist = HistoryWindowBuffer(B, window=window_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
    if f_hist is not None:
        win, hvalid = f_hist.reset_all(obs)
    elif hist is not None:
        win, hvalid = hist.reset_all(obs), None
    else:
        win, hvalid = None, None
    returns_acc = torch.zeros(B, dtype=torch.float64, device=device)
    update_norm = (not spec.is_foundation) and ((train_mode != "lora") or bool(getattr(args, "lora_update_norm", False)))
    eval_cursor = 0

    def _stop_requested() -> bool:
        return (weight_dir / "STOP").exists() or (out_dir / "STOP").exists()

    try:
        while not _stop_requested() and time.time() < deadline:
            if max_rounds > 0 and state["rounds"] >= max_rounds:
                break
            round_start = time.time()
            if spec.is_foundation and train_mode == "lora":
                desired_phase = "warmup" if state["rounds"] < lora_warmup_rounds else "adapt"
                if getattr(policy, "_lora_phase", "") != desired_phase:
                    lora_mod.set_foundation_lora_phase(policy, desired_phase)
                    optim = torch.optim.AdamW(
                        policy.build_optimizer_param_groups(lora_lr, weight_decay=1e-4),
                        lr=lora_lr,
                        eps=1e-5,
                    )

            if pool.can_rotate() and state["rounds"] > 0 and state["rounds"] % rotate_every == 0:
                pool.rotation += 1
                pool.load_active_slots(seed_offset=pool.rotation)
                B = pool.total
                obs = pool.reset_all()
                f_hist = SingleFrameHistoryBuffer(B, window=window_len, device=device) if spec.is_foundation else None
                hist = HistoryWindowBuffer(B, window=window_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
                if f_hist is not None:
                    win, hvalid = f_hist.reset_all(obs)
                elif hist is not None:
                    win, hvalid = hist.reset_all(obs), None
                else:
                    win, hvalid = None, None
                returns_acc = torch.zeros(B, dtype=torch.float64, device=device)

            if f_hist is not None:
                f_hist.begin_rollout(T)

            obs_buf = torch.zeros((T, B, D), dtype=torch.float32, device=device)
            win_buf = (
                torch.zeros((T, B, window_len, 53), dtype=torch.float32, device=device)
                if (spec.uses_window and not spec.is_foundation)
                else None
            )
            act_buf = torch.zeros((T, B, 5), dtype=torch.int64, device=device)
            logp_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
            rew_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
            done_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
            val_buf = torch.zeros((T, B, 2) if spec.twin_critic else (T, B), dtype=torch.float32, device=device)
            trunc_buf = torch.zeros_like(val_buf)

            ep_m, ep_s, outcomes = [], [], [0] * 6
            policy.eval()
            for t in range(T):
                obs_buf[t] = obs
                if f_hist is not None:
                    win, hvalid = f_hist.record_step(t)
                elif win_buf is not None and win is not None:
                    win_buf[t] = win
                with torch.no_grad():
                    if spec.is_foundation:
                        act, logp, val = policy.act(
                            obs,
                            win,
                            deterministic=False,
                            veh_phys=pool.veh_phys,
                            veh_present=pool.veh_present,
                            history_valid_frame=hvalid,
                        )
                    elif spec.uses_window:
                        act, logp, val = policy.act(obs, win, deterministic=False)
                    else:
                        act, logp, val = policy.act(obs, deterministic=False)
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = val

                nxt_obs, rew, done, final_obs, summaries = pool.step_all(act)
                for s in summaries:
                    if 0 <= s["outcome"] < 6:
                        outcomes[s["outcome"]] += 1
                    ep_m.append(s["progress"])
                    ep_s.append(s["steps"] * args.repeat * base.TICK_S)

                if spec.is_foundation:
                    # PopArt normalizes original-unit targets directly; remove legacy variance scaling & [-10, 10] clip
                    rew_buf[t] = rew
                else:
                    returns_acc = returns_acc * gamma + rew.to(torch.float64)
                    batch_var = float(returns_acc.var(unbiased=False).item())
                    batch_n = float(B)
                    total_c = state["ret_count"] + batch_n
                    state["ret_var"] = max(1e-4, (state["ret_var"] * state["ret_count"] + batch_var * batch_n) / total_c)
                    state["ret_count"] = total_c
                    scale = math.sqrt(state["ret_var"]) + 1e-8
                    rew_buf[t] = (rew / scale).clamp(-10.0, 10.0)
                done_buf[t] = (done != 0).to(torch.float32)

                trunc_mask = done == 2
                if trunc_mask.any():
                    with torch.no_grad():
                        if spec.is_foundation and f_hist is not None:
                            f_win, f_valid = f_hist.build_final_window(final_obs[trunc_mask], env_mask=trunc_mask)
                            bval = policy.value(
                                final_obs[trunc_mask],
                                f_win,
                                veh_phys=pool.veh_phys[trunc_mask],
                                veh_present=pool.veh_present[trunc_mask],
                                history_valid_frame=f_valid,
                            )
                        elif spec.uses_window and hist is not None and win is not None:
                            f_dyn = final_obs[trunc_mask].to(device).index_select(-1, hist.dyn_idx)
                            f_win = torch.cat([win[trunc_mask, 1:, :], f_dyn.unsqueeze(1)], dim=1)
                            _, _, bval = policy.act(final_obs[trunc_mask], f_win, deterministic=False)
                        else:
                            _, _, bval = policy.act(final_obs[trunc_mask], deterministic=False)
                        trunc_buf[t, trunc_mask] = bval
                returns_acc = torch.where(done != 0, torch.zeros_like(returns_acc), returns_acc)

                obs = nxt_obs
                if f_hist is not None:
                    win, hvalid = f_hist.step(obs, done)
                elif hist is not None:
                    win = hist.step(obs, done)

            with torch.no_grad():
                if spec.is_foundation:
                    last_val = policy.value(
                        obs,
                        win,
                        veh_phys=pool.veh_phys,
                        veh_present=pool.veh_present,
                        history_valid_frame=hvalid,
                    )
                elif spec.uses_window:
                    _, _, last_val = policy.act(obs, win, deterministic=False)
                else:
                    _, _, last_val = policy.act(obs, deterministic=False)

            if spec.twin_critic:
                adv_s, ret_s = _compute_gae_single(rew_buf, done_buf, val_buf[..., 0], last_val[..., 0], trunc_buf[..., 0], 0.995, 0.95)
                adv_l, ret_l = _compute_gae_single(rew_buf, done_buf, val_buf[..., 1], last_val[..., 1], trunc_buf[..., 1], 0.9992, 0.98)
                if spec.is_foundation:
                    # Consensus spec: Actor optimizes purely standardized Long-Head GAE (gamma_L=0.9992, lam_L=0.98)
                    adv = (adv_l - adv_l.mean()) / (adv_l.std() + 1e-8)
                else:
                    adv = 0.35 * ((adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)) + 0.65 * ((adv_l - adv_l.mean()) / (adv_l.std() + 1e-8))
                ret = torch.stack([ret_s, ret_l], dim=-1)
            else:
                adv, ret = _compute_gae_single(rew_buf, done_buf, val_buf, last_val, trunc_buf, gamma, lam)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            flat_obs = obs_buf.reshape(-1, D)
            flat_win = win_buf.reshape(-1, window_len, 53) if win_buf is not None else None
            flat_act = act_buf.reshape(-1, 5)
            flat_logp = logp_buf.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1, 2) if spec.twin_critic else ret.reshape(-1)
            N = flat_obs.shape[0]

            if spec.is_foundation and getattr(policy, "critic", None) is not None:
                # Rescale PopArt head ONCE after original-unit targets are finalized, before PPO epoch 0
                policy.critic.update_popart(flat_ret, optim=optim)
                flat_ret_target = policy.critic.normalize_target(flat_ret)
            else:
                flat_ret_target = flat_ret

            policy.train()
            kls, v_losses, entropies = [], [], []
            stop_early = False
            is_foundation_warmup = spec.is_foundation and getattr(policy, "_lora_phase", "") == "warmup"
            for _ in range(epochs):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, minibatch):
                    idx = perm[start : start + minibatch]
                    if spec.is_foundation and f_hist is not None:
                        env_idx = idx % B
                        mb_win, mb_hvalid = f_hist.gather_windows(idx)
                        if is_foundation_warmup:
                            fobs_mb = policy._coerce_obs(
                                flat_obs[idx],
                                mb_win,
                                veh_phys=pool.veh_phys[env_idx],
                                veh_present=pool.veh_present[env_idx],
                                history_valid_frame=mb_hvalid,
                            )
                            with torch.no_grad():
                                tok_mb, tok_valid_mb, z_mb, _ = policy.actor.encode_tokens(fobs_mb, policy.veh_normalizer)
                            val_norm = policy.critic.forward_normalized(tok_mb.detach(), tok_valid_mb, z_mb.detach())
                            v_loss = (val_norm - flat_ret_target[idx]).pow(2).mean()
                            loss = 0.5 * v_loss
                            optim.zero_grad(set_to_none=True)
                            loss.backward()
                            nn.utils.clip_grad_norm_(lora_mod.trainable_parameters(policy), 0.5)
                            optim.step()
                            kls.append(0.0)
                            v_losses.append(float(v_loss.item()))
                            entropies.append(0.0)
                            continue
                        new_logp, ent, val = policy.evaluate(
                            flat_obs[idx],
                            mb_win,
                            flat_act[idx],
                            veh_phys=pool.veh_phys[env_idx],
                            veh_present=pool.veh_present[env_idx],
                            history_valid_frame=mb_hvalid,
                            return_normalized_value=True,
                        )
                    elif spec.uses_window and flat_win is not None:
                        new_logp, ent, val = policy.evaluate(flat_obs[idx], flat_win[idx], flat_act[idx])
                    else:
                        new_logp, ent, val = policy.evaluate(flat_obs[idx], flat_act[idx])
                    log_ratio = (new_logp - flat_logp[idx]).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()
                    kl = ((ratio - 1.0) - log_ratio).mean()
                    if float(getattr(args, "max_kl", 0.03)) > 0 and float(kl.item()) > float(getattr(args, "max_kl", 0.03)) * 1.5:
                        stop_early = True
                        break
                    mb_adv = flat_adv[idx]
                    pg_loss = -torch.min(ratio * mb_adv, ratio.clamp(1.0 - clip, 1.0 + clip) * mb_adv).mean()
                    if spec.is_foundation:
                        v_loss = (val - flat_ret_target[idx]).pow(2).mean()
                    else:
                        v_loss = 0.5 * (val - flat_ret_target[idx]).pow(2).mean()
                    loss = pg_loss + 0.5 * v_loss - entropy_coef * ent.mean()
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        lora_mod.trainable_parameters(policy) if train_mode == "lora" else policy.parameters(), 0.5
                    )
                    optim.step()
                    kls.append(float(kl.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent.mean().item()))
                if stop_early:
                    break

            # P0 fix: update running observation statistics AFTER PPO epochs so epoch-0 ratio == 1.0
            if update_norm:
                policy.update_norm(obs_buf.reshape(-1, D))

            state["steps"] += T * B
            state["rounds"] += 1
            round_s = max(1e-6, time.time() - round_start)
            fps = T * B / round_s
            hours = (time.time() - started) / 3600.0
            mean_ep_m = float(np.mean(ep_m)) if ep_m else 0.0
            speed = float(np.sum(ep_m) / max(np.sum(ep_s), 1e-6)) if ep_m else 0.0
            episodes = max(1, len(ep_m))
            avg_ent = float(np.mean(entropies)) if entropies else 0.0
            avg_kl = float(np.mean(kls)) if kls else 0.0
            avg_vl = float(np.mean(v_losses)) if v_losses else 0.0

            row = [
                state["rounds"], state["steps"], f"{hours:.3f}", f"{fps:.0f}", f"{speed:.2f}", f"{mean_ep_m:.0f}",
                f"{outcomes[2] / episodes:.2f}", f"{(outcomes[3] + outcomes[4]) / episodes:.2f}",
                f"{avg_ent:.3f}", f"{avg_kl:.4f}", f"{avg_vl:.4f}",
            ]
            line = (
                f"round {state['rounds']:4d} decisions={state['steps'] / 1e6:6.2f}M fps={fps:6.0f} "
                f"speed={speed * 3.6:5.1f} km/h episode={mean_ep_m:5.0f} m entropy={avg_ent:.2f} kl={avg_kl:.4f}"
            )

            if state["rounds"] % eval_every == 0 or (max_rounds > 0 and state["rounds"] == max_rounds):
                _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "last")
                shutil.copyfile(weight_dir / "last.pt", weight_dir / "eval.pt")
                policy.eval()
                if len(entries) == 1:
                    pending_ksv = records_path / f".pending-{state['rounds']}.ksv"
                    pending_traj = records_path / f".pending-{state['rounds']}-fingering.json"
                    outcome, sec, prog, did = _eval_one_target(
                        policy, spec, entries[0], device, args,
                        ksv_path=pending_ksv, traj_path=pending_traj, driver_name=f"R{state['rounds']}",
                    )
                    improved = outcome == "finished" and (state["best"] is None or sec < state["best"])
                    if improved:
                        state["best"] = sec
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                        if pending_ksv.is_file():
                            final_ksv = records_path / f"{state['rounds']:05d}-{sec:.3f}s.ksv"
                            pending_ksv.replace(final_ksv)
                            shutil.copyfile(final_ksv, out_dir / "best.ksv")
                        if pending_traj.is_file():
                            final_traj = records_path / f"{state['rounds']:05d}-{sec:.3f}s-fingering.json"
                            pending_traj.replace(final_traj)
                            shutil.copyfile(final_traj, out_dir / "best_fingering.json")
                    else:
                        pending_ksv.unlink(missing_ok=True)
                        pending_traj.unlink(missing_ok=True)
                    if prog > state.get("farthest_m", 0.0):
                        state["farthest_m"] = prog
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "farthest")
                    row += [outcome, f"{sec:.2f}", f"{prog:.0f}", state["best"] or ""]
                    line += f"\nRACE round={state['rounds']} hours={hours:.2f} {outcome} {sec:.2f} s ({prog:.0f} m) {did} | best={state['best']}"
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({
                            "round": state["rounds"], "hours": round(hours, 4), "mode": train_mode,
                            "target": entries[0]["key"], "outcome": outcome, "seconds": round(sec, 3),
                            "progress": round(prog, 1), "best": state["best"],
                        }, ensure_ascii=False) + "\n")
                else:
                    eval_batch = [entries[(eval_cursor + i) % len(entries)] for i in range(eval_targets_n)]
                    eval_cursor += eval_targets_n
                    per_target = []
                    for tgt in eval_batch:
                        out_t, sec_t, prog_t, did_t = _eval_one_target(policy, spec, tgt, device, args)
                        per_target.append({"key": tgt["key"], "track": tgt["track"], "kart": tgt["kart"], "pet": tgt.get("pet", 0),
                                           "outcome": out_t, "seconds": round(sec_t, 3), "progress": round(prog_t, 1)})
                        line += f"\nEVAL_TARGET {tgt['track']} k{tgt['kart']} pet={tgt.get('pet', 0)} {out_t} {sec_t:.2f} s ({prog_t:.0f} m)"
                    finished_list = [r for r in per_target if r["outcome"] == "finished"]
                    mean_prog = float(np.mean([r["progress"] for r in per_target]))
                    all_fin = len(finished_list) == len(per_target)
                    summary_outcome = "finished" if all_fin else "truncated"
                    summary_sec = float(np.mean([r["seconds"] for r in finished_list])) if finished_list else float(np.mean([r["seconds"] for r in per_target]))
                    improved = (all_fin and (state["best"] is None or summary_sec < state["best"])) or (
                        state["best"] is None and mean_prog > state.get("farthest_m", 0.0)
                    )
                    if all_fin and (state["best"] is None or summary_sec < state["best"]):
                        state["best"] = round(summary_sec, 3)
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                    elif mean_prog > state.get("farthest_m", 0.0):
                        state["farthest_m"] = mean_prog
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "farthest")
                        if not (weight_dir / "best.pt").is_file():
                            _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                    row += [summary_outcome, f"{summary_sec:.2f}", f"{mean_prog:.0f}", state["best"] or ""]
                    line += (
                        f"\nRACE round={state['rounds']} hours={hours:.2f} {summary_outcome} {summary_sec:.2f} s "
                        f"({mean_prog:.0f} m) finish_rate={len(finished_list)}/{len(per_target)} | best={state['best']}"
                    )
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({
                            "round": state["rounds"], "hours": round(hours, 4), "mode": train_mode,
                            "finishRate": len(finished_list) / len(per_target), "meanProgress": round(mean_prog, 1),
                            "best": state["best"], "targets": per_target,
                        }, ensure_ascii=False) + "\n")

                model_store.write_manifest(weight_dir, {
                    **manifest_base,
                    "rounds": state["rounds"],
                    "steps": state["steps"],
                    "bestSeconds": state["best"],
                    "farthestM": round(float(state.get("farthest_m", 0.0)), 1),
                })
            else:
                row += ["", "", "", state["best"] or ""]

            csv_writer.writerow(row)
            csv_file.flush()
            print(line, flush=True)
    finally:
        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "last")
        model_store.write_manifest(weight_dir, {
            **manifest_base,
            "rounds": state["rounds"],
            "steps": state["steps"],
            "bestSeconds": state["best"],
        })
        csv_file.close()
        pool.close()
        print(f"RESULT stopped after {state['steps']} decisions, {state['rounds']} rounds, best race {state['best']} s", flush=True)
        if tee_handle is not None:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            try:
                tee_handle.close()
            except OSError:
                pass


if __name__ == "__main__":
    main()
