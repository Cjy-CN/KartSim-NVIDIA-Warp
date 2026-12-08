#!/usr/bin/env python3
"""CLI-friendly backend training, inspection, LoRA merging, and evaluation interface for KartSim.

Designed for both interactive terminal usage and automated scripts/CI/headless servers
without requiring `panel.py` or `farm.py` to be running (with optional `--dispatch` to
submit jobs to a running local `farm.py` hub).

Examples:
  python kart_train.py catalog pets --search 飞龙
  python kart_train.py single --track village_R01 --kart 0 --pet 1 --arch mlp_82 --hours 1
  python kart_train.py base --name pro_v1 --arch pro_137 --tracks village_R01,forest_I02 --karts 0 --build-presets stock,full_max --pets 0,1 --hours 4
  python kart_train.py lora --base pro_v1 --name r01_pet1 --track village_R01 --kart 0 --pet 1 --rank 16 --hours 1.5
  python kart_train.py merge-lora --base pro_v1 --lora r01_pet1 --out merged.pt
  python kart_train.py eval --model pro_v1/loras/r01_pet1 --ksv run.ksv --fingering run_keys.json
  python kart_train.py models list
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
ROOT = WEBCLONE.parent
for _p in (HERE, WEBCLONE, WEBCLONE / "farm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cohort_builder
import config
import fingering
import flying_pet
import frequency
import kart_build
import lora as lora_mod
import model_registry
import model_store
import newmap
import race_options
import train_unified

POPULAR_SPEED_TRACKS = (
    "village_R01",
    "village_R02",
    "forest_R01",
    "forest_I02",
    "desert_R01",
    "ice_R01",
    "mine_R01",
    "northeu_R01",
)

LORA_SCOPE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "foundation_track",
        "compatibleWith": ["foundation_base", "foundation_xl"],
        "label": "Foundation 赛道冲榜预设",
        "whenToUse": "目标车型/飞宠与底模已见分布相近，专注单图或少量赛道冲榜时首选（自带前 2 轮 Critic PopArt 独立暖机）。",
        "modules": "全层 attn.{q,k,v,out}_proj (r=16) + 后半层 SwiGLU FFN (r=16) + actor.action_head (r_eff=13)",
    },
    {
        "id": "foundation_full_adapt",
        "compatibleWith": ["foundation_base", "foundation_xl"],
        "label": "Foundation 跨世代车/新改装/新飞宠全适配预设",
        "whenToUse": "换上底模未见过的新世代车型、特殊魔方满改或强力新飞宠，需要校准滑移率/氮气时长/加速度响应时使用。",
        "modules": "foundation_track 全部层 + 全层物理条件 FiLM (r=8) + actor.physics_encoder.last (r=8)",
    },
    {
        "id": "actor_only",
        "compatibleWith": ["pro_137", "pro_137_xl", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "通用仅策略主干适配",
        "whenToUse": "Pro / 宽 MLP 底模微调默认推荐，保留底模价值几何，抗遗忘与抗过拟合最稳。",
        "modules": "策略特征与主干 Linear/Conv1d 层（不含最终动作输出头与价值分支）",
    },
    {
        "id": "actor_and_heads",
        "compatibleWith": ["pro_137", "pro_137_xl", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "通用策略 + 动作输出头适配",
        "whenToUse": "Pro / MLP 底模迁移到操作节奏差异较大的赛道或车型时使用。",
        "modules": "全部策略分支及最终动作输出头",
    },
    {
        "id": "all",
        "compatibleWith": ["pro_137", "pro_137_xl", "mlp_82_wide", "mlp_82", "foundation_base", "foundation_xl"],
        "label": "全网络注入适配",
        "whenToUse": "Pro / MLP 底模跨度极大（如个人赛底模迁组队赛或全新规则）时使用，表达力最强。",
        "modules": "Actor + Critic 全部 Linear/Conv1d 层",
    },
)

BACKBONE_ADVICE: dict[str, str] = {
    "foundation_base": "主力底模首选（8GB 显存友好）：9464维原生双层 BEV + 84维成车/飞宠物理条件 + 32帧历史 + PopArt 双头价值",
    "foundation_xl": "旗舰大规模底模（建议 ≥16GB 显存）：56.6M 参数，适合 20+ 赛道 × 多世代车 × 多飞宠长时预训练",
    "pro_137": "高吞吐纯竞速底模：无 BEV 射线开销，采样极快，适合常规平面竞速图快速预训练",
    "pro_137_xl": "大容量 137 维底模：768/1024 宽残差主干，适合无立交/断桥需求的批量竞速预训练",
    "mlp_82_wide": "网页离线 AI 司机兼容底模：512×3 Tanh，唯一支持多图预训练且能直接导出 live-policy 实时接管",
    "mlp_82": "经典单图轻量网络：推理极快，适合零基础单图快练并导出网页离线 AI 司机",
}

STRATEGY_GUIDE_DATA: dict[str, Any] = {
    "modes": {
        "title": "一、三种训练模式怎么选（Single vs Base vs LoRA）",
        "items": [
            "1. [LoRA 微调 · 日常冲榜首选] 只要手头已有同规则（个人/组队、同速度档位）底模，优先跑 `lora`：继承底模路线前瞻、漂移出弯与双层 BEV 避障先验，0.5–2 小时即可收敛，并同步导出轻量 *_lora.pt 与合并完整 best.pt。",
            "2. [底模训练 · 一次投入长期复用] 需要跨赛道、跨世代车、跨改装与 126 只飞宠建立通用驾驶底座时跑 `base`（4–24 小时，支持 `--resume auto` 随时断点续训）。",
            "3. [单图专训 · 零底座或网页实时 AI 司机] 尚无可用底模只想快速练 1 张图，或必须导出 `mlp_82` / `mlp_82_wide` 到网页端“游戏本体 / AI 司机”实时开跑时跑 `single`。",
        ],
    },
    "base": {
        "title": "二、底模（Base Model）架构与训练矩阵配比策略",
        "items": [
            "1. [骨干架构] 8GB 显存主力推荐 `--arch foundation_base`（18.1M，9464维原生双层 BEV + 84维车宠物理条件）；≥16GB 显存且组合数 ≥50 推荐 `--arch foundation_xl`（56.6M）；追求极致采样速度且无需多层立体感知可选 `pro_137`；需网页实时 AI 司机导出选 `mlp_82_wide`。",
            "2. [赛道选择：机制互补胜过堆数量] 推荐 6–16 张覆盖四类机制的代表图：常规高速弯（village_R01/R02）+ 分叉近道（forest_I02）+ 多层立交/导轨/路面指令（mine_R01）+ 动态机关（factory_I07）。",
            "3. [车型与改装：双端点锚定] 车型推荐 `--karts-preset generations`（覆盖练习车与跨代物理包络），改装选 `--build-presets stock,full_max` 两端锚点即可让 84 维物理编码器学会平滑插值（注意：Foundation 底模至少包含 ≥2 种不同车/改/宠物理组合，才能在开训时自动拟合 VehPhysNormalizer）。",
            "4. [飞宠与槽位轮换] 飞宠选 `0`（无飞宠）+ 3–5 只代表加成飞宠即可，无需全选 126 只导致笛卡尔爆炸；8GB 显存建议 `--max-active-slots 4 --rotate-every 5`，≥16GB 显存可设 6–8 槽位。",
        ],
    },
    "lora": {
        "title": "三、LoRA 微调预设（Scope）与超参选择策略",
        "items": [
            "1. [Foundation 底模：单图冲榜] 目标车/宠与底模相近时选 `--scope foundation_track`（默认）：仅训练全层 QKVO + 后半层 SwiGLU + 动作头（r=16, α=32，~1MB FP16），前 2 轮自动冻结 Actor 独立暖机 Critic PopArt 价值尺度，彻底防止新图回报冲垮策略。",
            "2. [Foundation 底模：新车/新改装/新飞宠迁移] 换用底模未见过的新世代车、特殊魔方改装或强力新飞宠时选 `--scope foundation_full_adapt`：额外放开全层物理条件 FiLM 与车参编码末层（r=8, α=16），专门校准漂移滑移率与加速曲线。",
            "3. [Pro / 宽 MLP 底模] 默认推荐 `--scope actor_only`（最稳抗遗忘）；操作节奏变化大选 `actor_and_heads`；规则跨度极大选 `all`。",
            "4. [Rank / 学习率 / 规则对齐] 单目标冲榜用默认 `--rank 16 --alpha 32 --lr 5e-4`（0.5–2h）；极近域精修压细节用 `--rank 8 --lr 3e-4`；小批量多目标微调（3–5 图）用 `--rank 32 --alpha 64 --lr 3e-4`。微调的比赛模式（个人/组队）与速度档位应与底模保持一致。",
        ],
    },
}

CLI_TOP_EPILOG = """选型速查（详细手册请运行 `python kart_train.py guide`）：
  • 日常单图冲榜 / 新车飞宠适配 ──> 已有同规则底模时首选 `lora`（0.5–2h，双产出 *_lora.pt + 合并 best.pt）
  • 跨图跨车飞宠通用底座预训练 ──> 推荐 `base --arch foundation_base`（8GB显存）或 `foundation_xl`（≥16GB显存）
  • 无底模单图直练 / 网页AI司机 ─> 用 `single --arch mlp_82`（兼容网页实时接管）或 `pro_137`
"""

CLI_BASE_EPILOG = """底模选型与配比建议：
  • 骨干架构：主力推荐 `--arch foundation_base`（18.1M，9464维双层 BEV + 84维车宠物理条件，8GB 显存友好）；
              ≥16GB 显存大规模矩阵选 `foundation_xl`（56.6M）；纯平面高吞吐选 `pro_137`；需网页 AI 司机导出选 `mlp_82_wide`。
  • 赛道配比：选 6–16 张机制互补图（常规弯 village_R01 + 分叉近道 forest_I02 + 立交导轨 mine_R01 + 动态机关 factory_I07）。
  • 车改飞宠：`--karts-preset generations --build-presets stock,full_max --pets 0,1,12`（用原装+满改双端点锚定物理空间；
              Foundation 底模请确保 ≥2 种不同车/改/宠组合，以便开训自动拟合 84 维车参归一化器）。
  • 显存轮换：8GB 显存建议 `--max-active-slots 4 --rotate-every 5`；≥16GB 显存可设 `--max-active-slots 8`。
"""

CLI_LORA_EPILOG = """LoRA 微调选型建议：
  • Foundation 底模 (`foundation_base` / `foundation_xl`)：
      - `--scope foundation_track`（默认，单图冲榜首选）：车/宠与底模相近时用，自带 2 轮 Critic PopArt 暖机防崩塌。
      - `--scope foundation_full_adapt`（跨代新车/新改装/新飞宠首选）：额外微调全层物理 FiLM + 车参编码末层 (r=8)。
  • Pro / 宽 MLP 底模 (`pro_137` / `mlp_82_wide`)：
      - 默认 `--scope actor_only` 最稳抗过拟合；跨度较大选 `actor_and_heads` 或 `all`。
  • 秩与学习率：单目标冲榜 `--rank 16 --alpha 32 --lr 5e-4`（0.5–2h）；近域精修 `--rank 8 --lr 3e-4`；多目标 `--rank 32 --lr 3e-4`。
  • 规则一致性：请保持 `--mode`（个人/组队）与 `--speed-version/--speed-tier` 与底模训练时一致。
"""

CLI_SINGLE_EPILOG = """单图专训选型建议：
  • 若已有同规则底模，改用 `python kart_train.py lora --base <底模名> ...` 通常能快 3–5 倍达到更高成绩。
  • 若需将模型导入网页端“游戏本体 / AI 司机”实时开跑，请保持 `--arch mlp_82` 或 `--arch mlp_82_wide`。
  • 若仅需离线刷最快权威 `.ksv` 回放与标准指法 `.json`，可选 `--arch pro_137` 或 `--arch foundation_base`。
"""


def _base_strategy_tips(arch: str, cohort: dict[str, Any]) -> list[str]:
    tips: list[str] = []
    distinct_veh = len({(e["kart"], e.get("build", ""), e.get("pet", 0)) for e in cohort.get("entries", [])})
    if arch == "mlp_82":
        tips.append("当前底模选择了轻量 mlp_82 (0.18M)，多图泛化容量有限；建议改用 `--arch foundation_base` 或 `--arch mlp_82_wide`。")
    elif arch.startswith("foundation_") and distinct_veh < 2:
        tips.append("当前 Foundation 底模仅有 1 种车/改/宠物理组合；建议传入 `--build-presets stock,full_max` 或多辆车型（≥2 种物理配置）以激活 84 维车参归一化器自动拟合。")
    elif arch.startswith("foundation_"):
        tips.append(f"已启用 {arch} 原生 9464 维双层 BEV + {distinct_veh} 种车宠物理签名自动归一化。")
    else:
        tips.append(f"当前使用 {arch}；若赛道含多层立交/断桥或需跨世代新车/飞宠条件泛化，推荐 `--arch foundation_base`。")
    return tips


def _lora_strategy_tips(arch: str, scope: str, rank: int, target_count: int) -> list[str]:
    tips: list[str] = []
    if arch.startswith("foundation_"):
        if scope == "foundation_track":
            tips.append("已选 Foundation 赛道冲榜预设 (foundation_track)：前 2 轮将自动冻结 Actor 暖机校准 PopArt 价值头；若目标使用了底模未见过的新世代车/飞宠，可改用 `--scope foundation_full_adapt`。")
        elif scope == "foundation_full_adapt":
            tips.append("已选 Foundation 跨车/飞宠全适配预设 (foundation_full_adapt)：同步微调全层物理 FiLM 与车参编码末层 (r=8)，适合新世代车/新改装/新飞宠迁移。")
        else:
            tips.append(f"当前 Foundation 底模使用了通用 scope={scope}；通常更推荐专属 `--scope foundation_track` 或 `foundation_full_adapt`。")
    else:
        tips.append(f"当前 {arch} 底模使用 scope={scope}, r={rank}；请确保比赛模式与速度档位与底模一致。")
    if target_count > 1 and rank < 16:
        tips.append(f"当前为多目标 LoRA（{target_count} 组）且 rank={rank} 偏小，建议提升至 `--rank 16` 或 `--rank 32`。")
    return tips


def _split_csv(raw: str | list | tuple | None) -> list[str]:
    return train_unified._split_csv(raw)


def _emit(payload: Any, as_json: bool, lines: list[str] | None = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if lines:
        for line in lines:
            print(line)


def _load_json_config(path_str: str) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"找不到配置文件：{path_str}")
    data = json.loads(p.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 JSON 对象：{path_str}")
    return data


def _merge_config(ns: argparse.Namespace, cfg: dict[str, Any], explicit_flags: set[str]) -> argparse.Namespace:
    """Apply JSON config values only for fields not explicitly passed on the command line."""
    for key, val in cfg.items():
        attr = key.replace("-", "_")
        if attr in explicit_flags:
            continue
        if hasattr(ns, attr):
            setattr(ns, attr, val)
    return ns


def _explicit_dests(argv: list[str], parser: argparse.ArgumentParser) -> set[str]:
    dests: set[str] = set()
    option_map: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            option_map[opt] = action.dest
    for token in argv:
        if not token.startswith("-"):
            continue
        key = token.split("=", 1)[0]
        if key in option_map:
            dests.add(option_map[key])
    return dests


def _tracks_for_preset(preset: str, trainable: dict[str, dict]) -> list[str]:
    by_lower = {k.lower(): k for k in trainable}
    if preset == "popular_speed":
        chosen = [by_lower[t.lower()] for t in POPULAR_SPEED_TRACKS if t.lower() in by_lower]
        if chosen:
            return chosen
        return sorted(trainable.keys())[:8]
    if preset == "all_speed":
        speed = [
            tid for tid, row in sorted(trainable.items())
            if not row.get("virtual")
            and (
                newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")) == "竞速"
                or str(row.get("gameType") or "").lower() in ("speed", "r", "0")
            )
        ]
        return speed or sorted(trainable.keys())
    if preset == "all_trainable":
        return sorted(trainable.keys())
    raise ValueError(f"未知的赛道预设：{preset}")


def _karts_for_preset(preset: str, valid_karts: dict[int, dict]) -> list[int]:
    if preset == "popular":
        chosen = [0]
        for kid in sorted(valid_karts):
            if kid != 0 and len(chosen) < 6:
                chosen.append(kid)
        return chosen
    if preset == "generations":
        chosen = [0]
        seen_grades: set[Any] = set()
        for kid, row in sorted(valid_karts.items()):
            if kid == 0:
                continue
            g = row.get("grade")
            if g is not None and g not in seen_grades:
                seen_grades.add(g)
                chosen.append(kid)
        return chosen
    raise ValueError(f"未知的车型预设：{preset}")


def _resolve_model_target(ref: str, which: str = "best", models_dir: str = "") -> tuple[Path, Path, dict]:
    """Resolve a model reference (`<name>`, `<base>/loras/<lora>`, or `.pt` path) -> (ckpt_path, model_dir, manifest)."""
    raw = str(ref or "").strip()
    if not raw:
        raise ValueError("必须指定 --model 模型名或 .pt 路径。")
    p = Path(raw)
    if p.is_file():
        mdir = p.parent
        return p, mdir, model_store.read_manifest(mdir)

    root = model_store.current_models_root(models_dir or None)
    norm = raw.replace("\\", "/").strip("/")
    mdir: Path | None = None
    if "/loras/" in norm:
        base_part, lora_part = norm.split("/loras/", 1)
        cand = root / model_store.safe_name(base_part) / "loras" / model_store.safe_name(lora_part)
        if cand.is_dir():
            mdir = cand
    if mdir is None:
        mdir = model_store.resolve_model_dir(norm, models_dir=models_dir or None, create=False)
    if not mdir.is_dir():
        raise FileNotFoundError(f"找不到模型目录：{ref}（搜索根目录：{root}）")

    filenames = [f"{which}.pt", "best.pt", "last.pt"] if which in ("best", "last") else [f"{which}.pt"]
    for fn in filenames:
        cand = mdir / fn
        if cand.is_file():
            return cand, mdir, model_store.read_manifest(mdir)
    raise FileNotFoundError(f"模型目录 {mdir} 中找不到权重文件（期望 {filenames[0]}）。")


def _scan_all_models(models_dir: str = "", kind_filter: str = "all") -> list[dict[str, Any]]:
    root = model_store.current_models_root(models_dir or None)
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        summary = model_store._summarize_model_dir(child, models_dir=models_dir or None)
        if summary:
            summary["id"] = summary["name"]
            if kind_filter == "all" or summary["kind"] == kind_filter:
                rows.append(summary)
        loras_dir = child / "loras"
        if loras_dir.is_dir():
            for lchild in sorted(loras_dir.iterdir()):
                if not lchild.is_dir() or lchild.name.startswith("."):
                    continue
                lsum = model_store._summarize_model_dir(lchild, models_dir=models_dir or None)
                if lsum:
                    lsum["kind"] = "lora"
                    lsum["baseModel"] = child.name
                    lsum["id"] = f"{child.name}/loras/{lsum['name']}"
                    if kind_filter == "all" or kind_filter == "lora":
                        rows.append(lsum)
    return sorted(rows, key=lambda r: -(r.get("updatedAt") or 0))


def _dispatch_to_farm(job_name: str, train_args: list[str], tracks: list[str], machine: str = "",
                      extra_pack_files: dict[str, bytes] | None = None) -> dict[str, Any]:
    import farm

    data = farm.ask({"cmd": "status"})
    chosen = machine
    if not chosen:
        for wname, record in (data.get("workers") or {}).items():
            if record.get("approved") and not record.get("retired"):
                chosen = wname
                break
    if not chosen:
        raise RuntimeError("未找到可用的 farm worker，请先启动 farm/worker 或去掉 --dispatch 直接前台运行。")
    farm.PACK.mkdir(parents=True, exist_ok=True)
    for rel, raw in (extra_pack_files or {}).items():
        (farm.PACK / rel).write_bytes(raw)
    farm.pack(tracks)
    farm.ask({"cmd": "submit", "worker": chosen, "job": job_name, "args": train_args})
    return {"dispatched": True, "worker": chosen, "job": job_name, "args": train_args}


def _cmd_catalog(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    kw = (args.search or "").strip().lower()
    limit = int(args.limit or 0)

    if args.what == "tracks":
        rows = [
            {
                "track": tid,
                "name": str(row.get("name") or tid),
                "kind": newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")),
                "laps": int(row.get("laps") or 2),
            }
            for tid, row in sorted(trainable.items())
            if not kw or kw in f"{tid} {row.get('name', '')}".lower()
        ]
        if limit > 0:
            rows = rows[:limit]
        lines = [f"可训练赛道（{len(rows)} 条）："] + [
            f"  {r['track']:<24} {r['name']:<20} {r['kind']} · {r['laps']}圈" for r in rows
        ]
        _emit({"kind": "tracks", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "karts":
        rows = []
        for kid, row in sorted(valid_karts.items()):
            text = f"{kid} {row.get('name', '')}".lower()
            if kw and kw not in text:
                continue
            able = kart_build.kart_capability(newmap.CLIENT, kid, row.get("grade"), row.get("name", ""))
            rows.append({
                "id": kid,
                "name": row.get("name") or f"车型 {kid}",
                "grade": row.get("grade"),
                "buildable": bool(able),
                "parts": able.get("parts") if able else None,
                "cube": bool(able.get("cube")) if able else False,
            })
        if limit > 0:
            rows = rows[:limit]
        lines = [f"可用车型（{len(rows)} 辆）："] + [
            f"  #{r['id']:<6} {r['name']:<24} grade={r['grade']} parts={r['parts'] or '-'} cube={'yes' if r['cube'] else 'no'}"
            for r in rows
        ]
        _emit({"kind": "karts", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "pets":
        try:
            flying_pet.ensure_catalog(newmap.CLIENT, config.BENCH)
        except (OSError, RuntimeError):
            pass
        rows = [{"id": 0, "name": "无飞宠（默认）", "summary": "不佩戴飞宠，保持原物理", "stats": {}}]
        rows.extend(flying_pet.entries(newmap.CLIENT))
        if kw:
            rows = [r for r in rows if kw in f"{r['id']} {r['name']} {r.get('summary', '')}".lower()]
        if limit > 0:
            rows = rows[:limit]
        lines = [f"飞宠目录（{len(rows)} 项，含 0=无飞宠）："] + [
            f"  #{r['id']:<5} {r['name']:<22} {r.get('summary', '')}" for r in rows
        ]
        _emit({"kind": "pets", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "backbones":
        rows = []
        for r in model_registry.list_backbones():
            item = {**r, "selectionAdvice": BACKBONE_ADVICE.get(r["id"], "")}
            if kw and kw not in f"{item['id']} {item['label']} {item['description']} {item['selectionAdvice']}".lower():
                continue
            rows.append(item)
        lines = [f"已注册骨干架构（{len(rows)} 种）："] + [
            f"  {r['id']:<16} obs={r['obsDim']:<4} {r['label']} — {r['description']}\n"
            f"    └─ 选型建议：{r['selectionAdvice']}"
            for r in rows
        ]
        _emit({"kind": "backbones", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "lora-scopes":
        rows = [
            dict(s) for s in LORA_SCOPE_CATALOG
            if not kw or kw in f"{s['id']} {s['label']} {s['whenToUse']} {s['modules']}".lower()
        ]
        lines = [f"LoRA 注入范围预设（{len(rows)} 种）："] + [
            f"  {r['id']:<23} {r['label']}\n"
            f"    ├─ 适用时机：{r['whenToUse']}\n"
            f"    └─ 注入模块：{r['modules']}（兼容：{', '.join(r['compatibleWith'])}）"
            for r in rows
        ]
        _emit({"kind": "lora-scopes", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    if args.what == "presets":
        rows = cohort_builder.list_build_presets()
        if kw:
            rows = [r for r in rows if kw in f"{r['id']} {r['label']} {r['description']}".lower()]
        lines = [f"车库改装预设（{len(rows)} 种）："] + [
            f"  {r['id']:<16} {r['label']:<10} — {r['description']}" for r in rows
        ]
        _emit({"kind": "presets", "count": len(rows), "items": rows}, args.json, lines)
        return 0

    raise ValueError(f"未知的目录类型：{args.what}")


def _cmd_guide(args: argparse.Namespace) -> int:
    topic = str(getattr(args, "topic", "all") or "all")
    keys = ("modes", "base", "lora") if topic == "all" else (topic,)
    payload = {k: STRATEGY_GUIDE_DATA[k] for k in keys}
    lines = ["KartSim 底模与 LoRA 训练选型策略指南", "=" * 44]
    for k in keys:
        sec = STRATEGY_GUIDE_DATA[k]
        lines.append(f"\n{sec['title']}")
        for item in sec["items"]:
            lines.append(f"  {item}")
    lines.append("\n提示：运行 `python kart_train.py catalog backbones` 或 `catalog lora-scopes` 可查看架构与 LoRA 档位清单。")
    _emit({"topic": topic, "sections": payload}, args.json, lines)
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    if args.models_action == "list":
        rows = _scan_all_models(args.models_dir, kind_filter=args.kind)
        lines = [f"模型仓库（共 {len(rows)} 个，根目录：{model_store.current_models_root(args.models_dir or None)}）："]
        for r in rows:
            ckpts = [
                lbl for flag, lbl in (
                    ("hasBest", "best.pt"), ("hasLast", "last.pt"),
                    ("hasBestLora", "best_lora.pt"), ("hasLastLora", "last_lora.pt"),
                ) if r.get(flag)
            ]
            best_txt = f"best={r['bestSeconds']}s" if r.get("bestSeconds") is not None else "best=-"
            base_txt = f" base={r['baseModel']} r={r.get('loraRank') or '?'}" if r["kind"] == "lora" else ""
            lines.append(
                f"  [{r['kind']:<6}] {r['id']:<34} arch={r['arch']:<11}{base_txt} {best_txt:<14} "
                f"weights=[{','.join(ckpts)}] dir={r['modelDir']}"
            )
        _emit({"modelsRoot": str(model_store.current_models_root(args.models_dir or None)), "count": len(rows), "models": rows}, args.json, lines)
        return 0

    if args.models_action == "info":
        if not args.name:
            raise ValueError("请提供模型名（如 `models info my_base` 或 `models info my_base/loras/my_lora`）。")
        ckpt, mdir, manifest = _resolve_model_target(args.name, which="best", models_dir=args.models_dir)
        out = (mdir / "output") if (mdir / "output").is_dir() else mdir
        summary = model_store._summarize_model_dir(mdir, models_dir=args.models_dir or None) or {}
        ckpt_info = model_registry.inspect_checkpoint(ckpt)
        loras = model_store.list_loras_for_base(mdir.name, models_dir=args.models_dir or None) if summary.get("kind") != "lora" else []
        payload = {
            "summary": summary,
            "checkpoint": str(ckpt),
            "checkpointInfo": ckpt_info,
            "manifest": manifest,
            "outputFiles": sorted(p.name for p in out.iterdir()) if out.is_dir() else [],
            "loras": loras,
        }
        lines = [
            f"模型：{summary.get('name', mdir.name)}（类型：{summary.get('kind', 'single')}，架构：{ckpt_info.get('arch')}）",
            f"  模型目录：{model_store.rel_display(mdir)}",
            f"  产出目录：{model_store.rel_display(out)}",
            f"  检查点  ：{ckpt.name}（obsDim={ckpt_info.get('obsDim')} heads={ckpt_info.get('heads')}）",
            f"  产出文件：{', '.join(payload['outputFiles']) or '（空）'}",
        ]
        if loras:
            lines.append(f"  下挂 LoRA（{len(loras)} 个）：{', '.join(row['name'] for row in loras)}")
        _emit(payload, args.json, lines)
        return 0

    raise ValueError(f"未知操作：{args.models_action}")


def _build_unified_ns(
    *,
    train_mode: str,
    name: str,
    arch: str,
    track: str,
    kart: int,
    build: str,
    pet: int,
    mode: str,
    speed_version: str,
    speed_tier: str,
    repeat: int,
    hours: float,
    max_rounds: int,
    workers: int,
    envs: int,
    rollout: int,
    episode_steps: int,
    eval_every: int,
    lr: float,
    seed: int,
    env_backend: str,
    device: str,
    models_dir: str,
    init: str = "",
    resume: str = "",
    cohort_spec: str = "",
    tracks: str = "",
    karts: str = "",
    build_presets: str = "",
    pets: str = "",
    add_target: list[str] | None = None,
    exclude: list[str] | None = None,
    max_active_slots: int = 4,
    rotate_every: int = 5,
    eval_targets: int = 4,
    base_model: str = "",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    lora_scope: str = "actor_only",
    lora_lr: float = 5e-4,
    lora_update_norm: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        train_mode=train_mode,
        arch=arch,
        map=track,
        name=name,
        kart=int(kart),
        laps=0,
        hours=float(hours),
        max_rounds=int(max_rounds),
        workers=int(workers),
        envs=int(envs),
        rollout=int(rollout),
        repeat=int(repeat),
        episode_steps=int(episode_steps),
        official=0.25,
        gauge_reward=0.0,
        flying_start=False,
        wall_penalty=0.4,
        wall_speed_penalty=0.0,
        start_section=-1,
        finish_drift_guard=False,
        mode=mode,
        speed_version=speed_version,
        speed_tier=speed_tier,
        kart_build=build,
        flying_pet=int(pet),
        cohort_spec=cohort_spec,
        tracks=tracks,
        karts=karts,
        build_presets=build_presets,
        pets=pets,
        add_target=list(add_target or []),
        exclude=list(exclude or []),
        resume=resume,
        max_active_slots=int(max_active_slots),
        rotate_every=int(rotate_every),
        eval_targets=int(eval_targets),
        base_model=base_model,
        init=init,
        lora_rank=int(lora_rank),
        lora_alpha=float(lora_alpha),
        lora_dropout=float(lora_dropout),
        lora_scope=lora_scope,
        lora_lr=float(lora_lr),
        lora_update_norm=bool(lora_update_norm),
        lr=float(lr),
        gamma=0.997,
        lam=0.95,
        clip=0.2,
        entropy=0.01,
        epochs=4,
        minibatch=4096,
        eval_every=int(eval_every),
        max_kl=0.03,
        seed=int(seed),
        torch_threads=2,
        device=device,
        env_backend=env_backend,
        warp_parity="fast",
        models_dir=models_dir,
        race=False,
        ksv="",
        trajectory="",
        ksv_name="AI",
        steer_choices=4,
    )


def _cmd_single(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    track_row = next((r for k, r in trainable.items() if k.lower() == args.track.lower()), None)
    if not track_row:
        raise ValueError(f"赛道不可训练或不存在：{args.track}")
    track = track_row["track"]
    kart = int(args.kart)
    if kart not in valid_karts:
        raise ValueError(f"车型不存在或不可训练：#{kart}")
    model_registry.get_backbone(args.arch)
    if not frequency.valid(args.repeat):
        raise ValueError(f"不支持的 repeat 值：{args.repeat}")

    build_code = train_unified.resolve_build_or_preset(args.build, kart, newmap.CLIENT, valid_karts.get(kart))
    pet_id = flying_pet.check(args.pet, newmap.CLIENT) if args.pet else 0
    race = race_options.normalize(args.mode, args.speed_version, args.speed_tier, build_code, pet_id)
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)

    default_name = model_store.sanitize_slug(
        f"{track}-{args.arch}-k{kart}{race_options.tag(*race)}{frequency.tag(args.repeat)}"
    )
    name = model_store.safe_name(args.name or default_name)
    meta = {"train_mode": "single", "arch": args.arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    train_argv = [
        "--train-mode", "single",
        "--arch", args.arch,
        "--name", name,
        "--map", track,
        "--kart", str(kart),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(*race),
    ]
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.init:
        train_argv += ["--init", args.init]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "single",
        "name": name,
        "arch": args.arch,
        "track": track,
        "kart": kart,
        "build": build_code,
        "pet": pet_id,
        "petName": flying_pet.short(pet_id, newmap.CLIENT) if pet_id else "无飞宠",
        "race": race_options.fields(race),
        "repeat": args.repeat,
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "strategyTips": [
            "已有同规则底模时优先改用 `lora` 微调（收敛快 3–5 倍）；若需导出网页端离线实时 AI 司机请使用 mlp_82 / mlp_82_wide。"
        ],
        "trainArgv": train_argv,
    }

    if args.dry_run:
        lines = [
            f"[DRY-RUN] 单图专训：{name}（架构 {args.arch}）",
            f"  目标：{track} · #{kart} · 改装={build_code or '原装'} · 飞宠={plan['petName']}",
            f"  目录：{plan['modelDir']}（产出：{plan['outputDir']}）",
            f"  参数：{' '.join(train_argv)}",
            *(f"  [选型提示] {t}" for t in plan["strategyTips"]),
        ]
        _emit(plan, args.json, lines)
        return 0

    if args.dispatch:
        dispatched = _dispatch_to_farm(name, [*train_argv, "--rules", str(newmap.RULES)], [track], machine=args.machine)
        _emit({**plan, **dispatched}, args.json, [f"已派发单图任务 {name} 到 worker={dispatched['worker']}（目录：{plan['modelDir']}）"])
        return 0

    ns = _build_unified_ns(
        train_mode="single",
        name=name,
        arch=args.arch,
        track=track,
        kart=kart,
        build=build_code,
        pet=pet_id,
        mode=race[0],
        speed_version=race[1],
        speed_tier=race[2],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=args.init,
        resume=args.resume,
    )
    train_unified.main(ns)
    return 0


def _build_cli_cohort(args: argparse.Namespace, trainable: dict[str, dict], valid_karts: dict[int, dict]) -> dict:
    tracks_list = _split_csv(getattr(args, "tracks", ""))
    if not tracks_list and getattr(args, "tracks_preset", ""):
        tracks_list = _tracks_for_preset(args.tracks_preset, trainable)
    if not tracks_list and getattr(args, "track", ""):
        tracks_list = [args.track]

    raw_karts = _split_csv(getattr(args, "karts", ""))
    if raw_karts:
        karts_list = [int(k) for k in raw_karts]
    elif getattr(args, "karts_preset", ""):
        karts_list = _karts_for_preset(args.karts_preset, valid_karts)
    else:
        karts_list = [int(getattr(args, "kart", 0) or 0)]

    presets_list = _split_csv(getattr(args, "build_presets", "")) or ["stock"]
    raw_pets = _split_csv(getattr(args, "pets", ""))
    pets_list = [int(p) for p in raw_pets] if raw_pets else [int(getattr(args, "pet", 0) or 0)]
    custom_loadouts = [
        train_unified.parse_target_spec(spec, newmap.CLIENT, valid_karts)
        for spec in (getattr(args, "add_target", None) or [])
    ]
    excluded = list(getattr(args, "exclude", None) or [])
    return cohort_builder.build_cohort(
        {
            "mode": args.mode,
            "speedVersion": args.speed_version,
            "speedTier": args.speed_tier,
            "tracks": tracks_list,
            "karts": karts_list,
            "buildPresets": presets_list,
            "flyingPets": pets_list,
            "customLoadouts": custom_loadouts,
            "excludedKeys": excluded,
        },
        trainable,
        valid_karts,
        newmap.CLIENT,
    )


def _cmd_base(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    model_registry.get_backbone(args.arch)
    if not frequency.valid(args.repeat):
        raise ValueError(f"不支持的 repeat 值：{args.repeat}")

    if not args.tracks and not args.tracks_preset and not args.add_target:
        args.tracks_preset = "popular_speed"
    cohort = _build_cli_cohort(args, trainable, valid_karts)
    if not cohort["entries"]:
        raise ValueError("底模训练矩阵为空，请检查赛道、车型、改装预设与飞宠参数。")

    first = cohort["entries"][0]
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)
    default_name = model_store.sanitize_slug(
        f"base-{args.arch}-{cohort['tracksCount']}m-{cohort['kartsCount']}k"
    )
    name = model_store.safe_name(args.name or default_name)
    meta = {"train_mode": "base", "arch": args.arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    cohort_file = f"cohort-{name}.json"
    train_argv = [
        "--train-mode", "base",
        "--arch", args.arch,
        "--name", name,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--max-active-slots", str(args.max_active_slots),
        "--rotate-every", str(args.rotate_every),
        "--eval-targets", str(args.eval_targets),
        "--lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.init:
        train_argv += ["--init", args.init]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "base",
        "name": name,
        "arch": args.arch,
        "cohortSummary": {
            "totalEntries": cohort["totalEntries"],
            "tracksCount": cohort["tracksCount"],
            "kartsCount": cohort["kartsCount"],
            "buildsCount": cohort["buildsCount"],
            "petsCount": cohort["petsCount"],
            "tracks": cohort["tracks"],
            "karts": cohort["karts"],
            "pets": cohort["pets"],
        },
        "warnings": cohort.get("warnings", []),
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "strategyTips": _base_strategy_tips(args.arch, cohort),
        "trainArgv": train_argv,
    }

    if args.dry_run:
        cs = plan["cohortSummary"]
        lines = [
            f"[DRY-RUN] 底模批量训练：{name}（架构 {args.arch}）",
            f"  矩阵：{cs['tracksCount']} 赛道 × {cs['kartsCount']} 车型 × {cs['buildsCount']} 改装 × {cs['petsCount']} 飞宠 = {cs['totalEntries']} 组",
            f"  目录：{plan['modelDir']}（产出：{plan['outputDir']}）",
            *(f"  [选型提示] {t}" for t in plan["strategyTips"]),
        ]
        if plan["warnings"]:
            lines.append(f"  提示：{'; '.join(plan['warnings'])}")
        _emit(plan, args.json, lines)
        return 0

    for tip in plan["strategyTips"]:
        print(f"[选型提示] {tip}", flush=True)

    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    if args.dispatch:
        out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
        (out_dir_real / "cohort_spec.json").write_text(cohort_json, "utf-8")
        dispatched = _dispatch_to_farm(
            name,
            [*train_argv, "--rules", str(newmap.RULES), "--cohort-spec", cohort_file],
            cohort["tracks"],
            machine=args.machine,
            extra_pack_files={cohort_file: cohort_json.encode("utf-8")},
        )
        _emit({**plan, **dispatched}, args.json, [f"已派发底模任务 {name} 到 worker={dispatched['worker']}（目录：{plan['modelDir']}）"])
        return 0

    out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
    spec_path = out_dir_real / "cohort_spec.json"
    spec_path.write_text(cohort_json, "utf-8")
    ns = _build_unified_ns(
        train_mode="base",
        name=name,
        arch=args.arch,
        track=first["track"],
        kart=first["kart"],
        build=first.get("build", ""),
        pet=first.get("pet", 0),
        mode=cohort["mode"],
        speed_version=cohort["speedVersion"],
        speed_tier=cohort["speedTier"],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=args.init,
        resume=args.resume,
        cohort_spec=str(spec_path),
        max_active_slots=args.max_active_slots,
        rotate_every=args.rotate_every,
        eval_targets=args.eval_targets,
    )
    train_unified.main(ns)
    return 0


def _cmd_lora(args: argparse.Namespace) -> int:
    trainable, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    if not frequency.valid(args.repeat):
        raise ValueError(f"不支持的 repeat 值：{args.repeat}")

    base_path, base_name = train_unified._resolve_base_checkpoint(args.base, "", models_dir=args.models_dir)
    base_info = model_registry.inspect_checkpoint(base_path)
    arch = base_info["arch"]
    chosen_scope = str(args.scope or ("foundation_track" if arch.startswith("foundation_") else "actor_only"))

    lora_alpha = float(args.alpha) if args.alpha is not None else float(args.rank * 2)
    lora_mod.LoRAConfig(rank=int(args.rank), alpha=lora_alpha, dropout=float(args.dropout), scope=chosen_scope).validate()

    is_multi = bool(args.tracks or args.karts or args.build_presets or args.pets or args.add_target)
    if is_multi:
        cohort = _build_cli_cohort(args, trainable, valid_karts)
    else:
        track_row = next((r for k, r in trainable.items() if k.lower() == args.track.lower()), None)
        if not track_row:
            raise ValueError(f"目标赛道不可训练或不存在：{args.track}")
        kart = int(args.kart)
        if kart not in valid_karts:
            raise ValueError(f"车型不存在或不可训练：#{kart}")
        build_code = train_unified.resolve_build_or_preset(args.build, kart, newmap.CLIENT, valid_karts.get(kart))
        pet_id = flying_pet.check(args.pet, newmap.CLIENT) if args.pet else 0
        race = race_options.normalize(args.mode, args.speed_version, args.speed_tier, build_code, pet_id)
        cohort = cohort_builder.single_entry_cohort(
            track=track_row["track"],
            kart=kart,
            build=race_options.build_of(race),
            pet=race_options.pet_of(race),
            laps=int(track_row.get("laps") or 2),
            race=race,
            track_name=track_row.get("name") or track_row["track"],
            kart_name=valid_karts[kart].get("name") or f"车型 {kart}",
            client_dir=newmap.CLIENT,
        )

    if not cohort["entries"]:
        raise ValueError("LoRA 目标组合为空，请检查赛道、车型、改装和飞宠参数。")

    first = cohort["entries"][0]
    seed = int(args.seed) if args.seed is not None else secrets.randbelow(1_000_000)
    pet_tag = f"-fp{first['pet']}" if first.get("pet") else ""
    default_name = model_store.sanitize_slug(f"lora-{first['track']}-k{first['kart']}{pet_tag}-r{args.rank}")
    name = model_store.safe_name(args.name or default_name)

    meta = {"train_mode": "lora", "base_model": base_name, "arch": arch}
    mdir = model_store.resolve_model_dir(name, meta, models_dir=args.models_dir or None, create=False)
    out_dir = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=False)

    train_argv = [
        "--train-mode", "lora",
        "--base-model", base_name,
        "--arch", arch,
        "--name", name,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{args.hours:g}",
        "--repeat", str(args.repeat),
        "--lora-rank", str(args.rank),
        "--lora-alpha", f"{lora_alpha:g}",
        "--lora-dropout", f"{args.dropout:g}",
        "--lora-scope", chosen_scope,
        "--lora-lr", f"{args.lr:g}",
        "--seed", str(seed),
        "--env-backend", args.env_backend,
        "--device", args.device,
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if args.update_norm:
        train_argv.append("--lora-update-norm")
    if args.max_rounds:
        train_argv += ["--max-rounds", str(args.max_rounds)]
    if args.resume:
        train_argv += ["--resume", args.resume]

    plan = {
        "mode": "lora",
        "name": name,
        "baseModel": base_name,
        "baseCheckpoint": str(base_path),
        "arch": arch,
        "lora": {"rank": int(args.rank), "alpha": lora_alpha, "dropout": float(args.dropout), "scope": chosen_scope, "lr": float(args.lr)},
        "targetCount": cohort["totalEntries"],
        "firstTarget": {
            "track": first["track"], "kart": first["kart"], "build": first.get("build", ""), "pet": first.get("pet", 0)
        },
        "hours": args.hours,
        "maxRounds": args.max_rounds,
        "seed": seed,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "dualExports": ["best_lora.pt", "last_lora.pt", "best.pt", "last.pt"],
        "strategyTips": _lora_strategy_tips(arch, chosen_scope, int(args.rank), int(cohort["totalEntries"])),
        "trainArgv": train_argv,
    }

    if args.dry_run:
        lines = [
            f"[DRY-RUN] LoRA 微调：{name}（底模 {base_name} · 架构 {arch} · r={args.rank} α={lora_alpha:g} scope={chosen_scope}）",
            f"  目标：{first['track']} · #{first['kart']} · 改装={first.get('build') or '原装'} · 飞宠={first.get('petName')}（共 {cohort['totalEntries']} 组）",
            f"  目录：{plan['modelDir']}（产出：{plan['outputDir']}）",
            f"  双产出：轻量 LoRA (best_lora.pt / last_lora.pt) + 自动合并完整权重 (best.pt / last.pt)",
            *(f"  [选型提示] {t}" for t in plan["strategyTips"]),
        ]
        _emit(plan, args.json, lines)
        return 0

    for tip in plan["strategyTips"]:
        print(f"[选型提示] {tip}", flush=True)

    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    if args.dispatch:
        out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
        (out_dir_real / "cohort_spec.json").write_text(cohort_json, "utf-8")
        base_pack_name = f"base-{base_name}.pt"
        cohort_file = f"cohort-{name}.json"
        dispatched = _dispatch_to_farm(
            name,
            [*train_argv, "--init", base_pack_name, "--rules", str(newmap.RULES), "--cohort-spec", cohort_file],
            cohort["tracks"],
            machine=args.machine,
            extra_pack_files={
                base_pack_name: base_path.read_bytes(),
                cohort_file: cohort_json.encode("utf-8"),
            },
        )
        _emit({**plan, **dispatched}, args.json, [f"已派发 LoRA 任务 {name} 到 worker={dispatched['worker']}（目录：{plan['modelDir']}）"])
        return 0

    out_dir_real = model_store.output_dir(name, meta, models_dir=args.models_dir or None, create=True)
    spec_path = out_dir_real / "cohort_spec.json"
    spec_path.write_text(cohort_json, "utf-8")
    ns = _build_unified_ns(
        train_mode="lora",
        name=name,
        arch=arch,
        track=first["track"],
        kart=first["kart"],
        build=first.get("build", ""),
        pet=first.get("pet", 0),
        mode=cohort["mode"],
        speed_version=cohort["speedVersion"],
        speed_tier=cohort["speedTier"],
        repeat=args.repeat,
        hours=args.hours,
        max_rounds=args.max_rounds,
        workers=args.workers,
        envs=args.envs,
        rollout=args.rollout,
        episode_steps=args.episode_steps,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=seed,
        env_backend=args.env_backend,
        device=args.device,
        models_dir=args.models_dir,
        init=str(base_path),
        resume=args.resume,
        cohort_spec=str(spec_path),
        base_model=base_name,
        lora_rank=args.rank,
        lora_alpha=lora_alpha,
        lora_dropout=args.dropout,
        lora_scope=args.scope,
        lora_lr=args.lr,
        lora_update_norm=args.update_norm,
    )
    train_unified.main(ns)
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    import torch
    from action_space import checkpoint_heads

    base_path, base_name = train_unified._resolve_base_checkpoint(args.base, "", models_dir=args.models_dir)
    lora_ref = Path(args.lora)
    if lora_ref.is_file():
        lora_path = lora_ref
    else:
        root = model_store.current_models_root(args.models_dir or None)
        lora_name = model_store.safe_name(args.lora.split("/loras/")[-1])
        lora_dir = root / model_store.safe_name(base_name) / "loras" / lora_name
        cand = lora_dir / f"{args.which}_lora.pt"
        if not cand.is_file():
            cand = lora_dir / ("best_lora.pt" if args.which == "last" else "last_lora.pt")
        if not cand.is_file():
            raise FileNotFoundError(f"找不到 LoRA 权重文件：{lora_dir / f'{args.which}_lora.pt'}")
        lora_path = cand

    base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    lora_ckpt = torch.load(lora_path, map_location="cpu", weights_only=False)
    if "lora_tensors" not in lora_ckpt:
        raise ValueError(f"{lora_path} 不是轻量 LoRA 适配器文件（缺少 lora_tensors）。")

    arch = model_registry.infer_arch(base_ckpt)
    heads = list(checkpoint_heads(base_ckpt))
    policy = model_registry.build_policy(arch, heads=heads)
    policy.load_state_dict(base_ckpt["policy"], strict=True)
    cfg = lora_mod.LoRAConfig.from_dict(lora_ckpt.get("config"))
    lora_mod.inject_lora(policy, cfg)
    lora_mod.load_lora_state(policy, lora_ckpt)
    merged_sd = lora_mod.export_merged_state_dict(policy)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_meta = lora_ckpt.get("base_meta") or {}
    payload = {
        "policy": merged_sd,
        "optim": None,
        "state": base_meta.get("state") or base_ckpt.get("state") or {},
        "args": base_meta.get("args") or base_ckpt.get("args") or {},
        "heads": heads,
        "arch": arch,
        "model_kind": "lora",
        "base_model": base_name,
        "lora_merged": True,
        **({"pro_version": 1} if arch.startswith("pro_") else {}),
        **(
            {
                "foundation_version": 1,
                "obs_schema": (
                    lora_ckpt.get("obs_schema")
                    or base_meta.get("obs_schema")
                    or base_ckpt.get("obs_schema")
                    or train_unified.OBS_SCHEMA_NATIVE
                ),
            }
            if arch.startswith("foundation_")
            else {}
        ),
    }
    tmp = out_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)

    result = {
        "ok": True,
        "baseCheckpoint": str(base_path),
        "loraCheckpoint": str(lora_path),
        "arch": arch,
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
    }
    _emit(result, args.json, [
        f"已合并 LoRA 到完整权重：{out_path}（架构 {arch}，{result['bytes'] / 1024:.1f} KB）"
    ])
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import torch
    from action_space import checkpoint_heads

    ckpt_path, mdir, manifest = _resolve_model_target(args.model, which=args.which, models_dir=args.models_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "lora_tensors" in ckpt:
        raise ValueError(f"{ckpt_path} 是纯 LoRA 适配器，请改用同目录下的 best.pt / last.pt 或先运行 `merge-lora`。")

    ckpt_args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    arch = model_registry.infer_arch(ckpt)
    spec = model_registry.get_backbone(arch)
    heads = list(checkpoint_heads(ckpt))

    track = args.track or str(manifest.get("map") or ckpt_args.get("map") or "village_R01")
    kart = int(args.kart if args.kart is not None else (manifest.get("kart") if manifest.get("kart") is not None else ckpt_args.get("kart", 0)))
    raw_build = args.build if args.build is not None else str(manifest.get("build") or ckpt_args.get("kart_build") or "")
    pet = int(args.pet if args.pet is not None else (manifest.get("pet") if manifest.get("pet") is not None else ckpt_args.get("flying_pet", 0)))
    mode = args.mode or str(ckpt_args.get("mode") or race_options.DEFAULT_MODE)
    speed_version = args.speed_version or str(ckpt_args.get("speed_version") or race_options.DEFAULT_VERSION)
    speed_tier = args.speed_tier or str(ckpt_args.get("speed_tier") or race_options.DEFAULT_TIER)
    repeat = int(args.repeat or ckpt_args.get("repeat") or frequency.DEFAULT_REPEAT)

    _, valid_karts = train_unified._load_cli_catalogs(newmap.CLIENT)
    build_code = train_unified.resolve_build_or_preset(raw_build, kart, newmap.CLIENT, valid_karts.get(kart))
    pet_id = flying_pet.check(pet, newmap.CLIENT) if pet else 0
    race = race_options.normalize(mode, speed_version, speed_tier, build_code, pet_id)

    import train as base
    _, about = base.prepare(track)
    entry = cohort_builder.single_entry_cohort(
        track=track, kart=kart, build=race_options.build_of(race), pet=race_options.pet_of(race),
        laps=int(about.get("laps") or 2), race=race, track_name=str(about.get("name") or track),
        client_dir=newmap.CLIENT,
    )["entries"][0]

    device = base.choose_device(args.device, racing=True)
    if isinstance(device, tuple):
        device = device[0]
    policy = model_registry.build_policy(arch, heads=heads).to(device)
    policy.load_state_dict(ckpt["policy"], strict=True)
    if spec.is_foundation:
        policy.obs_schema = (
            train_unified.OBS_SCHEMA_NATIVE
            if train_unified._resolve_use_native_obs(spec, args, ckpt)
            else train_unified.OBS_SCHEMA_BRIDGE
        )
    policy.eval()

    ksv_path = Path(args.ksv) if args.ksv else None
    if ksv_path:
        ksv_path.parent.mkdir(parents=True, exist_ok=True)
    fingering_out = Path(args.fingering) if args.fingering else None
    raw_traj: Path | None = None
    tmp_dir: Path | None = None
    if fingering_out:
        fingering_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="kart-cli-eval-"))
        raw_traj = tmp_dir / "raw_trajectory.json"

    resolved_window = (
        int(args.window)
        if int(getattr(args, "window", 0) or 0) > 0
        else int(ckpt_args.get("window") or spec.default_window)
    )
    eval_ns = argparse.Namespace(
        repeat=repeat,
        episode_steps=1000,
        official=1.0,
        workers=1,
        steer_choices=heads[0],
        window=resolved_window,
        obs_mode=str(getattr(args, "obs_mode", "auto") or "auto"),
        min_repress_ticks=int(ckpt_args.get("min_repress_ticks", spec.min_repress_ticks)),
    )
    try:
        outcome, sec, prog, did = train_unified._eval_one_target(
            policy, spec, entry, device, eval_ns,
            ksv_path=ksv_path, traj_path=raw_traj, driver_name=args.driver_name or "AI",
        )
        if fingering_out and raw_traj and raw_traj.is_file():
            raw_bytes = raw_traj.read_bytes()
            std_bytes, _, _ = fingering.make_file(raw_bytes, "standard")
            fingering_out.write_bytes(std_bytes)
    finally:
        if tmp_dir and tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    result = {
        "ok": True,
        "checkpoint": str(ckpt_path),
        "arch": arch,
        "obsSchema": str(getattr(policy, "obs_schema", "")) if spec.is_foundation else "",
        "window": resolved_window if spec.uses_window else 1,
        "track": track,
        "kart": kart,
        "build": build_code,
        "pet": pet_id,
        "outcome": outcome,
        "seconds": round(sec, 3),
        "progress": round(prog, 1),
        "details": did,
        "ksv": str(ksv_path) if ksv_path and ksv_path.is_file() else None,
        "fingering": str(fingering_out) if fingering_out and fingering_out.is_file() else None,
    }
    _emit(result, args.json, [
        f"RESULT model={ckpt_path.name} arch={arch} track={track} kart=#{kart} pet=#{pet_id}: "
        f"outcome={outcome} time={sec:.2f} s progress={prog:.0f} m {did}"
    ])
    return 0


def _add_common_train_flags(sub: argparse.ArgumentParser, default_hours: float, default_lr: float) -> None:
    sub.add_argument("--name", default="", help="Model directory name under models/ (or models/<base>/loras/)")
    sub.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
    sub.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
    sub.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
    sub.add_argument("--repeat", type=int, default=frequency.DEFAULT_REPEAT, help="Physics ticks per decision (default 2 = 31.25 Hz)")
    sub.add_argument("--hours", type=float, default=default_hours, help="Training wall-clock hours")
    sub.add_argument("--max-rounds", type=int, default=0, help="Stop after N PPO rounds (0 = unlimited until hours)")
    sub.add_argument("--workers", type=int, default=4)
    sub.add_argument("--envs", type=int, default=16)
    sub.add_argument("--rollout", type=int, default=128)
    sub.add_argument("--episode-steps", type=int, default=1000)
    sub.add_argument("--eval-every", type=int, default=10)
    sub.add_argument("--lr", type=float, default=default_lr)
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
    sub.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    sub.add_argument("--models-dir", default="", help="Override models/ root directory")
    sub.add_argument("--resume", default="", help="Resume from 'auto'/'last' or a specific .pt path")
    sub.add_argument("--config", default="", help="Load default CLI parameters from a JSON file")
    sub.add_argument("--dry-run", action="store_true", help="Validate & print resolved plan without running training")
    sub.add_argument("--dispatch", action="store_true", help="Submit job to running local farm.py hub instead of foreground execution")
    sub.add_argument("--machine", default="", help="Target worker name when --dispatch is set")
    sub.add_argument("--json", action="store_true", help="Output machine-readable JSON")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kart_train.py",
        description="KartSim 命令行训练与模型管理后端接口（支持单图专训 / 底模批量训练 / 嵌套 LoRA 微调）",
        epilog=CLI_TOP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = ap.add_subparsers(dest="command", required=True)

    # 0. guide
    p_guide = subs.add_parser("guide", help="查看底模架构、组合矩阵配比与 LoRA 预设选型策略指南")
    p_guide.add_argument("topic", nargs="?", choices=("all", "modes", "base", "lora"), default="all")
    p_guide.add_argument("--json", action="store_true")

    # 1. catalog
    p_cat = subs.add_parser("catalog", help="查询可训练赛道、车型、126 只飞宠、骨干架构、改装预设与 LoRA 档位")
    p_cat.add_argument("what", choices=("tracks", "karts", "pets", "backbones", "presets", "lora-scopes"))
    p_cat.add_argument("--search", default="", help="Keyword filter")
    p_cat.add_argument("--limit", type=int, default=0, help="Max items to display (0 = all)")
    p_cat.add_argument("--json", action="store_true")

    # 2. models
    p_mod = subs.add_parser("models", help="查看 models/ 目录及嵌套 LoRA 与 output/ 产出")
    p_mod.add_argument("models_action", choices=("list", "info"))
    p_mod.add_argument("name", nargs="?", default="", help="Model name or <base>/loras/<lora> for info")
    p_mod.add_argument("--kind", choices=("all", "single", "base", "lora"), default="all")
    p_mod.add_argument("--models-dir", default="")
    p_mod.add_argument("--json", action="store_true")

    # 3. single
    p_single = subs.add_parser(
        "single",
        help="模式 1：单图 + 指定车型 / 改装 / 飞宠专训",
        epilog=CLI_SINGLE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_single.add_argument("--arch", choices=tuple(model_registry.BACKBONES), default="mlp_82")
    p_single.add_argument("--track", default="village_R01")
    p_single.add_argument("--kart", type=int, default=0)
    p_single.add_argument("--build", default="", help="Garage build preset (stock/full_max/cube_speed/...) or raw build code")
    p_single.add_argument("--pet", type=int, default=0, help="Flying-pet itemId (0 = none; 1..126 catalog)")
    p_single.add_argument("--init", default="", help="Optional starting .pt checkpoint")
    _add_common_train_flags(p_single, default_hours=1.0, default_lr=3e-4)

    # 4. base
    p_base = subs.add_parser(
        "base",
        help="模式 2：底模训练（批量多图 / 多车 / 多改装预设 / 多飞宠 + 自定义微调）",
        epilog=CLI_BASE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_base.add_argument("--arch", choices=tuple(model_registry.BACKBONES), default="pro_137",
                        help="Backbone architecture (recommended: foundation_base for 8GB+ VRAM, foundation_xl for >=16GB VRAM)")
    p_base.add_argument("--tracks", default="", help="Comma-separated track IDs")
    p_base.add_argument("--tracks-preset", choices=("", "popular_speed", "all_speed", "all_trainable"), default="")
    p_base.add_argument("--karts", default="", help="Comma-separated kart IDs")
    p_base.add_argument("--karts-preset", choices=("", "popular", "generations"), default="")
    p_base.add_argument("--build-presets", default="stock", help="Comma-separated build presets (recommended anchor pair: stock,full_max)")
    p_base.add_argument("--pets", default="0", help="Comma-separated flying-pet IDs (e.g. 0,1,12)")
    p_base.add_argument("--add-target", action="append", default=[], help="Extra custom target: track:kart=ID[:build=PRESET_OR_CODE][:pet=ID][:weight=W]")
    p_base.add_argument("--exclude", action="append", default=[], help="Cohort entry key to exclude")
    p_base.add_argument("--max-active-slots", type=int, default=4)
    p_base.add_argument("--rotate-every", type=int, default=5)
    p_base.add_argument("--eval-targets", type=int, default=4)
    p_base.add_argument("--init", default="", help="Optional starting .pt checkpoint")
    _add_common_train_flags(p_base, default_hours=4.0, default_lr=3e-4)

    # 5. lora
    p_lora = subs.add_parser(
        "lora",
        help="模式 3：基于底模的 LoRA 微调（嵌套保存至 models/<base>/loras/<lora>/）",
        epilog=CLI_LORA_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_lora.add_argument("--base", required=True, help="Base model name under models/ or direct .pt path")
    p_lora.add_argument("--track", default="village_R01")
    p_lora.add_argument("--kart", type=int, default=0)
    p_lora.add_argument("--build", default="", help="Garage build preset or raw build code")
    p_lora.add_argument("--pet", type=int, default=0)
    p_lora.add_argument("--tracks", default="", help="Optional comma-separated tracks for small-batch multi-target LoRA")
    p_lora.add_argument("--karts", default="", help="Optional comma-separated karts for multi-target LoRA")
    p_lora.add_argument("--build-presets", default="", help="Optional comma-separated build presets for multi-target LoRA")
    p_lora.add_argument("--pets", default="", help="Optional comma-separated flying-pet IDs for multi-target LoRA")
    p_lora.add_argument("--add-target", action="append", default=[])
    p_lora.add_argument("--exclude", action="append", default=[])
    p_lora.add_argument("--rank", type=int, default=16, help="LoRA rank r (16=single-target default, 8=near-domain polish, 32=multi-target)")
    p_lora.add_argument("--alpha", type=float, default=None, help="Defaults to 2 * rank")
    p_lora.add_argument("--dropout", type=float, default=0.0)
    p_lora.add_argument("--scope", choices=(*lora_mod.LORA_SCOPES, ""), default="",
                        help="Foundation base: foundation_track (default, same/similar kart) or foundation_full_adapt (new kart/build/pet); Pro/MLP base: actor_only (default)")
    p_lora.add_argument("--update-norm", action="store_true", help="Also adapt obs_mean/obs_var running stats")
    _add_common_train_flags(p_lora, default_hours=1.5, default_lr=5e-4)

    # 6. merge-lora
    p_merge = subs.add_parser("merge-lora", help="将轻量 *_lora.pt 适配器与底模合并为独立完整 .pt 权重")
    p_merge.add_argument("--base", required=True, help="Base model name or .pt path")
    p_merge.add_argument("--lora", required=True, help="LoRA name under models/<base>/loras/ or *_lora.pt path")
    p_merge.add_argument("--which", choices=("best", "last"), default="best")
    p_merge.add_argument("--out", required=True, help="Output merged .pt path")
    p_merge.add_argument("--models-dir", default="")
    p_merge.add_argument("--json", action="store_true")

    # 7. eval
    p_eval = subs.add_parser("eval", help="用权威 Node V8 引擎评估模型并可选导出 KSV 与标准指法 JSON")
    p_eval.add_argument("--model", required=True, help="Model name, <base>/loras/<lora>, or .pt path")
    p_eval.add_argument("--which", choices=("best", "last"), default="best")
    p_eval.add_argument("--track", default="")
    p_eval.add_argument("--kart", type=int, default=None)
    p_eval.add_argument("--build", default=None)
    p_eval.add_argument("--pet", type=int, default=None)
    p_eval.add_argument("--mode", default="")
    p_eval.add_argument("--speed-version", default="")
    p_eval.add_argument("--speed-tier", default="")
    p_eval.add_argument("--repeat", type=int, default=0)
    p_eval.add_argument("--window", type=int, default=0, help="Override history window frames (0 = inherit checkpoint or backbone default)")
    p_eval.add_argument("--obs-mode", choices=("auto", "native", "bridge"), default="auto", help="Foundation sensor mode (auto = inherit checkpoint obs_schema)")
    p_eval.add_argument("--ksv", default="", help="Optional output .ksv path")
    p_eval.add_argument("--fingering", default="", help="Optional output standard AI-leaderboard fingering .json path")
    p_eval.add_argument("--driver-name", default="AI")
    p_eval.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p_eval.add_argument("--models-dir", default="")
    p_eval.add_argument("--json", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    args = ap.parse_args(raw_argv)

    # Apply JSON --config defaults for training subcommands while keeping explicit CLI flags dominant
    if getattr(args, "config", ""):
        sub_parser = ap._subparsers._group_actions[0].choices[args.command]
        explicit = _explicit_dests(raw_argv[1:], sub_parser)
        cfg = _load_json_config(args.config)
        _merge_config(args, cfg, explicit)

    handlers = {
        "guide": _cmd_guide,
        "catalog": _cmd_catalog,
        "models": _cmd_models,
        "single": _cmd_single,
        "base": _cmd_base,
        "lora": _cmd_lora,
        "merge-lora": _cmd_merge_lora,
        "eval": _cmd_eval,
    }
    try:
        return int(handlers[args.command](args))
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        else:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
