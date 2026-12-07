"""Unified, clean directory store for all trained models, nested LoRAs, and training outputs.

Canonical layout under `kart-train/models/` (`config.MODELS`):
  models/
    <single_or_base_name>/
      manifest.json
      best.pt / last.pt / eval.pt / farthest.pt
      output/
        config.json, cohort_spec.json, log.txt, progress.csv, metrics.jsonl,
        best.ksv, best_fingering.json, records/*
      loras/                           # only on Base Models
        <lora_name>/
          manifest.json
          best_lora.pt / last_lora.pt  # lightweight adapter weights
          best.pt / last.pt            # merged full weights
          output/
            config.json, cohort_spec.json, log.txt, progress.csv, metrics.jsonl,
            best.ksv, best_fingering.json, records/*

Backward compatibility:
- Historical pre-refactor jobs stored in `farm/state/runs/<name>/` or `rl/runs/<name>/`
  are discovered transparently on read if no matching folder exists under `models/`.
- Existing unit tests that monkeypatch `farm.RUNS` to a temp directory without patching
  `config.MODELS` continue reading/writing inside that patched directory seamlessly.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
if str(WEBCLONE) not in sys.path:
    sys.path.insert(0, str(WEBCLONE))

try:
    import config
    DEFAULT_MODELS = config.MODELS
    DEFAULT_FARM_RUNS = config.FARM_RUNS
    PROJECT_ROOT = config.ROOT
except ImportError:
    # Packed worker environment (farm/pack has no config.py)
    PROJECT_ROOT = HERE
    DEFAULT_MODELS = HERE / "models"
    DEFAULT_FARM_RUNS = HERE / "runs"
    config = None  # type: ignore[assignment]

SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
MODEL_ROOT_FILES = frozenset({
    "manifest.json",
    "best.pt",
    "last.pt",
    "eval.pt",
    "farthest.pt",
    "best_lora.pt",
    "last_lora.pt",
})
KNOWN_WEIGHT_FILES = ("best.pt", "last.pt", "eval.pt", "farthest.pt", "best_lora.pt", "last_lora.pt")


def safe_name(name: str) -> str:
    text = str(name or "").strip()
    if not text or text in (".", "..") or not SAFE_NAME.fullmatch(text):
        raise ValueError(f"模型目录名无效：{name!r}（仅允许字母、数字、下划线、点、短横线，长度 1–80）")
    return text


def sanitize_slug(raw: str, fallback: str = "model") -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(raw or "").strip()).strip(".-")
    slug = re.sub(r"-{2,}", "-", slug)[:64].strip(".-")
    return slug or fallback


def current_models_root(models_dir=None) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    if config is not None:
        return Path(config.MODELS)
    return DEFAULT_MODELS


def is_legacy_runs_override(runs_dir=None, models_dir=None) -> bool:
    """True only when a legacy unit test patched farm.RUNS without overriding models_dir / config.MODELS."""
    if models_dir is not None or runs_dir is None or config is None:
        return False
    try:
        runs_patched = Path(runs_dir).resolve() != DEFAULT_FARM_RUNS.resolve()
        models_default = Path(config.MODELS).resolve() == DEFAULT_MODELS.resolve()
        return runs_patched and models_default
    except OSError:
        return False


def _arg_value(args, flag: str, default: str = "") -> str:
    if not isinstance(args, (list, tuple)):
        return default
    for index, item in enumerate(args):
        text = str(item)
        if text == flag and index + 1 < len(args):
            return str(args[index + 1])
        if text.startswith(flag + "="):
            return text.split("=", 1)[1]
    return default


def parse_job_meta(job_or_args=None) -> dict:
    """Extract canonical mode/arch/base_model metadata from a hub job dict, argparse dict, or CLI args list."""
    if job_or_args is None:
        return {"train_mode": "single", "base_model": "", "arch": "mlp_82", "map": "", "kart": 0, "pet": 0}
    if isinstance(job_or_args, (list, tuple)):
        args = list(job_or_args)
        mode = _arg_value(args, "--train-mode", "single") or "single"
        base_model = _arg_value(args, "--base-model", "")
        arch = _arg_value(args, "--arch", "") or "mlp_82"
        track = _arg_value(args, "--map", "")
        kart = int(_arg_value(args, "--kart", "0") or 0)
        pet = int(_arg_value(args, "--flying-pet", "0") or 0)
        rank = int(_arg_value(args, "--lora-rank", "0") or 0)
        return {
            "train_mode": mode if mode in ("single", "base", "lora") else "single",
            "base_model": _normalize_base_name(base_model),
            "arch": arch,
            "map": track,
            "kart": kart,
            "pet": pet,
            "lora_rank": rank,
        }
    if isinstance(job_or_args, dict):
        if "args" in job_or_args and isinstance(job_or_args["args"], (list, tuple)):
            meta = parse_job_meta(job_or_args["args"])
            if job_or_args.get("train_mode") in ("single", "base", "lora"):
                meta["train_mode"] = job_or_args["train_mode"]
            if job_or_args.get("base_model"):
                meta["base_model"] = _normalize_base_name(job_or_args["base_model"])
            if job_or_args.get("arch"):
                meta["arch"] = str(job_or_args["arch"])
            return meta
        mode = str(job_or_args.get("train_mode") or job_or_args.get("kind") or "single")
        return {
            "train_mode": mode if mode in ("single", "base", "lora") else "single",
            "base_model": _normalize_base_name(job_or_args.get("base_model") or ""),
            "arch": str(job_or_args.get("arch") or "mlp_82"),
            "map": str(job_or_args.get("map") or ""),
            "kart": int(job_or_args.get("kart") or 0),
            "pet": int(job_or_args.get("flying_pet") or job_or_args.get("pet") or 0),
            "lora_rank": int(job_or_args.get("lora_rank") or 0),
        }
    return {"train_mode": "single", "base_model": "", "arch": "mlp_82", "map": "", "kart": 0, "pet": 0}


def _normalize_base_name(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    # If passed a path like `models/my-base/best.pt` or `base-my-base.pt`, normalize to the base folder name.
    path = Path(text)
    if path.suffix == ".pt":
        if path.parent.name and path.parent.name not in (".", "", "models", "pack"):
            candidate = path.parent.name
        else:
            stem = path.stem
            candidate = stem[5:] if stem.startswith("base-") else stem
    else:
        candidate = path.name
    return candidate if SAFE_NAME.fullmatch(candidate) and candidate not in (".", "..") else ""


def _find_nested_lora(root: Path, name: str) -> Path | None:
    if not root.is_dir():
        return None
    for base_dir in sorted(root.iterdir()):
        if not base_dir.is_dir():
            continue
        candidate = base_dir / "loras" / name
        if candidate.is_dir():
            return candidate
    return None


def resolve_model_dir(name: str, job=None, runs_dir=None, models_dir=None, create: bool = False) -> Path:
    """Resolve the model's root directory (`models/<name>` or `models/<base>/loras/<name>`), with legacy fallback."""
    name = safe_name(name)
    if is_legacy_runs_override(runs_dir, models_dir):
        target = Path(runs_dir) / name
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    root = current_models_root(models_dir)
    meta = parse_job_meta(job)
    if meta["train_mode"] == "lora" and meta["base_model"]:
        target = root / safe_name(meta["base_model"]) / "loras" / name
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    direct = root / name
    if direct.is_dir():
        return direct

    if job is None:
        nested = _find_nested_lora(root, name)
        if nested is not None:
            return nested

    if not create:
        for legacy_base in _legacy_candidates(runs_dir):
            cand = legacy_base / name
            if cand.is_dir():
                return cand

    if create:
        direct.mkdir(parents=True, exist_ok=True)
    return direct


def _legacy_candidates(runs_dir=None) -> list[Path]:
    out: list[Path] = []
    if runs_dir is not None:
        out.append(Path(runs_dir))
    elif config is not None:
        out.append(config.FARM_RUNS)
    rl_runs = HERE / "runs"
    if rl_runs not in out:
        out.append(rl_runs)
    return out


def is_canonical_model_dir(path: Path, models_dir=None) -> bool:
    try:
        return path.resolve().is_relative_to(current_models_root(models_dir).resolve())
    except OSError:
        return False


def output_dir(name: str, job=None, runs_dir=None, models_dir=None, create: bool = False) -> Path:
    """Return `<model_dir>/output` for canonical models, or `<legacy_dir>` for pre-refactor/patched runs."""
    mdir = resolve_model_dir(name, job=job, runs_dir=runs_dir, models_dir=models_dir, create=create)
    if is_canonical_model_dir(mdir, models_dir=models_dir):
        out = mdir / "output"
        if create:
            out.mkdir(parents=True, exist_ok=True)
        return out
    if (mdir / "output").is_dir():
        return mdir / "output"
    if create:
        mdir.mkdir(parents=True, exist_ok=True)
    return mdir


def weight_path(name: str, filename: str = "best.pt", job=None, runs_dir=None, models_dir=None) -> Path:
    """Resolve a checkpoint file (`best.pt`, `last.pt`, `best_lora.pt`, etc.) at the model root."""
    mdir = resolve_model_dir(name, job=job, runs_dir=runs_dir, models_dir=models_dir, create=False)
    primary = mdir / filename
    if primary.is_file():
        return primary
    if not is_legacy_runs_override(runs_dir, models_dir):
        for legacy_base in _legacy_candidates(runs_dir):
            cand = legacy_base / name / filename
            if cand.is_file():
                return cand
    return primary


def output_path(name: str, rel_path: str, job=None, runs_dir=None, models_dir=None) -> Path:
    """Resolve a training output file (`log.txt`, `progress.csv`, `config.json`, `cohort_spec.json`, etc.)."""
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    if rel in MODEL_ROOT_FILES:
        return weight_path(name, rel, job=job, runs_dir=runs_dir, models_dir=models_dir)
    mdir = resolve_model_dir(name, job=job, runs_dir=runs_dir, models_dir=models_dir, create=False)
    out = (mdir / "output" / rel) if is_canonical_model_dir(mdir, models_dir=models_dir) else (mdir / rel)
    if out.is_file():
        return out
    alt = mdir / rel
    if alt.is_file():
        return alt
    if not is_legacy_runs_override(runs_dir, models_dir):
        for legacy_base in _legacy_candidates(runs_dir):
            cand = legacy_base / name / rel
            if cand.is_file():
                return cand
    return out


def records_dir(name: str, job=None, runs_dir=None, models_dir=None, create: bool = False) -> Path:
    """Resolve `<model_dir>/output/records` (falling back to `<legacy>/records`)."""
    out = output_dir(name, job=job, runs_dir=runs_dir, models_dir=models_dir, create=create)
    rec = out / "records"
    if rec.is_dir() or create:
        if create:
            rec.mkdir(parents=True, exist_ok=True)
        return rec
    if not is_legacy_runs_override(runs_dir, models_dir):
        for legacy_base in _legacy_candidates(runs_dir):
            cand = legacy_base / name / "records"
            if cand.is_dir():
                return cand
    return rec


def read_manifest(mdir: Path) -> dict:
    path = Path(mdir) / "manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_manifest(mdir: Path, updates: dict) -> Path:
    """Atomically merge and write `<model_dir>/manifest.json`."""
    mdir = Path(mdir)
    mdir.mkdir(parents=True, exist_ok=True)
    current = read_manifest(mdir)
    now = time.time()
    merged = {
        "schemaVersion": 1,
        "createdAt": current.get("createdAt", now),
        **current,
        **{k: v for k, v in updates.items() if v is not None},
        "updatedAt": now,
    }
    path = mdir / "manifest.json"
    tmp = mdir / f"manifest.{os.getpid()}.{time.time_ns()}.tmp"
    tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(path)
    return path


def store_upload(name: str, job: dict | None, rel_file: str, raw: bytes, runs_dir=None, models_dir=None) -> Path:
    """Store an uploaded job artifact into the canonical `models/` + `output/` tree (or patched legacy runs dir)."""
    name = safe_name(name)
    rel = str(rel_file).replace("\\", "/").lstrip("/")
    if is_legacy_runs_override(runs_dir, models_dir):
        folder = Path(runs_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return target

    mdir = resolve_model_dir(name, job=job, runs_dir=runs_dir, models_dir=models_dir, create=True)
    if rel in MODEL_ROOT_FILES:
        target = mdir / rel
    else:
        target = mdir / "output" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    tmp.write_bytes(raw)
    tmp.replace(target)

    if rel != "manifest.json":
        meta = parse_job_meta(job)
        manifest_updates = {
            "name": name,
            "kind": meta["train_mode"],
            "arch": meta["arch"],
            "baseModel": meta["base_model"] or None,
            "map": meta["map"] or None,
            "kart": meta["kart"],
            "pet": meta["pet"],
            "loraRank": meta["lora_rank"] or None,
        }
        if not (mdir / "manifest.json").is_file():
            write_manifest(mdir, manifest_updates)
    return target


def rel_display(path: Path) -> str:
    """Clean forward-slash relative path for UI badges (e.g. `models/base/loras/r01/output`)."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(PROJECT_ROOT.resolve())
        return rel.as_posix()
    except (OSError, ValueError):
        return p.as_posix()


def _summarize_model_dir(mdir: Path, hub_jobs: dict | None = None, models_dir=None) -> dict | None:
    manifest = read_manifest(mdir)
    has_weights = any((mdir / w).is_file() for w in KNOWN_WEIGHT_FILES)
    if not manifest and not has_weights:
        return None
    name = str(manifest.get("name") or mdir.name)
    job = (hub_jobs or {}).get(name)
    meta = parse_job_meta(job) if job else {}
    kind = str(manifest.get("kind") or meta.get("train_mode") or "single")
    arch = str(manifest.get("arch") or meta.get("arch") or "mlp_82")
    base_model = str(manifest.get("baseModel") or manifest.get("base_model") or meta.get("base_model") or "")
    out = (mdir / "output") if (mdir / "output").is_dir() or is_canonical_model_dir(mdir, models_dir) else mdir
    cohort_summary = manifest.get("cohortSummary")
    if cohort_summary is None and (out / "cohort_spec.json").is_file():
        try:
            spec = json.loads((out / "cohort_spec.json").read_text("utf-8"))
            cohort_summary = {
                "totalEntries": spec.get("totalEntries", len(spec.get("entries", []))),
                "tracksCount": spec.get("tracksCount", 0),
                "kartsCount": spec.get("kartsCount", 0),
                "buildsCount": spec.get("buildsCount", 0),
                "petsCount": spec.get("petsCount", 0),
            }
        except (OSError, ValueError):
            cohort_summary = None
    best_pt = mdir / "best.pt"
    last_pt = mdir / "last.pt"
    best_lora = mdir / "best_lora.pt"
    last_lora = mdir / "last_lora.pt"
    return {
        "name": name,
        "kind": kind,
        "arch": arch,
        "baseModel": base_model,
        "map": manifest.get("map") or meta.get("map") or "",
        "kart": int(manifest.get("kart") if manifest.get("kart") is not None else meta.get("kart") or 0),
        "pet": int(manifest.get("pet") if manifest.get("pet") is not None else meta.get("pet") or 0),
        "loraRank": manifest.get("loraRank") or meta.get("lora_rank") or None,
        "loraScope": manifest.get("loraScope") or None,
        "bestSeconds": manifest.get("bestSeconds"),
        "cohortSummary": cohort_summary,
        "hasBest": best_pt.is_file(),
        "hasLast": last_pt.is_file(),
        "hasBestLora": best_lora.is_file(),
        "hasLastLora": last_lora.is_file(),
        "modelDir": rel_display(mdir),
        "outputDir": rel_display(out),
        "updatedAt": manifest.get("updatedAt") or (best_pt.stat().st_mtime if best_pt.is_file() else last_pt.stat().st_mtime if last_pt.is_file() else 0),
        "status": job.get("status") if isinstance(job, dict) else ("ready" if has_weights else "empty"),
    }


def list_loras_for_base(base_name: str, models_dir=None, hub_jobs: dict | None = None) -> list[dict]:
    """List all LoRA models nested under `models/<base_name>/loras/`."""
    root = current_models_root(models_dir)
    loras_root = root / safe_name(base_name) / "loras"
    if not loras_root.is_dir():
        return []
    rows = []
    for child in sorted(loras_root.iterdir()):
        if not child.is_dir():
            continue
        row = _summarize_model_dir(child, hub_jobs=hub_jobs, models_dir=models_dir)
        if row:
            row["kind"] = "lora"
            row["baseModel"] = base_name
            rows.append(row)
    return sorted(rows, key=lambda r: r.get("updatedAt") or 0, reverse=True)


def list_base_models(models_dir=None, hub_jobs: dict | None = None, include_single_fallback: bool = True) -> list[dict]:
    """List available Base Models (and optionally completed Single models usable as LoRA starting bases)."""
    root = current_models_root(models_dir)
    seen = set()
    rows = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            row = _summarize_model_dir(child, hub_jobs=hub_jobs, models_dir=models_dir)
            if not row:
                continue
            if row["kind"] != "base" and not (include_single_fallback and (row["hasBest"] or row["hasLast"])):
                continue
            row["loras"] = list_loras_for_base(row["name"], models_dir=models_dir, hub_jobs=hub_jobs)
            row["lorasCount"] = len(row["loras"])
            seen.add(row["name"])
            rows.append(row)
    # Also surface any base jobs recorded in hub_jobs whose checkpoints exist in legacy runs
    for name, job in (hub_jobs or {}).items():
        if name in seen:
            continue
        meta = parse_job_meta(job)
        if meta["train_mode"] != "base":
            continue
        best = weight_path(name, "best.pt", job=job, models_dir=models_dir)
        last = weight_path(name, "last.pt", job=job, models_dir=models_dir)
        if not (best.is_file() or last.is_file()):
            continue
        mdir = resolve_model_dir(name, job=job, models_dir=models_dir, create=False)
        rows.append({
            "name": name,
            "kind": "base",
            "arch": meta["arch"],
            "baseModel": "",
            "map": meta["map"],
            "kart": meta["kart"],
            "pet": meta["pet"],
            "hasBest": best.is_file(),
            "hasLast": last.is_file(),
            "hasBestLora": False,
            "hasLastLora": False,
            "modelDir": rel_display(mdir),
            "outputDir": rel_display(output_dir(name, job=job, models_dir=models_dir)),
            "loras": list_loras_for_base(name, models_dir=models_dir, hub_jobs=hub_jobs),
            "lorasCount": 0,
            "updatedAt": job.get("ended") or job.get("started") or job.get("submitted") or 0,
            "status": job.get("status", "ready"),
        })
        rows[-1]["lorasCount"] = len(rows[-1]["loras"])
    # Sort dedicated Base Models first, then most recently updated
    return sorted(rows, key=lambda r: (0 if r["kind"] == "base" else 1, -(r.get("updatedAt") or 0)))
