"""Local checkpoint library, separate from the running hub's job database."""
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import frequency
import model_registry
import model_store
import race_options

MAX_BYTES = 64 * 1024 * 1024
BASE_MAX_BYTES = 256 * 1024 * 1024  # allow larger Pro/XL Base Model checkpoints too
FILENAME = re.compile(
    rf"(?P<track>[A-Za-z0-9_]+)-k(?P<kart>\d+)(?P<race>(?:-{race_options.TAG_PATTERN})*)(?:-rpt(?P<repeat>\d+))?"
    r"-(?P<which>best|last)-(?P<score>\d+\.\d{3}|unknown|unfinished)\.pt", re.I)
BASE_FILENAME = re.compile(
    r"^(?P<stem>[A-Za-z0-9_.-]{1,64}?)(?:-(?P<which>best|last)(?:-(?P<score>\d+\.\d{3}|unknown|unfinished))?)?\.pt$", re.I)


def imported_jobs(state, runs):
    result = {}
    for path in (state / "imported-models").glob("*.json"):
        try:
            job = json.loads(path.read_text("utf-8"))
            which = job["imported"]["which"]
            if (re.fullmatch(r"import-[a-f0-9]{24}", path.stem) or job.get("imported", {}).get("kind") == "base") \
                    and job["status"] == "imported" \
                    and model_store.weight_path(path.stem, f"{which}.pt", job=job, runs_dir=runs).is_file():
                result[path.stem] = job
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


def _load_safe_checkpoint(payload: bytes) -> dict:
    import numpy as np
    import torch
    numpy_core = np._core if hasattr(np, "_core") else np.core
    allowed = [(numpy_core.multiarray.scalar, "numpy._core.multiarray.scalar"),
               (numpy_core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allowed.extend(type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64", "uint32", "uint64", "bool"))
    with torch.serialization.safe_globals(allowed):
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def import_base_model(filename, payload, state, runs, name_override=""):
    """Import an external Base Model checkpoint (any registered backbone) into `models/<name>/`."""
    import torch
    from action_space import checkpoint_heads
    if not payload or len(payload) > BASE_MAX_BYTES:
        raise ValueError("底模 PT 文件为空或超过 256 MB。")
    match = BASE_FILENAME.fullmatch(Path(filename).name)
    if not match:
        raise ValueError("请上传有效的 .pt 模型文件。")
    try:
        checkpoint = _load_safe_checkpoint(payload)
        arch = model_registry.infer_arch(checkpoint)
        spec = model_registry.get_backbone(arch)
        heads = checkpoint_heads(checkpoint)
        policy = model_registry.build_policy(arch, heads=heads)
        policy.load_state_dict(checkpoint["policy"], strict=True)
        if any(not torch.isfinite(value).all().item() for value in policy.state_dict().values()):
            raise ValueError("底模包含无效数值。")
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("底模 PT 文件无效、架构不兼容，或包含不支持的序列化对象。") from error

    which = (match["which"] or "best").lower()
    raw_name = name_override or match["stem"]
    base_name = model_store.sanitize_slug(raw_name, fallback="imported-base")
    if not base_name.startswith("base-"):
        base_name = f"base-{base_name}"[:64]
    digest = hashlib.sha256(payload).hexdigest()

    mdir = model_store.resolve_model_dir(base_name, {"train_mode": "base", "arch": arch}, runs_dir=runs, create=True)
    out_dir = model_store.output_dir(base_name, {"train_mode": "base", "arch": arch}, runs_dir=runs, create=True)
    target = mdir / f"{which}.pt"
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(target)
    if which != "best" and not (mdir / "best.pt").is_file():
        shutil.copyfile(target, mdir / "best.pt")

    args_saved = checkpoint.get("args") if isinstance(checkpoint.get("args"), dict) else {}
    (out_dir / "config.json").write_text(json.dumps({**args_saved, "train_mode": "base", "arch": arch}, indent=2, ensure_ascii=False), "utf-8")
    model_store.write_manifest(mdir, {
        "name": base_name,
        "kind": "base",
        "arch": arch,
        "importedFilename": filename,
        "sha256": digest,
        "obsDim": spec.obs_dim,
        "heads": list(heads),
    })

    library = state / "imported-models"
    library.mkdir(parents=True, exist_ok=True)
    job = {
        "worker": "本地导入底模",
        "status": "imported",
        "submitted": time.time(),
        "args": ["--train-mode", "base", "--arch", arch, "--map", str(args_saved.get("map") or "village_R01"), "--hours", "0"],
        "imported": {"filename": filename, "which": which, "kind": "base", "arch": arch, "sha256": digest},
    }
    (library / f"{base_name}.json").write_text(json.dumps(job, ensure_ascii=False), "utf-8")
    return {
        "ok": True,
        "name": base_name,
        "kind": "base",
        "arch": arch,
        "modelDir": model_store.rel_display(mdir),
        "text": f"已导入底模 {base_name}（架构 {arch}），存放于 {model_store.rel_display(mdir)}，可直接用于 LoRA 微调。",
    }


def import_model(filename, payload, state, runs, tracks, kart_ids):
    match = FILENAME.fullmatch(filename)
    if not match:
        raise ValueError("文件名应为 赛道-k车型[-模式/速度标记][-rptN]-best或last-秒数.pt，"
                         "例如 village_R01-k1587-best-95.621.pt、"
                         "village_R01-k1587-team-cn-s3-rpt4-best-95.621.pt。")
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("PT 文件为空或超过 64 MB。")
    track = next((row["track"] for row in tracks if row["track"].lower() == match["track"].lower()), None)
    kart, which = int(match["kart"]), match["which"].lower()
    race = race_options.from_markers(race_options.split_markers(match["race"] or ""))
    if track is None or kart not in kart_ids:
        raise ValueError("文件名中的赛道或车型不可训练，请检查编号。")
    # Never use the trainer's unrestricted pickle loader on an uploaded file.
    import numpy as np
    import torch
    from action_space import checkpoint_heads
    from train import Policy
    try:
        # Training statistics can contain NumPy scalars. Support the numeric
        # constructors used by NumPy 1/2 without enabling arbitrary pickle code.
        numpy_core = np._core if hasattr(np, "_core") else np.core
        allowed = [(numpy_core.multiarray.scalar, "numpy._core.multiarray.scalar"),
                   (numpy_core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
        allowed.extend(type(np.dtype(kind)) for kind in ("float32", "float64", "int32", "int64", "uint32", "uint64", "bool"))
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        args = checkpoint["args"]
        if not isinstance(args, dict) or not isinstance(args.get("map"), str) \
                or args["map"].lower() != track.lower() or int(args.get("kart", 0)) != kart:
            raise ValueError("PT 内部的赛道或车型与文件名不一致。")
        repeat = int(args.get("repeat", frequency.DEFAULT_REPEAT))
        if not frequency.valid(repeat):
            raise ValueError("PT 内部的操作频率超出支持范围。")
        saved_race = race_options.normalize(args.get("mode"), args.get("speed_version"), args.get("speed_tier"),
                                            args.get("kart_build"), args.get("flying_pet"))
        if saved_race != race:
            raise ValueError("文件名中的模式、速度或改装标记和 PT 内部记录不一致。")
        marked = match["repeat"]
        if marked is None:
            if repeat != frequency.DEFAULT_REPEAT:
                raise ValueError(f"非默认操作频率要在文件名标出：-rpt{repeat}")
        elif int(marked) != repeat:
            raise ValueError("文件名中的 repeat 和 PT 内部记录不一致。")
        heads = checkpoint_heads(checkpoint)
        if checkpoint["policy"]["obs_mean"].shape != (82,):
            raise ValueError("只支持当前 82 输入的模型，旧版观测结构不能继续训练。")
        policy = Policy(82, heads=heads)
        policy.load_state_dict(checkpoint["policy"], strict=True)
        if any(not torch.isfinite(value).all().item() for value in policy.state_dict().values()):
            raise ValueError("模型包含无效数值。")
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("PT 文件无效、结构不兼容，或包含不支持的序列化对象。") from error
    score = match["score"].lower()
    seconds = float(score) if score not in ("unknown", "unfinished") else None
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("文件名中的用时必须大于零。")
    digest = hashlib.sha256(payload).hexdigest()
    name = "import-" + hashlib.sha256(
        f"{track}:{kart}:{which}:{score}:{race}:{digest}".encode()).hexdigest()[:24]
    library = state / "imported-models"
    library.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    metadata = library / f"{name}.json"
    if metadata.is_file() and model_store.weight_path(name, f"{which}.pt", runs_dir=runs).is_file():
        return {"ok": True, "name": name, "track": track, "kart": kart, "start": name + (":last" if which == "last" else ""),
                **race_options.fields(race),
                "text": "这个模型已经导入，已定位到对应赛道和车型。"}
    train_args = ["--map", track, "--kart", str(kart), "--hours", "0", "--rules", str(args.get("rules", 1)),
                  *race_options.cli_args(*race)]
    if repeat != frequency.DEFAULT_REPEAT:
        train_args += ["--repeat", str(repeat)]
    job = {"worker": "本地导入", "status": "imported", "submitted": time.time(), "args": train_args,
           "imported": {"filename": filename, "which": which, "seconds": seconds, "sha256": digest,
                        "repeat": repeat, **race_options.fields(race)}}
    # Publish metadata last, so incomplete uploads can never appear as selectable sources.
    target_folder = model_store.resolve_model_dir(name, job, runs_dir=runs, create=True)
    with tempfile.TemporaryDirectory(prefix="model-import-", dir=target_folder.parent) as scratch:
        staged = Path(scratch) / f"{which}.pt"
        staged.write_bytes(payload)
        staged.replace(target_folder / staged.name)
        if not model_store.is_legacy_runs_override(runs):
            out_dir = model_store.output_dir(name, job, runs_dir=runs, create=True)
            (out_dir / "config.json").write_text(json.dumps(args, indent=2, ensure_ascii=False), "utf-8")
            model_store.write_manifest(target_folder, {
                "name": name, "kind": "single", "arch": "mlp_82", "map": track, "kart": kart,
                "build": race_options.build_of(race), "pet": race_options.pet_of(race),
                "importedFilename": filename, "bestSeconds": seconds,
            })
        staged_meta = Path(scratch) / "metadata.json"
        staged_meta.write_text(json.dumps(job, ensure_ascii=False), "utf-8")
        shutil.move(str(staged_meta), str(metadata))
    return {"ok": True, "name": name, "track": track, "kart": kart, "start": name + (":last" if which == "last" else ""),
            **race_options.fields(race),
            "text": f"已导入 {filename}，可在“从哪个模型接着练”中选择。文件名用时仅作标注，续练后重新计成绩。"}
