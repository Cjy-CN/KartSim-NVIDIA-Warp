"""Authoritative Warp asset exporter bridge and binary cache loader.

Automatically bundles and runs ``bench/export-warp-assets.ts`` inside
``webclone/KartSim-src/client`` (reusing 100% of upstream TypeScript parsers,
stationary road admission, moving obstacle admission, rail.bml registry, and
kart catalog/garage-build tuning) and loads compact binary buffers into NumPy
or GPU Warp arrays.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

WEBCLONE = Path(__file__).resolve().parent.parent
BENCH = WEBCLONE / "bench"
RL = WEBCLONE / "rl"
PACKED = (WEBCLONE / "env-server.mjs").is_file() and not (WEBCLONE / "KartSim-src" / "client").is_dir()
CLIENT = WEBCLONE if PACKED else WEBCLONE / "KartSim-src" / "client"
CACHE_DIR = (WEBCLONE / ".cache" / "warp-assets") if PACKED else (WEBCLONE.parent / ".cache" / "warp-assets")

SCHEMA_VERSION = 1

DTYPE_MAP = {
    "float32": np.float32,
    "float64": np.float64,
    "int32": np.int32,
    "uint32": np.uint32,
    "uint8": np.uint8,
    "int64": np.int64,
}


def canonical_track_id(track: str) -> str:
    """Normalize track identifier whether passed as bare id, filename, or virtual-wall id."""
    name = Path(track).name
    if name.lower().endswith("-track.1s"):
        name = name[:-9]
    return name


def base_track_id(track: str) -> str:
    """Strip optional virtual-wall suffix ``<base>-vw-<slug>``."""
    tid = canonical_track_id(track)
    return tid.split("-vw-", 1)[0]


def _run_node(args: list[str], cwd: Path) -> str:
    res = subprocess.run(
        ["node", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"node {' '.join(args)} failed (code={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def ensure_exporter_bundle(client_dir: Path = CLIENT) -> Path:
    """Copy and bundle ``export-warp-assets.ts`` next to the game client sources."""
    out = client_dir / "export-warp-assets.mjs"
    src = BENCH / "export-warp-assets.ts"
    if not src.is_file():
        if out.is_file():
            return out
        raise FileNotFoundError(f"Missing {out} and source {src}")
    dst = client_dir / "export-warp-assets.ts"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
    # Rebuild whenever export-warp-assets.ts or core bench sources changed
    deps = [dst]
    for name in ("kartenv.ts", "kartrl.ts", "foundation-sensors.ts", "ray-grid.ts", "rail-config.ts", "finish-context.ts", "obstacle-scene.ts", "kart-build.ts", "flying-pet.ts"):
        src_dep = BENCH / name
        p = client_dir / name
        if src_dep.is_file() and (not p.exists() or p.read_bytes() != src_dep.read_bytes()):
            shutil.copyfile(src_dep, p)
        if p.exists():
            deps.append(p)
    newest = max(p.stat().st_mtime for p in deps)
    if not out.exists() or out.stat().st_mtime < newest:
        _run_node(["esbuild-bench.mjs", "export-warp-assets.ts", "export-warp-assets.mjs"], client_dir)
    return out


def ensure_track_file(track_id: str, client_dir: Path = CLIENT) -> Path:
    """Unpack ``<base>-track.1s`` if not already extracted."""
    base = base_track_id(track_id)
    out = client_dir / f"{base}-track.1s"
    if out.is_file():
        return out
    rho_mjs = client_dir / "rho-extract.mjs"
    if not rho_mjs.exists():
        shutil.copyfile(BENCH / "rho-extract.ts", client_dir / "rho-extract.ts")
        _run_node(["esbuild-bench.mjs", "rho-extract.ts", "rho-extract.mjs"], client_dir)
    _run_node(["rho-extract.mjs", base, "track.1s", out.name], client_dir)
    if not out.is_file():
        raise FileNotFoundError(f"Failed to extract {out}")
    return out


@dataclass
class WarpTrackAssets:
    cache_key: str
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @property
    def capabilities(self) -> dict[str, Any]:
        return self.meta["capabilities"]

    @property
    def track_id(self) -> str:
        return str(self.meta["trackId"])


def compute_cache_key(
    track_path: Path,
    track_id: str,
    laps: int,
    kart_item_id: int,
    kart_build: str,
    speed_version: str,
    speed_grade: int,
    booster: bool,
    shortcut_walls: bool,
    equal_branches: bool,
    virtual_walls: str,
    dual_boost: str,
    flying_pet: int = 0,
    client_dir: Path = CLIENT,
) -> str:
    h = hashlib.sha256()
    h.update(f"schema:{SCHEMA_VERSION}\0".encode())
    h.update(track_path.read_bytes())
    exporter_src = BENCH / "export-warp-assets.ts"
    if exporter_src.is_file():
        h.update(exporter_src.read_bytes())
    mark = client_dir.parent / ".kartshare-upstream"
    if mark.is_file():
        h.update(mark.read_bytes())
    profiles_sha = client_dir / "kart-profiles.sha256"
    if profiles_sha.is_file():
        h.update(profiles_sha.read_bytes())
    if virtual_walls and Path(virtual_walls).is_file():
        h.update(Path(virtual_walls).read_bytes())
    cfg = {
        "trackId": canonical_track_id(track_id),
        "laps": int(laps),
        "kartItemId": int(kart_item_id),
        "kartBuild": str(kart_build or ""),
        "speedVersion": str(speed_version or "国服"),
        "speedGrade": int(speed_grade),
        "booster": bool(booster),
        "shortcutWalls": bool(shortcut_walls),
        "equalBranches": bool(equal_branches),
        "dualBoost": str(dual_boost or "auto"),
    }
    if int(flying_pet or 0) > 0:
        cfg["flyingPet"] = int(flying_pet)
        pets_json = client_dir / "flying-pets.json"
        if pets_json.is_file():
            h.update(pets_json.read_bytes())
    h.update(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:24]


def load_binary_bundle(prefix: Path, cache_key: str) -> WarpTrackAssets:
    meta = json.loads(Path(f"{prefix}.meta.json").read_text("utf-8"))
    raw = Path(f"{prefix}.bin").read_bytes()
    arrays: dict[str, np.ndarray] = {}
    for name, desc in meta["buffers"].items():
        dtype = DTYPE_MAP[desc["dtype"]]
        shape = tuple(int(x) for x in desc["shape"])
        count = int(np.prod(shape)) if shape else 1
        itemsize = np.dtype(dtype).itemsize
        off = int(desc["offset"])
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).reshape(shape).copy()
        arrays[name] = arr
    return WarpTrackAssets(cache_key=cache_key, meta=meta, arrays=arrays)


def load_or_export_assets(
    track: str,
    laps: int = 2,
    kart_item_id: int = 0,
    kart_build: str = "",
    speed_version: str = "国服",
    speed_grade: int = 7,
    booster: bool = False,
    shortcut_walls: bool = False,
    equal_branches: bool = False,
    virtual_walls: str = "",
    dual_boost: str = "auto",
    flying_pet: int = 0,
    client_dir: Path = CLIENT,
    cache_dir: Path = CACHE_DIR,
    force_export: bool = False,
) -> WarpTrackAssets:
    """Return cached binary Warp track/vehicle assets, exporting via Node if stale."""
    tid = canonical_track_id(track)
    track_path = Path(track) if Path(track).is_file() else ensure_track_file(tid, client_dir)
    key = compute_cache_key(
        track_path=track_path,
        track_id=tid,
        laps=laps,
        kart_item_id=kart_item_id,
        kart_build=kart_build,
        speed_version=speed_version,
        speed_grade=speed_grade,
        booster=booster,
        shortcut_walls=shortcut_walls,
        equal_branches=equal_branches,
        virtual_walls=virtual_walls,
        dual_boost=dual_boost,
        flying_pet=flying_pet,
        client_dir=client_dir,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = cache_dir / f"{tid}-{key}"
    meta_file = Path(f"{prefix}.meta.json")
    bin_file = Path(f"{prefix}.bin")
    if force_export or not (meta_file.is_file() and bin_file.is_file()):
        ensure_exporter_bundle(client_dir)
        argv = [
            "export-warp-assets.mjs",
            str(prefix),
            track_path.name if track_path.parent.resolve() == client_dir.resolve() else str(track_path.resolve()),
            tid,
            str(int(laps)),
            str(int(kart_item_id)),
            str(kart_build or ""),
            str(speed_version or "国服"),
            str(int(speed_grade)),
            "1" if booster else "0",
            "1" if shortcut_walls else "0",
            "1" if equal_branches else "0",
            str(Path(virtual_walls).resolve()) if virtual_walls else "",
            str(dual_boost or "auto"),
            str(int(flying_pet or 0)),
        ]
        _run_node(argv, client_dir)
    return load_binary_bundle(prefix, key)


def load_ksv_reference_arrays(path: str) -> dict[str, Any]:
    """Load and preprocess a KSV reference JSON into flat GPU-ready NumPy arrays matching ksv-reference.ts."""
    data = json.loads(Path(path).read_text("utf-8"))
    if data.get("format") != "kart-ksv-reference-v1":
        raise ValueError(f"Unknown KSV reference format: {data.get('format')}")
    samples = data["samples"]
    times = np.array([float(r[0]) for r in samples], dtype=np.float64)
    progress = np.array([max(0.0, float(r[1])) for r in samples], dtype=np.float64)
    line = data["line"]
    line_prog = np.array([float(r[0]) for r in line], dtype=np.float64)
    line_x = np.array([float(r[1]) for r in line], dtype=np.float64)
    line_z = np.array([float(r[2]) for r in line], dtype=np.float64)
    spans: list[list[float]] = []
    n_line = len(line_prog)
    for i in range(n_line - 1):
        if np.hypot(line_x[i + 1] - line_x[i], line_z[i + 1] - line_z[i]) > 8.0:
            s, e = i, i + 1
            while s > 0 and np.hypot(line_x[s] - line_x[s - 1], line_z[s] - line_z[s - 1]) < 0.5:
                s -= 1
            while e + 1 < n_line and np.hypot(line_x[e + 1] - line_x[e], line_z[e + 1] - line_z[e]) < 0.5:
                e += 1
            spans.append([line_prog[s] - 10.0, line_prog[e] + 10.0])
    spans.sort(key=lambda x: x[0])
    merged: list[list[float]] = []
    for sp in spans:
        if merged and sp[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], sp[1])
        else:
            merged.append(sp)
    gap_lo = np.array([m[0] for m in merged], dtype=np.float64) if merged else np.zeros(0, dtype=np.float64)
    gap_hi = np.array([m[1] for m in merged], dtype=np.float64) if merged else np.zeros(0, dtype=np.float64)
    return {
        "track": str(data["track"]),
        "time_ms": float(data["timeMs"]),
        "finish_progress": float(data["finishProgress"]),
        "finish_speed": float(data["finishSpeed"]),
        "times": times,
        "progress": progress,
        "line_progress": line_prog,
        "line_x": line_x,
        "line_z": line_z,
        "gap_lo": gap_lo,
        "gap_hi": gap_hi,
    }


def audit_trainable_maps(limit: int = 0) -> dict[str, Any]:
    """Scan trainable tracks in ``rl/maps.json`` and report actual admitted capabilities."""
    maps_data = json.loads((RL / "maps.json").read_text("utf-8"))
    rows = maps_data if isinstance(maps_data, list) else maps_data.get("maps", [])
    trainable = [r for r in rows if r.get("trainable")]
    if limit > 0:
        trainable = trainable[:limit]
    summary = {"total": len(trainable), "exported": 0, "failed": [], "tracks": {}}
    for row in trainable:
        tid = str(row.get("id") or row.get("track") or "")
        if not tid:
            continue
        try:
            assets = load_or_export_assets(tid, laps=int(row.get("laps") or 2))
            summary["exported"] += 1
            summary["tracks"][tid] = assets.capabilities
        except Exception as exc:
            summary["failed"].append({"track": tid, "error": str(exc)})
    return summary
