"""Flying-pet (飞宠, category 52) identity, catalog, and CLI/filename marker helpers.

Only category-52 flying pets affect racing physics in KartSim (applied via library `LI` /
`applyFlyingPetSpec` in bench/flying-pet.ts). ItemId 0 / absent means no flying pet and
writes no marker anywhere, preserving all existing job and file names byte-for-byte.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MARKER = "fp"
MARKER_PATTERN = MARKER + r"[1-9]\d{0,5}"
_MARKER_RE = re.compile(rf"^{MARKER}(?P<id>[1-9]\d{{0,5}})$")

STAT_LABELS = (
    ("forwardAccel", "前进加速"),
    ("dragFactor", "风阻系数"),
    ("driftEscapeForce", "漂移脱离力"),
    ("cornerDrawFactor", "弯道加速"),
    ("normalBoosterTime", "个人加速时长"),
    ("teamBoosterTime", "组队加速时长"),
    ("itemBoosterTime", "道具加速时长"),
    ("startForwardAccelSpeed", "竞速起步加速"),
    ("startForwardAccelItem", "道具起步加速"),
)


def normalize(pet) -> int:
    """Return canonical flying-pet itemId (0 = no flying pet). Raises ValueError on invalid input."""
    if pet is None or pet == "" or pet == 0 or pet == "0":
        return 0
    if isinstance(pet, bool):
        raise ValueError(f"飞宠编号无效：{pet!r}")
    if isinstance(pet, int):
        value = pet
    elif isinstance(pet, str) and re.fullmatch(r"\d{1,6}", pet.strip()):
        value = int(pet.strip())
    else:
        raise ValueError(f"飞宠编号必须是 0–999999 的整数：{pet!r}")
    if not 0 <= value <= 999_999:
        raise ValueError(f"飞宠编号超出范围：{value}")
    return value


def from_marker(text: str) -> int:
    """Decode one `fp<id>` marker token; returns 0 when `text` is not a flying-pet marker."""
    match = _MARKER_RE.fullmatch(str(text or ""))
    return int(match["id"]) if match else 0


def stats_summary(stats: dict | None) -> str:
    """Human-readable summary of non-zero flying-pet physics stats."""
    if not isinstance(stats, dict):
        return "无额外竞速属性加成"
    parts = []
    for key, title in STAT_LABELS:
        raw = stats.get(key, 0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if abs(value) > 1e-7:
            rounded = round(value, 4)
            text = f"+{rounded:g}" if rounded > 0 else f"{rounded:g}"
            parts.append(f"{title} {text}")
    return " · ".join(parts) if parts else "无额外竞速属性加成"


def _node_executable(client: Path) -> str:
    root = Path(__file__).resolve().parents[2]
    bundled = root / ".tools" / "node" / ("node.exe" if os.name == "nt" else Path("bin") / "node")
    if bundled.is_file():
        return str(bundled)
    return shutil.which("node") or "node"


def ensure_catalog(client, bench) -> Path | None:
    """Export flying-pets.json next to the game client when sources are newer; cached by mtime."""
    client, bench = Path(client), Path(bench)
    output = client / "flying-pets.json"
    sources = [bench / "flying-pet.ts", bench / "flying-pets.ts"]
    if not all(path.is_file() for path in sources) or not (client / "esbuild-bench.mjs").is_file():
        return output if output.is_file() else None
    if output.is_file() and output.stat().st_mtime >= max(path.stat().st_mtime for path in sources):
        return output
    for path in sources:
        target = client / path.name
        if not target.exists() or target.read_bytes() != path.read_bytes():
            shutil.copyfile(path, target)
    node = _node_executable(client)
    for command in ([node, "esbuild-bench.mjs", "flying-pets.ts", "flying-pets.mjs"], [node, "flying-pets.mjs"]):
        result = subprocess.run(
            command,
            cwd=client,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            raise RuntimeError(f"没能导出飞宠物理资料：{(result.stderr or result.stdout)[-400:]}")
    return output if output.is_file() else None


_CATALOG: dict = {}
_SHOP_CACHE: dict = {}


def _shop_fallback() -> dict:
    """Read category-52 flying pets from api_shop_catalog.json if flying-pets.json is unavailable."""
    shop_path = Path(__file__).resolve().parent.parent / "api" / "api_shop_catalog.json"
    try:
        stamp = shop_path.stat().st_mtime_ns
    except OSError:
        return {}
    if _SHOP_CACHE.get("stamp") != (str(shop_path), stamp):
        pets = {}
        try:
            data = json.loads(shop_path.read_text("utf-8"))
            for item in data.get("items", []):
                if item.get("kind") == "flyingPet" and isinstance(item.get("itemId"), int) and item["itemId"] > 0:
                    pid = item["itemId"]
                    pets[str(pid)] = {
                        "itemId": pid,
                        "internalId": str(item.get("internalId") or ""),
                        "name": str(item.get("name") or f"飞宠 #{pid}"),
                        "stats": {},
                        "summary": "待加载飞宠属性",
                    }
        except (OSError, ValueError):
            pets = {}
        _SHOP_CACHE.update(stamp=(str(shop_path), stamp), data={"version": 1, "pets": pets, "errors": {}})
    return _SHOP_CACHE["data"]


def catalog(client=None) -> dict:
    """Load flying-pets.json as {"pets": {id: entry}, "errors": {...}}, falling back to shop catalog."""
    if client is None:
        client = Path(__file__).resolve().parent.parent / "KartSim-src" / "client"
    path = Path(client) / "flying-pets.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return _shop_fallback()
    if _CATALOG.get("stamp") != (str(path), stamp):
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return _shop_fallback()
        if isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("pets"), dict):
            _CATALOG.update(stamp=(str(path), stamp), data=data)
        else:
            return _shop_fallback()
    return _CATALOG["data"]


def entries(client=None) -> list[dict]:
    """Return all flying-pet entries sorted by itemId (excluding 0 = no flying pet)."""
    pets = (catalog(client).get("pets") or {}).values()
    return sorted(
        (
            {
                "id": int(row["itemId"]),
                "internalId": str(row.get("internalId") or ""),
                "name": str(row.get("name") or f"飞宠 #{row['itemId']}"),
                "stats": dict(row.get("stats") or {}),
                "summary": str(row.get("summary") or stats_summary(row.get("stats"))),
            }
            for row in pets
            if isinstance(row, dict) and isinstance(row.get("itemId"), int) and row["itemId"] > 0
        ),
        key=lambda row: row["id"],
    )


def pet_row(pet, client=None) -> dict | None:
    """Return one flying-pet entry dict, or None for 0 / unknown."""
    pid = normalize(pet)
    if pid == 0:
        return None
    row = (catalog(client).get("pets") or {}).get(str(pid))
    if not isinstance(row, dict):
        return None
    return {
        "id": pid,
        "internalId": str(row.get("internalId") or ""),
        "name": str(row.get("name") or f"飞宠 #{pid}"),
        "stats": dict(row.get("stats") or {}),
        "summary": str(row.get("summary") or stats_summary(row.get("stats"))),
    }


def check(pet, client=None) -> int:
    """Validate and return canonical flying-pet id (0 allowed)."""
    pid = normalize(pet)
    if pid == 0:
        return 0
    pets = catalog(client).get("pets") or {}
    if pets and str(pid) not in pets:
        raise ValueError(f"飞宠编号 {pid} 不在当前可用飞宠目录中。")
    return pid


def short(pet, client=None) -> str:
    """Compact display name for labels and badges; empty string for 0."""
    pid = normalize(pet)
    if pid == 0:
        return ""
    row = pet_row(pid, client)
    return row["name"] if row else f"飞宠 #{pid}"


def label(pet, client=None) -> str:
    """Full display name with itemId; '无飞宠' for 0."""
    pid = normalize(pet)
    if pid == 0:
        return "无飞宠"
    row = pet_row(pid, client)
    return f"{row['name']} (#{pid})" if row else f"飞宠 #{pid}"
