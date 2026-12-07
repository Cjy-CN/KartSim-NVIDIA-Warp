"""Race mode and speed settings shared by training, drivers, exports and replays.

The default race (个人赛, 国服, 标准速度) keeps the original names and
arguments. A different choice gets one stable ASCII marker in job and file
names, for example ``-team-cn-s3`` or ``-cnretro-l1``.

A kart's garage build (改装, kart_build.py) rides along as an optional fourth
value: the stock kart leaves the race a triple, exactly as before; a built kart
makes it ``(mode, version, tier, build)`` and adds ``-kb<code>`` to names. A
build changes the kart's physics, so models, drivers and replays are kept
apart by it in the same way as by mode and speed.
"""

from __future__ import annotations

import flying_pet
import kart_build

DEFAULT_MODE = "个人"
DEFAULT_VERSION = "国服"
DEFAULT_TIER = "标准"
DEFAULT = (DEFAULT_MODE, DEFAULT_VERSION, DEFAULT_TIER)

MODES = ("个人", "组队")
BOOSTER = {"个人": 0, "组队": 1}

# The numeric SpeedType value the game passes to createVehicleParameters.
SPEEDS = {
    "国服": {
        "标准": 7,
        "无限": 4,
        "真无限": 6,
        "S0": 3,
        "S1": 0,
        "S2": 1,
        "S3": 2,
    },
    "国服复古": {"新手": 0, "初级": 1, "L3": 2, "L2": 3, "L1": 4, "Pro": 5},
    "韩服复古": {"新手": 0, "初级": 1, "L3": 2, "L2": 3, "L1": 4, "Pro": 5},
}
TIERS = {version: tuple(values) for version, values in SPEEDS.items()}

# Empty means "do not write a marker": the defaults stay byte-for-byte old names.
SPEED_TAGS = {
    ("国服", "无限"): "cn-inf",
    ("国服", "真无限"): "cn-inf2",
    ("国服", "S0"): "cn-s0",
    ("国服", "S1"): "cn-s1",
    ("国服", "S2"): "cn-s2",
    ("国服", "S3"): "cn-s3",
    ("国服复古", "新手"): "cnretro-newbie",
    ("国服复古", "初级"): "cnretro-junior",
    ("国服复古", "L3"): "cnretro-l3",
    ("国服复古", "L2"): "cnretro-l2",
    ("国服复古", "L1"): "cnretro-l1",
    ("国服复古", "Pro"): "cnretro-pro",
    ("韩服复古", "新手"): "krretro-newbie",
    ("韩服复古", "初级"): "krretro-junior",
    ("韩服复古", "L3"): "krretro-l3",
    ("韩服复古", "L2"): "krretro-l2",
    ("韩服复古", "L1"): "krretro-l1",
    ("韩服复古", "Pro"): "krretro-pro",
}
_TAG_TO_SPEED = {(version, tag): (version, tier) for (version, tier), tag in SPEED_TAGS.items()}
# Longest first so parsing cn-inf2 never leaves a stray 2 after cn-inf.
MARKERS = tuple(sorted({"team", *SPEED_TAGS.values()}, key=lambda value: (-len(value), value)))
TAG_PATTERN = "(?:" + "|".join(MARKERS) + "|" + kart_build.MARKER_PATTERN + "|" + flying_pet.MARKER_PATTERN + ")"


def normalize(mode=None, version=None, tier=None, build=None, pet=None):
    """Return and validate the canonical race tuple.

    - Stock kart, no flying pet: ``(mode, version, tier)`` (3-tuple, byte-compatible with DEFAULT)
    - Built kart, no flying pet: ``(mode, version, tier, build)`` (4-tuple)
    - Equipped flying pet: ``(mode, version, tier, build, pet)`` (5-tuple, ``build`` is ``""`` when stock)
    """
    mode = mode or DEFAULT_MODE
    version = version or DEFAULT_VERSION
    tier = tier or DEFAULT_TIER
    if mode not in BOOSTER:
        raise ValueError(f"模式不认识：{mode}。可用：{'、'.join(MODES)}")
    if version not in SPEEDS:
        raise ValueError(f"速度版本不认识：{version}。可用：{'、'.join(SPEEDS)}")
    if tier not in SPEEDS[version]:
        raise ValueError(f"{version} 没有速度档 {tier}。可用：{'、'.join(SPEEDS[version])}")
    build = kart_build.normalize(build)
    pet = flying_pet.normalize(pet)
    if pet:
        return (mode, version, tier, build, pet)
    return (mode, version, tier, build) if build else (mode, version, tier)


def build_of(race):
    """The garage build code of a race, "" for the stock kart."""
    return race[3] if race is not None and len(race) > 3 else ""


def pet_of(race):
    """The flying-pet itemId of a race, 0 for no flying pet."""
    return int(race[4]) if race is not None and len(race) > 4 else 0


def fields(race):
    """The race as the keys every saved row uses; ``build`` and ``pet`` are only written when non-default."""
    race = normalize(*race)
    row = {"mode": race[0], "speedVersion": race[1], "speedTier": race[2]}
    if build_of(race):
        row["build"] = build_of(race)
    if pet_of(race):
        row["pet"] = pet_of(race)
    return row


def from_row(row, default=None):
    """The race a saved row (driver file, sidecar, page request) describes; absent keys are the defaults."""
    row = row if isinstance(row, dict) else {}
    pet = row.get("pet") if "pet" in row else row.get("flyingPet")
    if isinstance(pet, dict):
        pet = pet.get("itemId") if pet.get("equipped") else 0
    try:
        return normalize(row.get("mode"), row.get("speedVersion"), row.get("speedTier"), row.get("build"), pet)
    except ValueError:
        if default is None:
            raise
        return default


def option(args, name, default=""):
    args = args or ()
    return args[args.index(name) + 1] if name in args[:-1] else default


def from_args(args):
    """Read a job's race options; old jobs without them are the default race."""
    return normalize(option(args, "--mode", DEFAULT_MODE),
                     option(args, "--speed-version", DEFAULT_VERSION),
                     option(args, "--speed-tier", DEFAULT_TIER),
                     option(args, "--kart-build", ""),
                     option(args, "--flying-pet", "0"))


def speed(mode=None, version=None, tier=None, build=None, pet=None):
    _, version, tier = normalize(mode, version, tier)
    return SPEEDS[version][tier]


def booster(mode=None):
    mode, _, _ = normalize(mode)
    return BOOSTER[mode]


def tag(mode=None, version=None, tier=None, build=None, pet=None, separator="-"):
    """Filename/job suffix. Empty for the default race with the stock kart and no flying pet."""
    race = normalize(mode, version, tier, build, pet)
    mode, version, tier = race[:3]
    built = build_of(race)
    pet_id = pet_of(race)
    parts = []
    if mode != DEFAULT_MODE:
        parts.append("team")
    marker = SPEED_TAGS.get((version, tier))
    if marker:
        parts.append(marker)
    if built:
        parts.append(kart_build.MARKER + built)
    if pet_id:
        parts.append(f"{flying_pet.MARKER}{pet_id}")
    return "".join(separator + part for part in parts)


def label(mode=None, version=None, tier=None, build=None, pet=None):
    race = normalize(mode, version, tier, build, pet)
    mode, version, tier = race[:3]
    built, pet_id = build_of(race), pet_of(race)
    return (f"{mode} · {version} · {tier}"
            + (f" · 改装 {kart_build.label(built)}" if built else "")
            + (f" · 飞宠 {flying_pet.short(pet_id)}" if pet_id else ""))


def short_label(mode=None, version=None, tier=None, build=None, pet=None):
    race = normalize(mode, version, tier, build, pet)
    mode, version, tier = race[:3]
    built, pet_id = build_of(race), pet_of(race)
    text = f"{mode} · {tier}" if version == DEFAULT_VERSION else f"{mode} · {version} · {tier}"
    return (text
            + (f" · 改装 {kart_build.short(built)}" if built else "")
            + (f" · 飞宠 {flying_pet.short(pet_id)}" if pet_id else ""))


def cli_args(mode=None, version=None, tier=None, build=None, pet=None):
    """Only non-default values are written, preserving the old argument list."""
    race = normalize(mode, version, tier, build, pet)
    mode, version, tier = race[:3]
    built, pet_id = build_of(race), pet_of(race)
    result = []
    if mode != DEFAULT_MODE:
        result += ["--mode", mode]
    if version != DEFAULT_VERSION:
        result += ["--speed-version", version]
    if tier != DEFAULT_TIER:
        result += ["--speed-tier", tier]
    if built:
        result += ["--kart-build", built]
    if pet_id:
        result += ["--flying-pet", str(pet_id)]
    return result


def from_markers(markers):
    """Decode the race markers found in a filename."""
    mode, version, tier = DEFAULT
    build = ""
    pet_id = 0
    for marker in markers:
        if marker == "team":
            mode = "组队"
            continue
        if kart_build.from_marker(marker):
            build = kart_build.from_marker(marker)
            continue
        if flying_pet.from_marker(marker):
            pet_id = flying_pet.from_marker(marker)
            continue
        found = next((value for (_, tagged), value in _TAG_TO_SPEED.items() if tagged == marker), None)
        if found:
            version, tier = found
    return normalize(mode, version, tier, build, pet_id)


def split_markers(text):
    """Return the marker tokens at the start of a ``-a-b-c`` suffix."""
    import re
    if not text:
        return ()
    return tuple(re.findall(rf"(?<![A-Za-z0-9]){TAG_PATTERN}(?![A-Za-z0-9])", text))


def matches(job, race=None):
    """Whether a job belongs to ``race``; None means "any race"."""
    return race is None or from_args(job.get("args", ())) == normalize(*race)
