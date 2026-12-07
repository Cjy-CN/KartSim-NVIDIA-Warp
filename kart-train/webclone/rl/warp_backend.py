"""Warp GPU environment backend resolver and dynamic loader for rl/train.py.

Kept as a flat module alongside `train.py` so `farm.PACK_PYTHON` and its AST
import audit stay green while `warp_env` lives as a sibling package.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _ensure_warp_env_on_path() -> None:
    for candidate in (HERE, HERE.parent):
        text = str(candidate)
        if text not in sys.path:
            sys.path.insert(0, text)


def warp_available() -> bool:
    """Return True when CUDA, `warp-lang`, and the `warp_env` package are usable."""
    if not torch.cuda.is_available():
        return False
    if importlib.util.find_spec("warp") is None:
        return False
    _ensure_warp_env_on_path()
    return importlib.util.find_spec("warp_env") is not None


def resolve_env_backend(
    requested: str,
    *,
    device: torch.device,
    racing: bool,
    remote_workers: int = 0,
    sim_for: str = "",
    auto_load: bool = False,
    async_update: bool = False,
    environ: dict | None = None,
) -> str:
    """Resolve `--env-backend` (`auto`, `warp`, `node`) to `'warp'` or `'node'`."""
    env = os.environ if environ is None else environ
    if requested == "auto" and env.get("KART_ENV_BACKEND") in ("warp", "node"):
        requested = env["KART_ENV_BACKEND"]
    if requested == "node":
        return "node"
    if requested == "warp":
        if racing:
            return "node"
        if device.type != "cuda":
            raise ValueError("--env-backend warp requires a CUDA device (got --device " + str(device) + ")")
        if remote_workers or sim_for:
            raise ValueError("--env-backend warp cannot be combined with --remote-workers / --sim-for")
        if auto_load:
            raise ValueError("--env-backend warp cannot be combined with --auto-load")
        if async_update:
            raise ValueError("--env-backend warp cannot be combined with --async-update")
        if not warp_available():
            raise ValueError("--env-backend warp requested, but `warp-lang` or `warp_env` is not available")
        return "warp"
    # requested == "auto"
    if (
        not racing
        and device.type == "cuda"
        and not remote_workers
        and not sim_for
        and not auto_load
        and not async_update
        and not env.get("KART_ENV_SERVER")
        and warp_available()
    ):
        return "warp"
    return "node"


def effective_graph_steps(rollout: int, requested: int, *, explicit: bool) -> int:
    """Validate or adapt `--graph-steps` against the active rollout length `T`."""
    rollout = int(rollout)
    requested = int(requested)
    if requested < 0:
        raise ValueError("--graph-steps must be >= 0")
    if requested == 0:
        return 0
    if rollout % requested == 0:
        return requested
    if explicit:
        raise ValueError(f"--rollout ({rollout}) must be divisible by --graph-steps ({requested})")
    for cand in range(min(requested, rollout), 1, -1):
        if rollout % cand == 0:
            return cand
    return 0


def load_warp_components():
    """Dynamically load `(WarpKartVecEnv, RolloutGraphRunner, ZeroSyncPpoLearner)`."""
    _ensure_warp_env_on_path()
    vec_mod = importlib.import_module("warp_env.vec_env")
    ppo_mod = importlib.import_module("warp_env.ppo_ops")
    return vec_mod.WarpKartVecEnv, vec_mod.RolloutGraphRunner, ppo_mod.ZeroSyncPpoLearner
