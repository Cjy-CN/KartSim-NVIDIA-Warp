#!/usr/bin/env python3
"""High-Throughput Pro PPO Trainer for KartSim (NVIDIA Warp GPU + Authoritative Node Eval).

Upgrades over baseline train.py:
- Zero-copy NVIDIA Warp GPU physics & RL backend (`--env-backend warp`, `ProRolloutGraphRunner` CUDA Graph)
  paired with authoritative Node V8 race evaluation (`env-server.mjs`) for official `.ksv` & `best_fingering.json`.
- 16-step Temporal Sliding Window + 12-Gate Multi-Scale Spatial Route Encoder (137-dim observation).
- Asymmetric ResMLP Actor (512) & Twin-Gamma Critic (768, [V_short(0.995), V_long(0.9992)]).
- Potential-Based Kinetic Energy + Nitro Conservation Shaping (PBRS) + Step Time Cost to cure myopia.
- Hard >= 0.15s (10 ticks = 160ms in-game time) per-key independent release->repress constraint:
  enforced jointly via KartEnv/Warp gate + exact per-head Action Masking + native manual dual-boost ("keys").
- Smooth live curriculum annealing (in-place GPU `dyn_weights` update without recapturing CUDA Graphs).
- Automatic .ksv + AI-leaderboard standard fingering (.json) export & cooldown compliance audit on every eval.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _cand in (HERE, HERE.parent):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import fingering
import flying_pet
import kart_build
import model_store
import race_options
import train as base
import virtual_walls
import warp_backend
from action_space import HEADS, encode_actions
from pro_model import (
    DEFAULT_WINDOW,
    DYN_DIM,
    DYN_INDICES,
    PRO_OBS_DIM,
    HistoryWindowBuffer,
    ProPolicy,
    verify_fingering_cooldown,
)

OBS_DRIFTING = 7
OBS_WALL = 15
OBS_MINI_BOOST = 16
OBS_BOOSTER = 17
OBS_DUAL_BOOST = 18
OBS_EXCEEDING = 21


def cosine_interp(start: float, end: float, frac: float) -> float:
    f = min(1.0, max(0.0, frac))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * f))


def send_curriculum_weights(env: base.VecEnv, gauge_r: float, time_p: float, kin_s: float, nit_s: float) -> None:
    payload = b"U" + struct.pack("<ffff", float(gauge_r), float(time_p), float(kin_s), float(nit_s))
    for w in env.workers:
        w.send(payload)


def drive_race_pro(policy: ProPolicy, env: base.VecEnv, device: torch.device, deterministic: bool,
                   repeat: int, window: int) -> tuple[str, float, float, str, dict]:
    """Run one full timed race from official start with sliding-window history."""
    raw_obs_np = env.reset()
    hist = HistoryWindowBuffer(1, window=window, device=device)
    obs_t = torch.from_numpy(raw_obs_np).to(device)
    win_t = hist.reset_all(obs_t)

    counts = {"boosters": 0, "mini_boosts": 0, "dual_boosts": 0, "exceeds": 0}
    was = {k: 0.0 for k in counts}
    collisions, touching = 0, False
    drifting = steps = 0
    previous = raw_obs_np[0].copy()
    speed_sum = 0.0
    last_charge = last_use = final_500_at = None

    while True:
        with torch.no_grad():
            action, _, _ = policy.act(obs_t, win_t, deterministic=deterministic)
        nxt_np, final_np, tail = env.step(encode_actions(action.cpu().numpy()))
        result_obs = final_np if tail[0, 1] != 0 else nxt_np
        current = result_obs[0]

        contact = bool(current[OBS_WALL] > 0.5)
        collisions += int(contact and not touching)
        touching = contact
        steps += 1
        drifting += int(current[OBS_DRIFTING] > 0.5)
        speed_sum += max(0.0, float(current[0]) * 60.0 * 3.6)

        for key, idx in (
            ("boosters", OBS_BOOSTER),
            ("mini_boosts", OBS_MINI_BOOST),
            ("dual_boosts", OBS_DUAL_BOOST),
            ("exceeds", OBS_EXCEEDING),
        ):
            counts[key] += int(current[idx] > 0.5 and was[key] <= 0.5)
            was[key] = float(current[idx])

        elapsed = float(tail[0, 4]) * repeat * base.TICK_S
        if tail[0, 2] == 1:
            elapsed = float(tail[0, 5]) / 1000.0
        remaining = float(previous[81]) * 1000.0
        if remaining <= 500.0 and final_500_at is None:
            final_500_at = (steps - 1) * repeat * base.TICK_S
        if current[11] > previous[11] + 1e-5 or current[12] > previous[12] + 0.25:
            last_charge = remaining
        if current[12] < previous[12] - 0.25 or (current[OBS_BOOSTER] > 0.5 and previous[OBS_BOOSTER] <= 0.5):
            last_use = remaining
        previous = current.copy()

        if tail[0, 1] != 0:
            outcome = base.OUTCOMES[int(tail[0, 2])]
            seconds = float(tail[0, 5]) / 1000.0 if outcome == "finished" else float(tail[0, 4]) * repeat * base.TICK_S
            progress_m = float(tail[0, 3])
            mean_kmh = speed_sum / max(1, steps)
            end_nitro = round(float(current[12]) * 2)
            end_gauge = float(current[11])
            did = (
                f"boosters={counts['boosters']} dual={counts['dual_boosts']} "
                f"mini={counts['mini_boosts']} exceeds={counts['exceeds']} "
                f"drifting={drifting / max(steps, 1):.0%} collisions={collisions} "
                f"mean_kmh={mean_kmh:.1f} end_nitro={end_nitro} end_gauge={end_gauge:.2f}"
            )
            stats = {
                **counts,
                "drifting_ratio": round(drifting / max(steps, 1), 4),
                "collisions": collisions,
                "mean_kmh": round(mean_kmh, 2),
                "end_nitro": end_nitro,
                "end_gauge": round(end_gauge, 3),
                "last_charge_m": None if last_charge is None else round(last_charge, 1),
                "last_use_m": None if last_use is None else round(last_use, 1),
                "final_500_s": (
                    round(elapsed - final_500_at, 3)
                    if outcome == "finished" and final_500_at is not None
                    else None
                ),
            }
            return outcome, float(seconds), progress_m, did, stats

        obs_t = torch.from_numpy(nxt_np).to(device)
        win_t = hist.step(obs_t)


def race_with_watchdog(policy: ProPolicy, env: base.VecEnv, device: torch.device, deterministic: bool,
                       repeat: int, window: int, stop_file: Path | None = None):
    done = threading.Event()
    interrupted: list[str] = []

    def watch():
        limit_s = max(60.0, base.eval_wall_seconds(repeat) * 2.0)
        deadline = time.monotonic() + limit_s
        while not done.wait(0.25):
            reason = (
                "stop requested"
                if stop_file is not None and stop_file.exists()
                else f"evaluation wall-clock timeout (limit={limit_s:g} s)"
                if time.monotonic() >= deadline
                else None
            )
            if reason is None:
                continue
            interrupted.append(reason)
            for worker in env.workers:
                if worker.proc is not None:
                    try:
                        worker.proc.kill()
                    except ProcessLookupError:
                        pass
            return

    watchdog = threading.Thread(target=watch, daemon=True)
    watchdog.start()
    try:
        res = drive_race_pro(policy, env, device, deterministic, repeat, window)
    except (SystemExit, OSError):
        if not interrupted:
            raise
        res = None
    finally:
        done.set()
        watchdog.join()
    if interrupted:
        raise InterruptedError(interrupted[0])
    return res


def compute_gae(rew: torch.Tensor, done: torch.Tensor, val: torch.Tensor, last_val: torch.Tensor,
                trunc_boot: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised backward GAE scan over (T, B) with exact truncation bootstrap."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", default="pirate_R01")
    ap.add_argument("--name", default="pirate_R01_k1587_pro")
    ap.add_argument("--kart", type=int, default=1587)
    ap.add_argument("--laps", type=int, default=0)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--warp-envs", type=int, default=int(os.environ.get("KART_WARP_ENVS", "2048")),
                    help="override total parallel GPU envs B when --env-backend resolves to warp (0 = workers * envs)")
    ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto",
                    help="rollout simulation backend: NVIDIA Warp GPU ('warp') or Node child pool ('node')")
    ap.add_argument("--warp-parity", choices=("fast", "strict"), default="fast",
                    help="Warp sensors: fast (LBVH floor probes) or strict (grid). Both use grid-based wheel contact.")
    ap.add_argument("--graph-steps", type=int, default=32,
                    help="rollout steps K captured per CUDA Graph replay in Warp mode (0 = eager stream)")
    ap.add_argument("--pipeline", type=int, default=2)
    ap.add_argument("--rollout", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--min-repress-ticks", type=int, default=10,
                    help="minimum 16ms physics ticks between key release and next press (10 = 160ms >= 150ms)")
    ap.add_argument("--episode-steps", type=int, default=1500)
    ap.add_argument("--official", type=float, default=0.30)
    ap.add_argument("--flying-start", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wall-penalty", type=float, default=0.4)
    ap.add_argument("--wall-speed-penalty", type=float, default=0.20)
    ap.add_argument("--gauge-init", type=float, default=28.0)
    ap.add_argument("--gauge-zero-frac", type=float, default=0.35,
                    help="fraction of planned training duration at which additive gauge reward reaches 0")
    ap.add_argument("--time-penalty-init", type=float, default=6.0)
    ap.add_argument("--time-penalty-final", type=float, default=15.0)
    ap.add_argument("--kinetic-shaping", type=float, default=0.35)
    ap.add_argument("--nitro-shaping-init", type=float, default=16.0)
    ap.add_argument("--nitro-shaping-final", type=float, default=10.0)
    ap.add_argument("--gamma-short", type=float, default=0.995)
    ap.add_argument("--lam-short", type=float, default=0.95)
    ap.add_argument("--gamma-long", type=float, default=0.9992)
    ap.add_argument("--lam-long", type=float, default=0.98)
    ap.add_argument("--short-adv-weight", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.012)
    ap.add_argument("--entropy-final", type=float, default=0.0025)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--max-kl", type=float, default=0.035)
    ap.add_argument("--actor-dim", type=int, default=512)
    ap.add_argument("--critic-dim", type=int, default=768)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--rollback-patience", type=int, default=5)
    ap.add_argument("--rollback-regression", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-last", action="store_true")
    ap.add_argument("--init", default="")
    ap.add_argument("--race", action="store_true")
    ap.add_argument("--ksv", default="")
    ap.add_argument("--trajectory", default="")
    ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
    ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
    ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
    ap.add_argument("--kart-build", default="")
    ap.add_argument("--flying-pet", type=int, default=0)
    ap.add_argument("--models-dir", default="")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    race_setting = race_options.normalize(args.mode, args.speed_version, args.speed_tier, args.kart_build, args.flying_pet)
    args.kart_build = race_options.build_of(race_setting)
    args.flying_pet = race_options.pet_of(race_setting)
    device = base.choose_device(args.device, racing=args.race)
    if isinstance(device, tuple):
        device = device[0]
    torch.set_num_threads(max(1, args.torch_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    resolved_backend = warp_backend.resolve_env_backend(
        args.env_backend, device=device, racing=args.race,
    )
    use_warp = (resolved_backend == "warp")

    if base.PACKED:
        weight_dir = HERE / "runs" / args.name
        out = weight_dir
    else:
        weight_dir = model_store.resolve_model_dir(args.name, {"train_mode": "single", "arch": "pro_137"},
                                                   models_dir=args.models_dir or None, create=True)
        out = model_store.output_dir(args.name, {"train_mode": "single", "arch": "pro_137"},
                                     models_dir=args.models_dir or None, create=True)
    weight_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    track, about = base.prepare(args.map)
    virtual_wall_file = virtual_walls.wall_file(args.map)
    args.profile_digest = base.kart_profile_digest(args.kart)
    args.laps = args.laps or int(about["laps"])
    heads = list(HEADS)

    base_env_vars = {
        **os.environ,
        "KART_PRO_OBS": "1",
        "KART_MIN_REPRESS_TICKS": str(args.min_repress_ticks),
        "KART_DUAL_BOOST": "keys",
        "KART_TIME_PENALTY": str(args.time_penalty_init),
        "KART_KINETIC_SHAPING": str(args.kinetic_shaping),
        "KART_NITRO_SHAPING": str(args.nitro_shaping_init),
        "KART_SHAPING_GAMMA": str(args.gamma_long),
    }

    look = base.CLIENT / "result_r01.ksv"

    def make_eval_env(ksv_path: Path | None = None, traj_path: Path | None = None,
                      allow_partial_traj: bool = False, driver_name: str = "AI") -> base.VecEnv:
        """Always evaluate on authoritative Node V8 (`env-server.mjs`) for official .ksv & fingering.json!"""
        ev = dict(base_env_vars)
        if ksv_path is not None and look.is_file():
            ev["KART_KSV"] = str(ksv_path.resolve())
            ev["KART_KSV_LOOK"] = str(look.resolve())
            ev["KART_KSV_NAME"] = driver_name
            ev["KART_KSV_KART"] = str(args.kart)
        if traj_path is not None:
            ev["KART_TRAJECTORY"] = str(traj_path.resolve())
            if allow_partial_traj:
                ev["KART_TRAJECTORY_PARTIAL"] = "1"
        max_eval_steps = int(300.0 / (args.repeat * base.TICK_S))
        return base.VecEnv([
            base.Worker(
                track, 1, 999, "eval", args.repeat, max_eval_steps, 1.0, args.laps,
                kart=args.kart, env=ev, steer_choices=4, finish_aware=True, finish_drift_guard=False,
                race=race_setting, virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "",
            )
        ])

    policy = ProPolicy(
        obs_dim=PRO_OBS_DIM,
        heads=heads,
        window=args.window,
        actor_dim=args.actor_dim,
        critic_dim=args.critic_dim,
    ).to(device)
    optim = torch.optim.AdamW(policy.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    state = {
        "steps": 0,
        "rounds": 0,
        "best": None,
        "farthest_m": 0.0,
        "ret_var": 1.0,
        "ret_count": 1e-4,
        "elapsed_hours": 0.0,
    }

    ckpt_path = None
    if args.race:
        ckpt_path = Path(args.init) if args.init else (weight_dir / "best.pt")
    elif args.resume:
        cand = weight_dir / "last.pt" if (args.resume_last or not (weight_dir / "best.pt").is_file()) else (weight_dir / "best.pt")
        if cand.is_file():
            ckpt_path = cand
    elif args.init:
        ckpt_path = Path(args.init)

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        if args.resume and "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
            state.update(ckpt["state"])
            print(f"Resumed from {ckpt_path} at steps={state['steps']}, best={state['best']}", flush=True)
        elif args.init and not args.race:
            for k in ("ret_var", "ret_count"):
                if k in ckpt.get("state", {}):
                    state[k] = ckpt["state"][k]
            print(f"Initialized weights from {ckpt_path}", flush=True)

    if args.race:
        ksv_out = Path(args.ksv) if args.ksv else None
        traj_out = Path(args.trajectory) if args.trajectory else None
        eval_env = make_eval_env(ksv_out, traj_out, allow_partial_traj=True, driver_name="AI")
        try:
            outcome, sec, prog, did, stats = race_with_watchdog(
                policy, eval_env, device, True, args.repeat, args.window
            )
            audit_msg = ""
            if traj_out and traj_out.is_file():
                audit = verify_fingering_cooldown(traj_out, min_repress_ms=150)
                rank_err = fingering.ranking_problems(json.loads(traj_out.read_text("utf-8")), traj_out.stat().st_size)
                audit_msg = f" | cooldown_ok={audit['ok']} min_gaps={audit['minGapMsByAction']} rank_err={len(rank_err)}"
            print(f"RESULT map={args.map} kart={args.kart} outcome={outcome} time={sec:.3f}s progress={prog:.0f}m {did}{audit_msg}", flush=True)
        finally:
            eval_env.close()
        return

    (out / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), "utf-8")

    runner = None
    eff_graph_steps = 0
    if use_warp:
        vec_mod = importlib.import_module("warp_env.vec_env")
        WarpKartVecEnv = vec_mod.WarpKartVecEnv
        ProRolloutGraphRunner = vec_mod.ProRolloutGraphRunner
        total_b = args.warp_envs if args.warp_envs > 0 else (args.workers * args.envs)
        if total_b >= 2048:
            if args.minibatch < 16384:
                args.minibatch = 16384
            if args.eval_every < 20:
                args.eval_every = 20
        eff_graph_steps = warp_backend.effective_graph_steps(
            args.rollout, args.graph_steps, explicit=("--graph-steps" in sys.argv),
        )
        env = WarpKartVecEnv(
            args.map,
            num_envs=total_b,
            seed=args.seed,
            mode="train",
            repeat=args.repeat,
            max_steps=args.episode_steps,
            official_prob=args.official,
            laps=args.laps,
            gauge_reward=args.gauge_init,
            flying_start=args.flying_start,
            wall_penalty=args.wall_penalty,
            start_section=-1,
            kart=args.kart,
            kart_build=args.kart_build,
            flying_pet=args.flying_pet,
            finish_aware=True,
            finish_drift_guard=False,
            wall_speed_penalty=args.wall_speed_penalty,
            race_booster=bool(race_options.booster(race_setting[0])),
            race_speed=int(race_options.speed(*race_setting)),
            race_version=str(race_setting[1]),
            virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "",
            dual_boost="keys",
            min_repress_ticks=args.min_repress_ticks,
            pro_obs=True,
            time_penalty=args.time_penalty_init,
            kinetic_shaping=args.kinetic_shaping,
            nitro_shaping=args.nitro_shaping_init,
            shaping_gamma=args.gamma_long,
            parity=args.warp_parity,
            device=device,
        )
        B, T, D, K = env.total, args.rollout, env.obs_dim, args.window
        groups, spans = [], []
    else:
        def make_train_worker(i: int) -> base.Worker:
            return base.Worker(
                track, args.envs, args.seed * 100 + i, "train", args.repeat, args.episode_steps,
                args.official, args.laps, gauge_reward=args.gauge_init, flying=args.flying_start,
                wall_penalty=args.wall_penalty, start_section=-1, kart=args.kart, env=base_env_vars,
                wall_speed_penalty=args.wall_speed_penalty, steer_choices=4, finish_aware=True,
                finish_drift_guard=False, race=race_setting,
                virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "",
            )

        env = base.VecEnv([make_train_worker(i) for i in range(args.workers)])
        B, T, D, K = env.total, args.rollout, env.obs_dim, args.window
        groups = base.pipeline_groups(len(env.workers), args.pipeline)
        spans = [(lo * env.n, hi * env.n) for lo, hi in groups]

    assert D == PRO_OBS_DIM, f"Expected obs_dim={PRO_OBS_DIM}, got {D}"
    param_cnt = sum(p.numel() for p in policy.parameters())
    print(
        f"PRO_TRAIN backend={resolved_backend}"
        f"{f'({args.warp_parity},graph={eff_graph_steps})' if use_warp else ''} "
        f"map={args.map} ({about.get('name', '')}) kart={args.kart} lapLength={env.lap_length:.0f}m "
        f"laps={args.laps} total_envs={B} rollout={T} window={K} obsDim={D} "
        f"minRepressMs={args.min_repress_ticks * 16} params={param_cnt / 1e6:.2f}M device={device}",
        flush=True,
    )

    def save_ckpt(path: Path) -> None:
        target = weight_dir / path.name if path.parent == out and path.suffix == ".pt" else path
        tmp = target.with_suffix(".tmp")
        torch.save(
            {
                "policy": base.to_cpu(policy.state_dict()),
                "optim": base.to_cpu(optim.state_dict()),
                "state": state,
                "args": vars(args),
                "heads": heads,
                "arch": "pro_137_xl" if args.actor_dim >= 768 else "pro_137",
                "model_kind": "single",
                "pro_version": 1,
            },
            tmp,
        )
        tmp.replace(target)
        if not base.PACKED:
            model_store.write_manifest(weight_dir, {
                "name": args.name, "kind": "single",
                "arch": "pro_137_xl" if args.actor_dim >= 768 else "pro_137",
                "map": args.map, "kart": args.kart, "build": args.kart_build, "pet": args.flying_pet,
                "bestSeconds": state.get("best"), "steps": state.get("steps"), "rounds": state.get("rounds"),
            })

    hist = None
    obs = None
    if use_warp:
        obs_gpu = env.reset_gpu(force_mode=1)
        if state["steps"] == 0:
            warm_hist = HistoryWindowBuffer(B, window=K, device=device)
            warm_hist.reset_all(obs_gpu)
            warm_obs = [obs_gpu.clone()]
            for _ in range(120):
                with torch.no_grad():
                    act, _, _ = policy.act(obs_gpu, warm_hist.buf, deterministic=False)
                can_up = ~(obs_gpu[:, 89] > 1e-5)
                force_up = (torch.rand(B, device=device) < 0.8) & can_up
                act[:, 1] = torch.where(force_up, torch.ones_like(act[:, 1]), act[:, 1])
                obs_gpu, _, _, done_gpu = env.step_gpu(act)
                warm_hist.step(obs_gpu, done_gpu != 0)
                warm_obs.append(obs_gpu.clone())
            policy.update_norm(torch.cat(warm_obs, dim=0))
            env.reset_gpu(force_mode=1)
        torch.cuda.synchronize(device)
        runner = ProRolloutGraphRunner(
            env,
            policy,
            T=T,
            gamma_long=args.gamma_long,
            dyn_indices=DYN_INDICES,
            window=K,
            graph_steps=eff_graph_steps,
            ret_var=state["ret_var"],
            ret_count=state["ret_count"],
        )
        obs_buf = runner.obs_buf
        win_buf = runner.win_buf
        act_buf = runner.act_buf
        logp_buf = runner.logp_buf
        rew_buf = runner.rew_buf
        done_buf = runner.done_buf
        val_buf = runner.val_buf
        trunc_boot_buf = runner.trunc_boot_buf
    else:
        hist = HistoryWindowBuffer(B, window=K, device=device)
        obs = torch.from_numpy(env.reset()).to(device)
        hist.reset_all(obs)

        if state["steps"] == 0:
            warm_obs = [obs]
            for _ in range(120):
                with torch.no_grad():
                    act, _, _ = policy.act(obs, hist.buf, deterministic=False)
                can_up = ~(obs[:, 89] > 1e-5)
                force_up = (torch.rand(B, device=device) < 0.8) & can_up
                act[:, 1] = torch.where(force_up, torch.ones_like(act[:, 1]), act[:, 1])
                nxt_np, _, tail = env.step(encode_actions(act.cpu().numpy()))
                obs = torch.from_numpy(nxt_np).to(device)
                hist.step(obs, torch.from_numpy(tail[:, 1] != 0).to(device))
                warm_obs.append(obs)
            policy.update_norm(torch.cat(warm_obs, dim=0))
            obs = torch.from_numpy(env.reset()).to(device)
            hist.reset_all(obs)

        obs_buf = torch.empty((T, B, D), dtype=torch.float32, device=device)
        win_buf = torch.empty((T, B, K, DYN_DIM), dtype=torch.float16, device=device)
        act_buf = torch.empty((T, B, len(heads)), dtype=torch.long, device=device)
        logp_buf = torch.empty((T, B), dtype=torch.float32, device=device)
        rew_buf = torch.empty((T, B), dtype=torch.float32, device=device)
        done_buf = torch.empty((T, B), dtype=torch.float32, device=device)
        val_buf = torch.empty((T, B, 2), dtype=torch.float32, device=device)
        trunc_boot_buf = torch.zeros((T, B, 2), dtype=torch.float32, device=device)

    csv_path = out / "progress.csv"
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if new_csv:
        csv_writer.writerow([
            "round", "decisions", "hours", "fps", "sim_x", "speed_kmh", "episode_m",
            "fell", "stalled", "entropy", "kl", "v_loss", "gauge_r", "time_p",
            "race_outcome", "race_s", "race_m", "best_s", "min_repress_ms", "cooldown_ok",
        ])
    metrics_jsonl = (out / "metrics.jsonl").open("a", encoding="utf-8")

    returns_acc = np.zeros(B, dtype=np.float64)
    started = time.time()
    prior_hours = float(state.get("elapsed_hours", 0.0))
    deadline = started + args.hours * 3600.0
    last_periodic_save = started

    def learn(last_val: torch.Tensor, cur_entropy_coef: float):
        adv_s, ret_s = compute_gae(
            rew_buf, done_buf, val_buf[:, :, 0], last_val[:, 0], trunc_boot_buf[:, :, 0],
            args.gamma_short, args.lam_short,
        )
        adv_l, ret_l = compute_gae(
            rew_buf, done_buf, val_buf[:, :, 1], last_val[:, 1], trunc_boot_buf[:, :, 1],
            args.gamma_long, args.lam_long,
        )
        N_tot = T * B
        flat_obs = obs_buf.reshape(N_tot, D)
        flat_win = win_buf.reshape(N_tot, K, DYN_DIM)
        flat_act = act_buf.reshape(N_tot, len(heads))
        flat_logp = logp_buf.reshape(N_tot)
        flat_adv_s = adv_s.reshape(N_tot)
        flat_adv_l = adv_l.reshape(N_tot)
        flat_ret = torch.stack([ret_s.reshape(N_tot), ret_l.reshape(N_tot)], dim=-1)

        kls, v_losses, entropies = [], [], []
        kl_stopped = False
        w_s = args.short_adv_weight
        w_l = 1.0 - w_s

        for _ in range(args.epochs):
            for idx in torch.randperm(N_tot, device=device).split(args.minibatch):
                b_obs = flat_obs[idx]
                b_win = flat_win[idx]
                b_act = flat_act[idx]
                logp, entropy, values = policy.evaluate(b_obs, b_win, b_act)

                as_norm = (flat_adv_s[idx] - flat_adv_s[idx].mean()) / (flat_adv_s[idx].std() + 1e-8)
                al_norm = (flat_adv_l[idx] - flat_adv_l[idx].mean()) / (flat_adv_l[idx].std() + 1e-8)
                a = w_s * as_norm + w_l * al_norm
                a = (a - a.mean()) / (a.std() + 1e-8)

                ratio = (logp - flat_logp[idx]).exp()
                pi_loss = -torch.min(ratio * a, ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * a).mean()
                v_loss = 0.5 * ((values - flat_ret[idx]).pow(2).sum(dim=-1)).mean()
                loss = pi_loss + 0.5 * v_loss - cur_entropy_coef * entropy.mean()

                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optim.step()

                with torch.no_grad():
                    new_logp = policy.evaluate(b_obs, b_win, b_act)[0]
                    log_ratio = new_logp - flat_logp[idx]
                    approx_kl = (log_ratio.exp() - 1.0 - log_ratio).mean().item()
                kls.append(approx_kl)
                v_losses.append(v_loss.item())
                entropies.append(entropy.mean().item())
                if args.max_kl and approx_kl > args.max_kl:
                    kl_stopped = True
                    break
            if kl_stopped:
                break

        policy.update_norm(flat_obs)
        return kls, v_losses, entropies

    try:
        while time.time() < deadline and not (out / "STOP").exists():
            round_start = time.time()
            sim_s = 0.0
            frac = min(1.0, max(0.0, (time.time() - started) / max(1.0, args.hours * 3600.0)))

            # Smooth curriculum schedule:
            gauge_r = (
                cosine_interp(args.gauge_init, 0.0, frac / max(1e-4, args.gauge_zero_frac))
                if frac < args.gauge_zero_frac
                else 0.0
            )
            time_p = cosine_interp(args.time_penalty_init, args.time_penalty_final, min(1.0, frac / 0.40))
            kin_s = args.kinetic_shaping
            nit_s = cosine_interp(args.nitro_shaping_init, args.nitro_shaping_final, frac)
            cur_lr = cosine_interp(args.lr, args.lr_final, frac)
            cur_ent = cosine_interp(args.entropy, args.entropy_final, frac)
            for pg in optim.param_groups:
                pg["lr"] = cur_lr

            if use_warp:
                runner.update_reward_weights(gauge_r, time_p, kin_s, nit_s)
                _, _, _, _, _, _, _, _, last_val = runner.run_round_async()
                upd_t0 = time.time()
                kls, v_losses, entropies = learn(last_val, cur_ent)
                torch.cuda.synchronize(device)
                upd_s = time.time() - upd_t0

                rstats = runner.read_round_stats_after_sync()
                sim_s = rstats["sim_s"]
                state["ret_var"] = rstats["ret_var"]
                state["ret_count"] = rstats["ret_count"]
                ep_cnt = rstats["ep_count"]
                outcomes = rstats["outcomes"]
                episodes = max(1, ep_cnt)
                mean_ep_m = float(rstats["ep_m_sum"] / episodes) if ep_cnt > 0 else 0.0
                mean_kmh = float(rstats["ep_m_sum"] / max(rstats["ep_s_sum"], 1e-6)) * 3.6 if ep_cnt > 0 else 0.0
            else:
                send_curriculum_weights(env, gauge_r, time_p, kin_s, nit_s)
                ep_m, ep_s = [], []
                outcomes = np.zeros(len(base.OUTCOMES))
                trunc_boot_buf.zero_()

                def launch(group: int, t: int, cur_obs: torch.Tensor) -> None:
                    lo, hi = spans[group]
                    cur_win = hist.buf[lo:hi]
                    with torch.no_grad():
                        action, logp, val = policy.act(cur_obs, cur_win, deterministic=False)
                    obs_buf[t, lo:hi] = cur_obs
                    win_buf[t, lo:hi] = cur_win.half()
                    act_buf[t, lo:hi] = action
                    logp_buf[t, lo:hi] = logp
                    val_buf[t, lo:hi] = val
                    env.send_actions(encode_actions(action.cpu().numpy()), *groups[group])

                for g, (lo, hi) in enumerate(spans):
                    launch(g, 0, obs[lo:hi])

                for t in range(T):
                    next_obs = torch.empty_like(obs)
                    tail = np.empty((B, 6), dtype=np.float32)
                    for g, (lo, hi) in enumerate(spans):
                        t0 = time.time()
                        part_nxt, part_final, tail[lo:hi] = env.receive(*groups[g])
                        sim_s += time.time() - t0

                        part_cut = np.nonzero(tail[lo:hi, 1] == 2)[0]
                        if len(part_cut):
                            f_obs = torch.from_numpy(part_final[part_cut]).to(device)
                            f_dyn = f_obs.index_select(-1, hist.dyn_idx)
                            prev_win = hist.buf[lo + part_cut]
                            f_win = torch.cat([prev_win[:, 1:, :], f_dyn.unsqueeze(1)], dim=1)
                            with torch.no_grad():
                                trunc_boot_buf[t, lo + part_cut] = policy.value(f_obs, f_win)

                        cur_obs = torch.from_numpy(part_nxt).to(device)
                        done_slice = torch.from_numpy(tail[lo:hi, 1] != 0).to(device)
                        hist.step(cur_obs, done_slice, env_slice=slice(lo, hi))
                        next_obs[lo:hi] = cur_obs
                        if t + 1 < T:
                            launch(g, t + 1, cur_obs)

                    reward = tail[:, 0].astype(np.float64)
                    done = tail[:, 1]
                    returns_acc = returns_acc * args.gamma_long + reward
                    batch_var = returns_acc.var()
                    total_cnt = state["ret_count"] + B
                    state["ret_var"] = (state["ret_var"] * state["ret_count"] + batch_var * B) / total_cnt
                    state["ret_count"] = total_cnt
                    scale_std = float(state["ret_var"] ** 0.5 + 1e-8)

                    rew_buf[t] = torch.from_numpy((reward / scale_std).astype(np.float32)).to(device)
                    done_buf[t] = torch.from_numpy((done != 0).astype(np.float32)).to(device)

                    ended = np.nonzero(done)[0]
                    if len(ended):
                        returns_acc[ended] = 0.0
                        for i in ended:
                            ep_m.append(float(tail[i, 3]))
                            ep_s.append(float(tail[i, 4]) * args.repeat * base.TICK_S)
                            outcomes[int(tail[i, 2])] += 1
                    obs = next_obs

                with torch.no_grad():
                    last_val = policy.value(obs, hist.buf)
                upd_t0 = time.time()
                kls, v_losses, entropies = learn(last_val, cur_ent)
                upd_s = time.time() - upd_t0

                episodes = max(1, len(ep_m))
                mean_ep_m = float(np.mean(ep_m)) if ep_m else 0.0
                mean_kmh = float(np.sum(ep_m) / max(np.sum(ep_s), 1e-6)) * 3.6 if ep_m else 0.0

            state["steps"] += T * B
            state["rounds"] += 1
            round_s = time.time() - round_start
            fps = (T * B) / max(round_s, 1e-6)
            sim_x = fps * args.repeat * base.TICK_S
            total_hours = prior_hours + (time.time() - started) / 3600.0
            state["elapsed_hours"] = total_hours

            fell_rate = float(outcomes[2] / episodes)
            stall_rate = float((outcomes[3] + outcomes[4]) / episodes)
            mean_ent = base.average(entropies)
            mean_kl = base.average(kls)
            mean_vl = base.average(v_losses)

            line = (
                f"round {state['rounds']:4d} | steps={state['steps'] / 1e6:6.2f}M | "
                f"fps={fps:6.0f} ({sim_x:5.0f}x) | kmh={mean_kmh:5.1f} ep={mean_ep_m:5.0f}m "
                f"fell={fell_rate:.2f} stall={stall_rate:.2f} | ent={mean_ent:.2f} kl={mean_kl:.4f} "
                f"vl={mean_vl:.3f} | cur(g={gauge_r:.1f},tp={time_p:.1f},ns={nit_s:.1f},lr={cur_lr:.1e}) "
                f"| sim={sim_s / max(round_s, 1e-6):.0%} upd={upd_s / max(round_s, 1e-6):.0%}"
            )

            eval_record = None
            min_gap_ms = ""
            cd_ok_str = ""
            eval_outcome, eval_s_str, eval_m_str = "", "", ""

            if time.time() - last_periodic_save >= 900.0:
                save_ckpt(out / "last.pt")
                last_periodic_save = time.time()

            if state["rounds"] % args.eval_every == 0:
                save_ckpt(out / "last.pt")
                last_periodic_save = time.time()
                rec_dir = out / "records"
                rec_dir.mkdir(parents=True, exist_ok=True)
                pend_ksv = rec_dir / f".pending-{state['rounds']}.ksv"
                pend_traj = rec_dir / f".pending-{state['rounds']}.json"
                pend_ksv.unlink(missing_ok=True)
                pend_traj.unlink(missing_ok=True)

                eval_env = make_eval_env(pend_ksv, pend_traj, allow_partial_traj=True, driver_name=f"R{state['rounds']}")
                try:
                    det_out, det_s, det_m, det_did, det_stats = race_with_watchdog(
                        policy, eval_env, device, True, args.repeat, args.window, out / "STOP"
                    )
                except InterruptedError as err:
                    det_out, det_s, det_m, det_did, det_stats = "truncated", 0.0, 0.0, str(err), {}
                finally:
                    eval_env.close()

                audit = {"ok": True, "minGapMsByAction": {}, "pressCounts": {}, "violations": []}
                rank_problems: list[str] = []
                if pend_traj.is_file():
                    audit = verify_fingering_cooldown(pend_traj, min_repress_ms=150)
                    if det_out == "finished":
                        rank_problems = fingering.ranking_problems(
                            json.loads(pend_traj.read_text("utf-8")), pend_traj.stat().st_size
                        )
                min_gaps = list(audit["minGapMsByAction"].values())
                min_gap_val = min(min_gaps) if min_gaps else (args.min_repress_ticks * 16)
                min_gap_ms = str(min_gap_val)
                cd_ok_str = "1" if audit["ok"] else "0"

                improved = (
                    det_out == "finished"
                    and audit["ok" ]
                    and len(rank_problems) == 0
                    and (state["best"] is None or det_s < state["best"])
                )
                if improved:
                    state["best"] = det_s
                    state["regression_evals"] = 0
                    save_ckpt(out / "best.pt")
                    tag_base = f"{state['rounds']:05d}-{det_s:.3f}s"
                    if pend_ksv.is_file():
                        final_ksv = rec_dir / f"{tag_base}.ksv"
                        pend_ksv.replace(final_ksv)
                        shutil.copyfile(final_ksv, out / "best.ksv")
                    if pend_traj.is_file():
                        final_traj = rec_dir / f"{tag_base}-fingering.json"
                        pend_traj.replace(final_traj)
                        shutil.copyfile(final_traj, out / "best_fingering.json")
                    (rec_dir / f"{tag_base}-meta.json").write_text(
                        json.dumps(
                            {
                                "round": state["rounds"],
                                "steps": state["steps"],
                                "hours": round(total_hours, 3),
                                "seconds": round(det_s, 3),
                                "progress_m": round(det_m, 1),
                                "stats": det_stats,
                                "fingering_audit": audit,
                                "ranking_problems": rank_problems,
                                "backend": resolved_backend,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        "utf-8",
                    )
                    line += f"\n  ★ NEW BEST {det_s:.3f}s! Saved best.pt, {tag_base}.ksv & {tag_base}-fingering.json"
                else:
                    pend_ksv.unlink(missing_ok=True)
                    pend_traj.unlink(missing_ok=True)

                base.record_farthest(state, det_m, lambda: save_ckpt(out / "farthest.pt"))

                if not improved and state["best"] is not None and args.rollback_patience:
                    regressed = base.materially_regressed(det_out, det_s, state["best"], args.rollback_regression)
                    state["regression_evals"] = state.get("regression_evals", 0) + 1 if regressed else 0
                    if state["regression_evals"] >= args.rollback_patience and (out / "best.pt").is_file():
                        best_ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
                        policy.load_state_dict(best_ckpt["policy"])
                        state["regression_evals"] = 0
                        line += f"\n  ↺ ROLLBACK restored best.pt ({state['best']:.3f}s) after {args.rollback_patience} regressions"

                eval_outcome, eval_s_str, eval_m_str = det_out, f"{det_s:.3f}", f"{det_m:.0f}"
                line += (
                    f"\n  EVAL round={state['rounds']} {det_out} {det_s:.3f}s ({det_m:.0f}m) "
                    f"{det_did} | minRepress={min_gap_val}ms cdOk={audit['ok']} | best={state['best']}"
                )
                eval_record = {
                    "outcome": det_out,
                    "seconds": round(det_s, 3),
                    "progress_m": round(det_m, 1),
                    "stats": det_stats,
                    "min_repress_ms": min_gap_val,
                    "cooldown_ok": audit["ok"],
                    "press_counts": audit["pressCounts"],
                }

            csv_writer.writerow([
                state["rounds"], state["steps"], f"{total_hours:.3f}", f"{fps:.0f}", f"{sim_x:.0f}",
                f"{mean_kmh:.1f}", f"{mean_ep_m:.0f}", f"{fell_rate:.2f}", f"{stall_rate:.2f}",
                f"{mean_ent:.3f}", f"{mean_kl:.4f}", f"{mean_vl:.4f}", f"{gauge_r:.2f}", f"{time_p:.2f}",
                eval_outcome, eval_s_str, eval_m_str, state["best"] or "", min_gap_ms, cd_ok_str,
            ])
            csv_file.flush()
            metrics_jsonl.write(
                json.dumps(
                    {
                        "ts": round(time.time(), 1),
                        "round": state["rounds"],
                        "steps": state["steps"],
                        "hours": round(total_hours, 4),
                        "fps": round(fps, 1),
                        "sim_x": round(sim_x, 1),
                        "mean_kmh": round(mean_kmh, 2),
                        "ep_m": round(mean_ep_m, 1),
                        "fell": round(fell_rate, 3),
                        "stall": round(stall_rate, 3),
                        "entropy": round(mean_ent, 4),
                        "kl": round(mean_kl, 5),
                        "v_loss": round(mean_vl, 4),
                        "best": state["best"],
                        "farthest_m": round(state["farthest_m"], 1),
                        "backend": resolved_backend,
                        "eval": eval_record,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            metrics_jsonl.flush()
            print(line, flush=True)
    finally:
        save_ckpt(out / "last.pt")
        csv_file.close()
        metrics_jsonl.close()
        env.close()
        print(
            f"PRO_RESULT stopped after {state['steps']} decisions ({state['rounds']} rounds), best={state['best']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
