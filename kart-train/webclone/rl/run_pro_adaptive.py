#!/usr/bin/env python3
"""Plateau-Aware Multi-Stage Adaptive Cosine Controller for Single-Kart Single-Track Pro RL Training.

Orchestrates endless / multi-stage `train_pro.py` runs:
1. Bootstrap stage (if `best.pt` does not exist yet): smooth live curriculum annealing
   additive gauge reward -> 0 while ramping time penalty & PBRS kinetic/nitro shaping.
2. Once `best.pt` exists, cycles complementary 2.0-hour cosine-annealed polish regimes
   (`apex_curb_explorer_2h` -> `ultra_precision_polish_2h` -> `kinetic_speed_maximizer_2h`)
   resuming strictly from `best.pt`, and triggers an early clean stage transition whenever
   improvement over the last `PLATEAU_WINDOW_EVALS` evaluations drops below `MIN_IMPROVEMENT_SEC`.

Usage (from `kart-train/` or `kart-train/webclone/rl/`):
  python webclone/rl/run_pro_adaptive.py --map pirate_R01 --kart 1587 --warp-envs 2048
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

ADAPTIVE_REGIMES = [
    {
        "name": "apex_curb_explorer_2h",
        "desc": "2h narrow-canyon explore->harvest arc: 50% official, 70% long-horizon critic, 0.10 curb tolerance",
        "args": [
            "--official", "0.50",
            "--gauge-init", "0.0",
            "--time-penalty-init", "24.0", "--time-penalty-final", "26.0",
            "--wall-penalty", "0.10", "--wall-speed-penalty", "0.24",
            "--kinetic-shaping", "0.46",
            "--nitro-shaping-init", "5.5", "--nitro-shaping-final", "4.5",
            "--short-adv-weight", "0.30",
            "--lr", "5.6e-5", "--lr-final", "1.0e-5",
            "--clip", "0.13", "--max-kl", "0.016",
            "--entropy", "0.0019", "--entropy-final", "0.0004",
            "--hours", "2.0",
        ],
    },
    {
        "name": "ultra_precision_polish_2h",
        "desc": "2h ultra-low-LR micro-control & finish-line nitro dump polish (50% official full-race)",
        "args": [
            "--official", "0.50",
            "--gauge-init", "0.0",
            "--time-penalty-init", "25.0", "--time-penalty-final", "27.0",
            "--wall-penalty", "0.13", "--wall-speed-penalty", "0.28",
            "--kinetic-shaping", "0.48",
            "--nitro-shaping-init", "5.0", "--nitro-shaping-final", "4.2",
            "--short-adv-weight", "0.36",
            "--lr", "3.6e-5", "--lr-final", "7.5e-6",
            "--clip", "0.11", "--max-kl", "0.014",
            "--entropy", "0.0014", "--entropy-final", "0.0003",
            "--hours", "2.0",
        ],
    },
    {
        "name": "kinetic_speed_maximizer_2h",
        "desc": "2h zero-shock critic handoff + nitro-hoard release (5.0->4.5) & 50% official full-race",
        "args": [
            "--official", "0.50",
            "--gauge-init", "0.0",
            "--time-penalty-init", "24.0", "--time-penalty-final", "26.0",
            "--wall-penalty", "0.12", "--wall-speed-penalty", "0.26",
            "--kinetic-shaping", "0.52",
            "--nitro-shaping-init", "5.0", "--nitro-shaping-final", "4.5",
            "--short-adv-weight", "0.28",
            "--lr", "4.8e-5", "--lr-final", "9.0e-6",
            "--clip", "0.12", "--max-kl", "0.015",
            "--entropy", "0.0016", "--entropy-final", "0.0003",
            "--hours", "2.0",
        ],
    },
]


def read_eval_history(metrics_file: Path) -> list[dict]:
    if not metrics_file.is_file():
        return []
    rows = []
    for line in metrics_file.read_text("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("eval") is not None:
            rows.append(row)
    return rows


def load_stage_state(stage_file: Path, cur_eval_cnt: int) -> dict:
    if stage_file.is_file():
        try:
            return json.loads(stage_file.read_text("utf-8"))
        except Exception:
            pass
    st = {"regime_cursor": 0, "stage_start_eval_idx": cur_eval_cnt, "active_regime": "bootstrap"}
    stage_file.write_text(json.dumps(st, indent=2), "utf-8")
    return st


def save_stage_state(stage_file: Path, st: dict) -> None:
    stage_file.write_text(json.dumps(st, indent=2), "utf-8")


def check_plateau(
    metrics_file: Path,
    stage_state: dict,
    min_evals_in_stage: int,
    plateau_window: int,
    min_improvement_sec: float,
) -> tuple[bool, str]:
    evals = read_eval_history(metrics_file)
    start_idx = int(stage_state.get("stage_start_eval_idx", 0))
    stage_evals = evals[start_idx:]
    if len(stage_evals) < max(min_evals_in_stage, plateau_window):
        return False, ""
    bests = [r.get("best") for r in evals if r.get("best") is not None]
    if len(bests) <= plateau_window:
        return False, ""
    best_before = float(evals[-plateau_window - 1].get("best") or bests[0])
    best_now = float(evals[-1].get("best") or best_before)
    gain = best_before - best_now
    if gain < min_improvement_sec:
        msg = (
            f"Plateau detected in regime='{stage_state.get('active_regime')}' after {len(stage_evals)} stage evals: "
            f"best {best_before:.3f}s -> {best_now:.3f}s over last {plateau_window} evals "
            f"(gain={gain:.3f}s < {min_improvement_sec:.3f}s)"
        )
        return True, msg
    return False, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", default="pirate_R01")
    ap.add_argument("--kart", type=int, default=1587)
    ap.add_argument("--name", default="")
    ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
    ap.add_argument("--warp-parity", choices=("fast", "strict"), default="fast")
    ap.add_argument("--warp-envs", type=int, default=2048)
    ap.add_argument("--graph-steps", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--minibatch", type=int, default=16384)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--min-repress-ticks", type=int, default=10)
    ap.add_argument("--bootstrap-hours", type=float, default=2.5)
    ap.add_argument("--max-stages", type=int, default=0, help="0 = run continuously until Ctrl+C or USER_STOP")
    ap.add_argument("--min-evals-in-stage", type=int, default=24)
    ap.add_argument("--plateau-window", type=int, default=12)
    ap.add_argument("--min-improvement-sec", type=float, default=0.15)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args, extra = ap.parse_known_args()

    run_name = args.name or f"{args.map}_k{args.kart}_pro"
    run_dir = HERE / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"
    stage_file = run_dir / "adaptive_stage.json"
    stop_file = run_dir / "STOP"
    user_stop_file = run_dir / "USER_STOP"

    user_interrupted = False

    def _on_sigint(signum, frame):
        nonlocal user_interrupted
        user_interrupted = True
        stop_file.write_text("sigint\n", "utf-8")
        print("\n[adaptive] Signal received; requesting clean round exit (saving last.pt)...", flush=True)

    signal.signal(signal.SIGINT, _on_sigint)
    signal.signal(signal.SIGTERM, _on_sigint)

    stage_state = load_stage_state(stage_file, len(read_eval_history(metrics_file)))
    stages_run = 0

    while not user_interrupted and not user_stop_file.exists():
        if args.max_stages > 0 and stages_run >= args.max_stages:
            break

        stop_file.unlink(missing_ok=True)
        evals = read_eval_history(metrics_file)
        has_best = (run_dir / "best.pt").is_file()

        common = [
            sys.executable, "-u", str(HERE / "train_pro.py"),
            "--map", args.map,
            "--kart", str(args.kart),
            "--name", run_name,
            "--env-backend", args.env_backend,
            "--warp-parity", args.warp_parity,
            "--warp-envs", str(args.warp_envs),
            "--graph-steps", str(args.graph_steps),
            "--workers", str(args.workers),
            "--envs", str(args.envs),
            "--rollout", str(args.rollout),
            "--minibatch", str(args.minibatch),
            "--eval-every", str(args.eval_every),
            "--min-repress-ticks", str(args.min_repress_ticks),
            "--device", args.device,
        ]

        if not has_best:
            regime_name = "bootstrap"
            stage_state["active_regime"] = regime_name
            stage_state["stage_start_eval_idx"] = len(evals)
            save_stage_state(stage_file, stage_state)
            cmd = [*common, "--hours", str(args.bootstrap_hours), "--resume", "--resume-last", *extra]
        else:
            cursor = int(stage_state.get("regime_cursor", 0))
            regime = ADAPTIVE_REGIMES[cursor % len(ADAPTIVE_REGIMES)]
            regime_name = regime["name"]
            stage_state["regime_cursor"] = cursor + 1
            stage_state["stage_start_eval_idx"] = len(evals)
            stage_state["active_regime"] = regime_name
            save_stage_state(stage_file, stage_state)
            cmd = [*common, *regime["args"], "--resume", *extra]

        print(f"\n=== [ADAPTIVE_STAGE] Launching regime='{regime_name}' (eval_count={len(evals)}) ===", flush=True)
        proc = subprocess.Popen(cmd, cwd=HERE)
        last_check = time.monotonic()

        while proc.poll() is None:
            if user_stop_file.exists() and not stop_file.exists():
                stop_file.write_text("user_stop\n", "utf-8")
            if not user_interrupted and has_best and (time.monotonic() - last_check >= 30.0):
                last_check = time.monotonic()
                plateaued, reason = check_plateau(
                    metrics_file,
                    stage_state,
                    args.min_evals_in_stage,
                    args.plateau_window,
                    args.min_improvement_sec,
                )
                if plateaued and not stop_file.exists():
                    print(f"[adaptive] {reason} -> transitioning to next regime!", flush=True)
                    stop_file.write_text("plateau_switch\n", "utf-8")
            time.sleep(2.0)

        stages_run += 1
        if proc.returncode not in (0, None) and not user_interrupted:
            print(f"[adaptive] train_pro.py exited with code {proc.returncode}; stopping.", flush=True)
            raise SystemExit(proc.returncode)

    print("[adaptive] Adaptive training controller exited cleanly.", flush=True)


if __name__ == "__main__":
    main()
