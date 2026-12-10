#!/usr/bin/env python3
"""High-Frequency Colab >=80GB GPU Sniper, Remote Environment Bootstrapper,
Perpetual Jupyter-Kernel Keepalive Supervisor, and Non-Blocking 15-Minute
Hugging Face 4-File Backup Daemon for KartSim Foundation Base Training.

Strict guarantees:
  1. ONLY requests 80GB-capable GPUs (`H100`, `A100 --high-mem`, `A100`).
     NEVER downgrades to G4, L4, T4, or CPU.
  2. Immediately probes actual allocated GPU VRAM (`torch.cuda.get_device_properties(0).total_memory`
     and `nvidia-smi`). Any card below 80GB class (`< 75.0 GiB` / `< 76000 MiB`, e.g. A100-40GB)
     is IMMEDIATELY released via `colab stop` within seconds without starting training.
  3. High-frequency preemption loop (`COLAB_CLI_ASSIGN_RETRIES=0`, 4-way staggered concurrent workers,
     auto-reconciling timeouts and respecting 429 rate limits).
  4. On any fresh/reclaimed Colab VM, directly clones/pulls latest `origin/main` from GitHub
     `Cjy-CN/KartSim-NVIDIA-Warp`, restores latest/best checkpoints + metrics from local/HF mirror,
     and bootstraps Node 22 + Warp + 4.5GB mirror.
  5. Maintains 24/7 Colab VM liveness via continuous 20-second Jupyter kernel `iopub` heartbeats,
     auto-kernel recovery on transient websocket drops, and 20-minute proxy-token refresh.
  6. Every 15 minutes (`900s`, configurable) and immediately on any new Node V8 best, pulls
     checkpoints out-of-band via `colab download` (0ms blocking on GPU training) and updates
     the 4-file archive in private repo `Jaython/kartsim-xun-speed-foundation`.
  7. Supports unlimited convergence-driven training (`--hours 0`, stopping only when explicit
     `STOP_PRETRAINING` sentinel is placed after diminishing returns are confirmed).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
LOCAL_BIN_DIR = str(Path.home() / ".local" / "bin")
COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or str(Path(LOCAL_BIN_DIR) / "colab")

# Strictly 80GB-capable Colab GPU candidates ONLY — NEVER include L4/G4/T4/CPU.
# Note: H100 on Colab only offers standard machine shape (passing --high-mem returns HTTP 400).
CANDIDATE_80G_SPECS: tuple[tuple[str, bool], ...] = (
    ("H100", False),
    ("A100", True),
    ("A100", False),
)

MIN_VRAM_GIB = 75.0      # 80GB H100/A100 reports ~79.1-79.6 GiB (40GB A100 reports ~39.5 GiB)
MIN_VRAM_MIB = 76000     # 80GB H100/A100 reports 81559-81920 MiB (40GB A100 reports 40960 MiB)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_iso()}] {msg}", flush=True)


def write_status(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "updatedAt": now_iso(), "pid": os.getpid()}
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(status_path)


def run_colab(
    args: list[str],
    *,
    timeout: float | None = 75.0,
    fast_assign: bool = False,
    input_text: str | None = None,
    config_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PATH"] = f"{LOCAL_BIN_DIR}:{env.get('PATH', '')}"
    if fast_assign:
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        env["COLAB_CLI_RETRY_BACKOFF"] = "1"
        env["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    full_cmd = [COLAB_BIN]
    if config_path is not None:
        full_cmd += ["--config", str(config_path)]
    full_cmd += list(args)
    return subprocess.run(
        full_cmd,
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def stop_session_safe(session_name: str, config_path: Path | None = None) -> None:
    try:
        run_colab(["stop", "-s", session_name], timeout=30.0, config_path=config_path)
    except Exception as exc:
        log(f"[WARN] stop_session_safe({session_name}): {exc}")


def probe_remote_gpu(session_name: str, config_path: Path | None = None) -> dict[str, Any]:
    """Execute a hardware probe inside the Colab kernel to verify physical VRAM >= 80GB."""
    probe_code = (
        "import json, subprocess\n"
        "smi = ''\n"
        "mib = 0\n"
        "gpu_name = 'NONE'\n"
        "try:\n"
        "    smi = subprocess.check_output(\n"
        "        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],\n"
        "        text=True, timeout=15\n"
        "    ).strip()\n"
        "    if smi:\n"
        "        first = smi.splitlines()[0]\n"
        "        parts = [p.strip() for p in first.rsplit(',', 1)]\n"
        "        if len(parts) == 2:\n"
        "            gpu_name = parts[0]\n"
        "            mib = int(float(parts[1]))\n"
        "except Exception as e:\n"
        "    smi = f'ERR:{e}'\n"
        "gib = round(mib / 1024.0, 2)\n"
        "try:\n"
        "    import torch\n"
        "    if torch.cuda.is_available():\n"
        "        p = torch.cuda.get_device_properties(0)\n"
        "        gib = round(p.total_memory / (1024**3), 2)\n"
        "        gpu_name = p.name or gpu_name\n"
        "except Exception:\n"
        "    pass\n"
        "print('GPU_PROBE_RESULT:' + json.dumps({'name': gpu_name, 'mib': mib, 'gib': gib, 'smi': smi}))\n"
    )
    res = run_colab(
        ["exec", "-s", session_name, "--timeout", "60"],
        timeout=90.0,
        input_text=probe_code,
        config_path=config_path,
    )
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    for line in combined.splitlines():
        if "GPU_PROBE_RESULT:" in line:
            raw = line.split("GPU_PROBE_RESULT:", 1)[1].strip()
            try:
                data = json.loads(raw)
                data["ok"] = True
                return data
            except ValueError:
                pass
    return {"ok": False, "name": "UNKNOWN", "mib": 0, "gib": 0.0, "raw": combined[-500:]}


def is_80gb_or_above(probe: dict[str, Any]) -> bool:
    if not probe.get("ok"):
        return False
    gib = float(probe.get("gib") or 0.0)
    mib = int(probe.get("mib") or 0)
    return gib >= MIN_VRAM_GIB or mib >= MIN_VRAM_MIB


def snipe_80gb_colab_session(
    session_name: str,
    status_path: Path,
    stop_event: threading.Event,
    num_workers: int = 4,
) -> dict[str, Any]:
    """4-way staggered concurrent >=80GB GPU preemption loop.

    Keeps 4 overlapping 30s allocation requests staggered ~7.5s apart inside Google Colab's
    H100 (80GB HBM3) and A100 High-RAM queues, using isolated `--config` files per worker
    and immediately releasing any <80GB or duplicate sessions.
    """
    existing = run_colab(["sessions"], timeout=30.0)
    if f"[{session_name}]" in (existing.stdout or ""):
        log(f"Found existing Colab session '{session_name}', probing VRAM...")
        probe = probe_remote_gpu(session_name)
        if is_80gb_or_above(probe):
            log(f"[CAPTURED EXISTING >=80G GPU] {probe['name']} ({probe['gib']} GiB / {probe['mib']} MiB)!")
            return probe
        log(f"[REJECT EXISTING <80G] {probe} -> releasing '{session_name}' immediately.")
        stop_session_safe(session_name)

    state_lock = threading.Lock()
    claim_lock = threading.Lock()
    winner_event = threading.Event()
    captured_probe: dict[str, Any] | None = None
    attempts = 0
    rejected_under_80g = 0
    stats_by_target: dict[str, int] = {}

    # Prioritize H100 (always 80GB HBM3) + A100 High-RAM across staggered workers
    schedules: tuple[tuple[tuple[str, bool], ...], ...] = (
        (("H100", False), ("H100", False), ("A100", True)),
        (("A100", True), ("H100", False), ("H100", False)),
        (("H100", False), ("A100", False), ("H100", False)),
        (("A100", True), ("H100", False), ("A100", True)),
    )

    canonical_cfg = Path.home() / ".config" / "colab-cli" / "sessions.json"
    canonical_cfg.parent.mkdir(parents=True, exist_ok=True)

    log(
        f"Starting {num_workers}-WAY STAGGERED HIGH-FREQUENCY >=80GB GPU preemption for '{session_name}' "
        f"(threshold: >={MIN_VRAM_GIB} GiB / >={MIN_VRAM_MIB} MiB; strictly NO downgrade below 80GB)..."
    )

    def worker_loop(wid: int) -> None:
        nonlocal attempts, rejected_under_80g, captured_probe
        w_cfg = Path(f"/tmp/colab_snipe_worker_{wid}.json")
        w_cfg.unlink(missing_ok=True)
        # Stagger workers by 7.5s across the 30s Colab matcher hold window
        if wid > 0 and (stop_event.wait(wid * 7.5) or winner_event.is_set()):
            return
        sched = schedules[wid % len(schedules)]
        step = 0
        while not stop_event.is_set() and not winner_event.is_set():
            gpu, high_mem = sched[step % len(sched)]
            step += 1
            tag = f"{gpu}{'+high-mem' if high_mem else ''}"
            with state_lock:
                attempts += 1
                my_attempt = attempts
                stats_by_target[tag] = stats_by_target.get(tag, 0) + 1
                write_status(status_path, {
                    "phase": "sniping_80g_gpu_concurrent",
                    "concurrentWorkers": num_workers,
                    "session": session_name,
                    "attempts": attempts,
                    "rejectedUnder80G": rejected_under_80g,
                    "currentTarget": f"W{wid}:{tag}",
                    "attemptsByTarget": dict(stats_by_target),
                })

            cmd = ["new", "-s", session_name, "--gpu", gpu]
            if high_mem:
                cmd.append("--high-mem")

            t0 = time.time()
            w_cfg.unlink(missing_ok=True)
            try:
                res = run_colab(cmd, timeout=75.0, fast_assign=True, config_path=w_cfg)
                rc = res.returncode
                out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            except subprocess.TimeoutExpired:
                rc = -1
                out = "TimeoutExpired"

            dt_s = time.time() - t0
            if rc == 0:
                with claim_lock:
                    if winner_event.is_set() or stop_event.is_set():
                        log(f"[W{wid}] Duplicate allocation after winner claimed; releasing extra session immediately.")
                        stop_session_safe(session_name, config_path=w_cfg)
                        w_cfg.unlink(missing_ok=True)
                        return
                    log(f"[W{wid} ALLOCATED #{my_attempt}] {tag} assigned in {dt_s:.1f}s! Verifying >=80GB VRAM...")
                    probe = probe_remote_gpu(session_name, config_path=w_cfg)
                    if is_80gb_or_above(probe):
                        shutil.copy2(w_cfg, canonical_cfg)
                        os.chmod(canonical_cfg, 0o600)
                        w_cfg.unlink(missing_ok=True)
                        captured_probe = probe
                        winner_event.set()
                        log(
                            f"[SUCCESS >=80GB CAPTURED by W{wid}] {probe['name']} | "
                            f"{probe['gib']} GiB ({probe['mib']} MiB) on attempt #{my_attempt} ({tag})!"
                        )
                        write_status(status_path, {
                            "phase": "gpu_captured",
                            "session": session_name,
                            "attempts": my_attempt,
                            "rejectedUnder80G": rejected_under_80g,
                            "gpu": probe,
                        })
                        return
                    else:
                        with state_lock:
                            rejected_under_80g += 1
                            rej_n = rejected_under_80g
                        log(
                            f"[W{wid} REJECTED <80GB #{rej_n}] Got {probe.get('name')} "
                            f"({probe.get('gib')} GiB / {probe.get('mib')} MiB < {MIN_VRAM_GIB} GiB). "
                            f"Stopping immediately — NEVER training below 80GB!"
                        )
                        stop_session_safe(session_name, config_path=w_cfg)
                        w_cfg.unlink(missing_ok=True)
                        continue

            w_cfg.unlink(missing_ok=True)
            low_out = out.lower()
            if "429" in low_out or "too many requests" in low_out:
                wait_s = random.uniform(10.0, 18.0)
                log(f"[W{wid} RATE-LIMIT 429] #{my_attempt} ({tag}) -> backing off {wait_s:.1f}s")
                stop_event.wait(wait_s)
                continue

            if my_attempt <= 8 or my_attempt % 4 == 0:
                last_line = out.splitlines()[-1] if out else f"rc={rc}"
                log(
                    f"[SNIPE #{my_attempt} W{wid}] target={tag} ({dt_s:.1f}s) unavailable "
                    f"({last_line[:115]}) | rejected_<80G={rejected_under_80g}"
                )
            stop_event.wait(random.uniform(0.5, 1.2))

    threads = [threading.Thread(target=worker_loop, args=(i,), daemon=True) for i in range(num_workers)]
    for th in threads:
        th.start()
    while not stop_event.is_set() and not winner_event.is_set():
        winner_event.wait(timeout=1.0)
    if stop_event.is_set() and captured_probe is None:
        raise SystemExit("Sniping loop terminated.")
    # Join briefly so any racing worker cleans up cleanly
    for th in threads:
        th.join(timeout=2.0)
    assert captured_probe is not None
    return captured_probe


LATEST_PT_NAME = "kartsim_xun_speed_foundation_latest.pt"
LATEST_METRICS_NAME = "latest_metrics.json"
BEST_PT_NAME = "kartsim_xun_speed_foundation_best.pt"
BEST_METRICS_NAME = "best_metrics.json"
ALLOWED_HF_FILES = frozenset({
    ".gitattributes",
    LATEST_PT_NAME,
    LATEST_METRICS_NAME,
    BEST_PT_NAME,
    BEST_METRICS_NAME,
    "logs/progress.csv",
    "logs/metrics.jsonl",
    "logs/manifest.json",
    "logs/training_log.txt",
    "logs/training_report.md",
})


def _parse_progress_csv(csv_path: Path, target_round: int | None = None) -> tuple[dict[str, Any] | None, list[dict[str, Any]], float]:
    """Parse `progress.csv` into structured round records and compute true cumulative training hours across resumes."""
    import csv as csv_mod

    if not csv_path.is_file():
        return None, [], 0.0
    rows_by_round: dict[int, dict[str, Any]] = {}
    cum_hours = 0.0
    prev_seg_h = 0.0
    seg_offset = 0.0
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv_mod.DictReader(f)
        for raw in reader:
            try:
                r_num = int(raw.get("round") or 0)
            except ValueError:
                continue
            if r_num <= 0:
                continue
            seg_h = float(raw.get("hours") or 0.0)
            if seg_h + 1e-4 < prev_seg_h:
                seg_offset += prev_seg_h
            prev_seg_h = seg_h
            cum_hours = seg_offset + seg_h
            fps_v = float(raw.get("fps") or 0.0)
            mps_v = float(raw.get("episode_m_per_s") or 0.0)
            rec: dict[str, Any] = {
                "round": r_num,
                "decisions": int(float(raw.get("decisions") or 0)),
                "cumulativeHours": round(cum_hours, 4),
                "fps": int(round(fps_v)),
                "realtimeSpeedupX": round(fps_v * 0.032, 2),
                "meanSpeedKmh": round(mps_v * 3.6, 2),
                "meanSpeedMps": round(mps_v, 2),
                "meanEpisodeDistanceM": float(raw.get("episode_m") or 0.0),
                "finishRate": float(raw.get("finished_rate") or 0.0),
                "fellRate": float(raw.get("fell") or 0.0),
                "stallRate": float(raw.get("stalled") or 0.0),
                "entropy": float(raw.get("entropy") or 0.0),
                "kl": float(raw.get("kl") or 0.0),
                "valueLoss": float(raw.get("value_loss") or 0.0),
                "lr": float(raw.get("lr") or 0.0),
                "gaugeRewardWeight": float(raw.get("gauge_reward") or 0.0),
            }
            if raw.get("val_finish_rate"):
                rec["valFinishRate"] = float(raw["val_finish_rate"])
            if raw.get("val_mean_s"):
                rec["valMeanSeconds"] = float(raw["val_mean_s"])
            if raw.get("val_mean_m"):
                rec["valMeanProgressM"] = float(raw["val_mean_m"])
            rows_by_round[r_num] = rec

    ordered = [rows_by_round[k] for k in sorted(rows_by_round)]
    chosen = None
    if target_round is not None and target_round in rows_by_round:
        chosen = rows_by_round[target_round]
    elif ordered:
        chosen = ordered[-1]
    return chosen, ordered[-10:], round(cum_hours, 4)


def _select_best_eval_from_jsonl(jsonl_path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Replay the exact lexicographic selection rule from `train_xun_speed_foundation.py` over `metrics.jsonl`."""
    import math

    if not jsonl_path.is_file():
        return None, []
    eval_history: list[dict[str, Any]] = []
    best_rec: dict[str, Any] | None = None
    best_fr = 0.0
    best_s: float | None = None
    farthest_m = 0.0

    for line in jsonl_path.read_text("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        eval_history.append(rec)
        v_fr = float(rec.get("valFinishRate") or 0.0)
        v_s = float(rec.get("valMeanSeconds") or 0.0)
        v_m = float(rec.get("valMeanProgress") or 0.0)
        targets = rec.get("targets") or []
        has_fin = any(t.get("outcome") == "finished" for t in targets) or v_fr > 0.0
        is_better = (
            (v_fr > best_fr)
            or (v_fr > 0.0 and math.isclose(v_fr, best_fr) and (best_s is None or v_s < best_s))
            or (best_fr == 0.0 and v_m > farthest_m)
        )
        if v_m > farthest_m:
            farthest_m = v_m
        if is_better:
            best_fr = v_fr
            if has_fin:
                best_s = v_s
            best_rec = rec
    return best_rec, eval_history


def build_latest_and_best_metrics_payloads(
    *,
    model_name: str,
    mf_data: dict[str, Any],
    csv_path: Path,
    jsonl_path: Path,
    latest_pt: Path,
    best_pt: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], int, bool]:
    """Build `latest_metrics.json` and `best_metrics.json` payloads.
    Returns `(latest_payload, best_payload, best_round, best_is_provisional)`."""
    utc_now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cur_round = int(mf_data.get("rounds") or 0)
    cur_steps = int(mf_data.get("steps") or 0)
    chosen_row, recent_rows, cum_hours = _parse_progress_csv(csv_path, target_round=cur_round)
    best_eval, eval_history = _select_best_eval_from_jsonl(jsonl_path)

    gauge_w = float((chosen_row or {}).get("gaugeRewardWeight", 40.0))
    stage_desc = (
        "Stage 1 (Representation & Drift Gauge Warm-Start)"
        if gauge_w > 0.0
        else "Stage 2 (Pure Lap Speed Optimization)"
    )

    latest_payload: dict[str, Any] = {
        "schema": "kartsim_foundation_latest_metrics_v1",
        "modelName": model_name,
        "arch": mf_data.get("arch", "foundation_xl"),
        "obsSchema": mf_data.get("obsSchema", "foundation_obs_v1"),
        "checkpointFile": LATEST_PT_NAME,
        "checkpointSizeMB": round(latest_pt.stat().st_size / (1024 * 1024), 2) if latest_pt.is_file() else 0.0,
        "updatedAtUtc": utc_now,
        "round": cur_round,
        "decisions": cur_steps,
        "cumulativeTrainingHours": cum_hours,
        "curriculumStage": stage_desc,
        "latestRoundMetrics": chosen_row or {"round": cur_round, "decisions": cur_steps},
        "bestValidationSummarySoFar": {
            "bestFinishRate": mf_data.get("bestFinishRate", 0.0),
            "bestMeanSeconds": mf_data.get("bestSeconds"),
            "farthestMeanProgressM": mf_data.get("farthestM", 0.0),
            "evaluationsCompleted": len(eval_history),
        },
        "universeCoverage": {
            "cohortSummary": mf_data.get("cohortSummary", {}),
            "quadrantCountsSampled": mf_data.get("quadrantCounts", {}),
        },
        "recentRoundsTail": recent_rows,
    }

    if best_eval is not None and best_pt is not None and best_pt.is_file():
        best_round = int(best_eval.get("round") or 0)
        best_steps = int(best_eval.get("steps") or 0)
        best_train_row, _, _ = _parse_progress_csv(csv_path, target_round=best_round)
        targets = best_eval.get("targets") or []
        fin_cnt = sum(1 for t in targets if t.get("outcome") == "finished")
        best_payload: dict[str, Any] = {
            "schema": "kartsim_foundation_best_metrics_v1",
            "modelName": model_name,
            "arch": mf_data.get("arch", "foundation_xl"),
            "obsSchema": mf_data.get("obsSchema", "foundation_obs_v1"),
            "checkpointFile": BEST_PT_NAME,
            "checkpointSizeMB": round(best_pt.stat().st_size / (1024 * 1024), 2),
            "updatedAtUtc": utc_now,
            "selectionMethod": "authoritative_node_v8_8target_eval",
            "selectionOrder": [
                "1. Higher finished_count / 8 across 4 tuning×pet quadrants",
                "2. Lower mean finish time (seconds) among finished targets",
                "3. Larger mean track progress distance (meters)",
            ],
            "isProvisionalPreEval": False,
            "bestRound": best_round,
            "bestDecisions": best_steps,
            "valFinishedTargets": f"{fin_cnt}/{len(targets)}",
            "valFinishRate": best_eval.get("valFinishRate"),
            "valMeanSeconds": best_eval.get("valMeanSeconds"),
            "valMeanProgressM": best_eval.get("valMeanProgress"),
            "perTargetBenchmarkResults": targets,
            "trainingRoundSnapshotAtBest": best_train_row,
            "allEvaluationsHistorySummary": [
                {
                    "round": e.get("round"),
                    "steps": e.get("steps"),
                    "valFinishRate": e.get("valFinishRate"),
                    "valMeanSeconds": e.get("valMeanSeconds"),
                    "valMeanProgressM": e.get("valMeanProgress"),
                }
                for e in eval_history
            ],
        }
        return latest_payload, best_payload, best_round, False

    # Provisional pre-Round-25 fallback: use current trained `latest_pt` rather than Round-0 untrained seed
    best_payload = {
        "schema": "kartsim_foundation_best_metrics_v1",
        "modelName": model_name,
        "arch": mf_data.get("arch", "foundation_xl"),
        "obsSchema": mf_data.get("obsSchema", "foundation_obs_v1"),
        "checkpointFile": BEST_PT_NAME,
        "checkpointSizeMB": round(latest_pt.stat().st_size / (1024 * 1024), 2) if latest_pt.is_file() else 0.0,
        "updatedAtUtc": utc_now,
        "selectionMethod": "provisional_latest_until_first_node_v8_eval",
        "note": "Awaiting first 25-round 8-target Node V8 authoritative benchmark; seeded with latest trained checkpoint.",
        "isProvisionalPreEval": True,
        "bestRound": cur_round,
        "bestDecisions": cur_steps,
        "trainingRoundSnapshotAtBest": chosen_row or {"round": cur_round, "decisions": cur_steps},
    }
    return latest_payload, best_payload, cur_round, True


def prune_stale_hf_lfs_blobs(
    api: Any,
    repo_id: str,
    *,
    max_lfs_files: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    """Keep private HF repo LFS storage compact by squashing rolling history and permanently
    deleting unreferenced historical LFS blobs while strictly preserving all HEAD blobs."""
    lfs_before = list(api.list_lfs_files(repo_id=repo_id, repo_type="model"))
    if not force and len(lfs_before) <= max_lfs_files:
        return {"pruned": 0, "kept": len(lfs_before), "freedGB": 0.0}

    api.super_squash_history(
        repo_id=repo_id,
        repo_type="model",
        commit_message="Compact rolling backup history to keep private LFS storage under quota",
    )
    tree = list(api.list_repo_tree(repo_id=repo_id, recursive=True, repo_type="model"))
    head_shas = {
        item.lfs.sha256
        for item in tree
        if getattr(item, "lfs", None) is not None and getattr(item.lfs, "sha256", None)
    }
    lfs_files = list(api.list_lfs_files(repo_id=repo_id, repo_type="model"))
    kept = [f for f in lfs_files if f.file_oid in head_shas]
    stale = [f for f in lfs_files if f.file_oid not in head_shas]
    if not head_shas or len(kept) < len(head_shas):
        log(
            f"[HF-STORAGE PRUNE WARN] Refusing delete on {repo_id}: "
            f"head_shas={len(head_shas)} kept={len(kept)} total_lfs={len(lfs_files)}"
        )
        return {"pruned": 0, "kept": len(lfs_files), "freedGB": 0.0}

    if not stale:
        return {"pruned": 0, "kept": len(kept), "freedGB": 0.0}

    freed_gb = sum(int(getattr(f, "size", 0) or 0) for f in stale) / 1e9
    api.permanently_delete_lfs_files(
        repo_id=repo_id,
        lfs_files=stale,
        rewrite_history=False,
        repo_type="model",
    )
    log(
        f"[HF-STORAGE PRUNE] Compacted {repo_id}: purged {len(stale)} stale LFS blobs "
        f"({freed_gb:.2f} GB freed); preserved {len(kept)} HEAD blobs."
    )
    return {"pruned": len(stale), "kept": len(kept), "freedGB": round(freed_gb, 2)}


def sync_latest_and_best_to_hf(
    *,
    repo_id: str,
    latest_pt: Path,
    latest_metrics: dict[str, Any],
    best_pt: Path | None,
    best_metrics: dict[str, Any] | None,
    update_best: bool,
    commit_msg: str,
    extra_files: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Atomically update `latest` (+ `latest_metrics.json`), training logs (`logs/*`), and when needed `best`
    (+ `best_metrics.json`) in private repo `repo_id`, while cleaning up stray files and compacting LFS."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    existing_files = {s.rfilename for s in (info.siblings or [])}

    # Always ensure `best` + `best_metrics.json` are uploaded if missing from the HF repo
    must_upload_best = update_best or (BEST_PT_NAME not in existing_files) or (BEST_METRICS_NAME not in existing_files)

    with tempfile.TemporaryDirectory(prefix="hf_json_stage_") as jtd:
        jtd_p = Path(jtd)
        latest_json_p = jtd_p / LATEST_METRICS_NAME
        latest_json_p.write_text(json.dumps(latest_metrics, indent=2, ensure_ascii=False) + "\n", "utf-8")

        ops: list[Any] = [
            CommitOperationAdd(path_in_repo=LATEST_PT_NAME, path_or_fileobj=str(latest_pt)),
            CommitOperationAdd(path_in_repo=LATEST_METRICS_NAME, path_or_fileobj=str(latest_json_p)),
        ]
        if extra_files:
            for repo_rel, local_p in sorted(extra_files.items()):
                if repo_rel in ALLOWED_HF_FILES and local_p.is_file() and local_p.stat().st_size > 0:
                    ops.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(local_p)))
        uploaded_best = False
        if must_upload_best and best_pt is not None and best_pt.is_file() and best_metrics is not None:
            best_json_p = jtd_p / BEST_METRICS_NAME
            best_json_p.write_text(json.dumps(best_metrics, indent=2, ensure_ascii=False) + "\n", "utf-8")
            ops.append(CommitOperationAdd(path_in_repo=BEST_PT_NAME, path_or_fileobj=str(best_pt)))
            ops.append(CommitOperationAdd(path_in_repo=BEST_METRICS_NAME, path_or_fileobj=str(best_json_p)))
            uploaded_best = True

        removed: list[str] = []
        for fn in sorted(existing_files):
            if fn not in ALLOWED_HF_FILES:
                ops.append(CommitOperationDelete(path_in_repo=fn))
                removed.append(fn)

        try:
            commit_info = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_msg,
            )
        except Exception as commit_exc:
            if "storage limit" not in str(commit_exc).lower():
                raise
            log(f"[HF-STORAGE RECOVERY] Hit private storage limit during upload; force-pruning stale LFS blobs on {repo_id}...")
            prune_stale_hf_lfs_blobs(api, repo_id, force=True)
            time.sleep(20.0)
            commit_info = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_msg,
            )

    try:
        prune_stale_hf_lfs_blobs(api, repo_id, max_lfs_files=6, force=False)
    except Exception as prune_exc:
        log(f"[HF-STORAGE PRUNE WARN] Post-backup prune skipped: {prune_exc}")

    verify_info = api.repo_info(repo_id=repo_id, repo_type="model")
    files_now = sorted(s.rfilename for s in (verify_info.siblings or []))
    return {
        "repoId": repo_id,
        "private": bool(verify_info.private),
        "latestFile": LATEST_PT_NAME,
        "bestFile": BEST_PT_NAME,
        "uploadedBest": uploaded_best,
        "latestSizeMB": round(latest_pt.stat().st_size / (1024 * 1024), 2),
        "commitOid": getattr(commit_info, "oid", ""),
        "removedOldFiles": removed,
        "repoFilesNow": files_now,
    }


def maybe_fetch_existing_hf_checkpoint(repo_id: str, filename_in_repo: str, dest_pt: Path) -> bool:
    """Restore `last.pt` (plus `best.pt` and evaluation baseline from `best_metrics.json` if absent locally)
    solely from the 4-file Hugging Face repository so a brand-new Colab VM or host resumes 100% statefully."""
    local_mdir = dest_pt.parent
    local_best = local_mdir / "best.pt"
    local_out = local_mdir / "output"
    local_jsonl = local_out / "metrics.jsonl"

    have_latest = dest_pt.is_file() and dest_pt.stat().st_size > 1024 * 1024
    if have_latest:
        log(f"[RESUME] Found local checkpoint {dest_pt} ({dest_pt.stat().st_size / 1048576:.1f} MB).")

    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        names = {s.rfilename for s in (info.siblings or [])}

        if not have_latest:
            chosen_name = ""
            for cand in (LATEST_PT_NAME, filename_in_repo, BEST_PT_NAME):
                if cand and cand in names:
                    chosen_name = cand
                    break
            if not chosen_name:
                return False
            log(f"[RESUME] Downloading latest checkpoint {repo_id}/{chosen_name} from Hugging Face...")
            cached = hf_hub_download(repo_id=repo_id, filename=chosen_name, repo_type="model")
            local_mdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, dest_pt)
            log(f"[RESUME] Downloaded {dest_pt} ({dest_pt.stat().st_size / 1048576:.1f} MB).")
            have_latest = True

        # Also restore `best.pt` and evaluation baseline from HF if missing locally (e.g. fresh host/Colab switch)
        if BEST_PT_NAME in names and (not local_best.is_file() or local_best.stat().st_size < 1024 * 1024):
            cached_b = hf_hub_download(repo_id=repo_id, filename=BEST_PT_NAME, repo_type="model")
            local_mdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_b, local_best)
            log(f"[RESUME] Restored best checkpoint {local_best} from Hugging Face.")

        if BEST_METRICS_NAME in names and not local_jsonl.is_file():
            cached_bm = Path(hf_hub_download(repo_id=repo_id, filename=BEST_METRICS_NAME, repo_type="model"))
            bm = json.loads(cached_bm.read_text("utf-8"))
            if not bm.get("isProvisionalPreEval") and bm.get("bestRound"):
                local_out.mkdir(parents=True, exist_ok=True)
                seed_rec = {
                    "round": bm["bestRound"],
                    "steps": bm.get("bestDecisions", 0),
                    "hours": (bm.get("trainingRoundSnapshotAtBest") or {}).get("cumulativeHours", 0.0),
                    "valFinishRate": bm.get("valFinishRate", 0.0),
                    "valMeanSeconds": bm.get("valMeanSeconds", 0.0),
                    "valMeanProgress": bm.get("valMeanProgressM", 0.0),
                    "targets": bm.get("perTargetBenchmarkResults", []),
                }
                local_jsonl.write_text(json.dumps(seed_rec, ensure_ascii=False) + "\n", "utf-8")
                log(f"[RESUME] Reconstructed evaluation baseline (bestRound={bm['bestRound']}) from HF {BEST_METRICS_NAME}.")
        return have_latest
    except Exception as exc:
        if have_latest:
            return True
        log(f"[RESUME] No remote HF checkpoint to restore yet ({exc}).")
        return False


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_file_chunked_to_colab(
    session_name: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 24,
) -> None:
    """Upload a large file (e.g. 648MB .pt checkpoint) to Colab via 24MB chunks + SHA-256 reassembly.

    Google Colab's Contents REST API rejects single ~650MB base64 JSON PUT requests; chunking into
    24MB pieces with retries and strict remote SHA-256 verification guarantees 100% lossless resume.
    """
    if not local_path.is_file():
        raise FileNotFoundError(f"Local file missing for chunked upload: {local_path}")
    total_bytes = local_path.stat().st_size
    expected_sha = _file_sha256(local_path)
    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    tag = f"{int(time.time())}_{os.getpid()}_{random.randint(1000, 9999)}"
    remote_tmp_dir = f"/tmp/_colab_chunks_{tag}"
    remote_parent = str(Path(remote_path).parent)

    mk = run_colab(
        ["exec", "-s", session_name, "--timeout", "60"],
        timeout=90.0,
        input_text=f"import os; os.makedirs({remote_tmp_dir!r}, exist_ok=True); os.makedirs({remote_parent!r}, exist_ok=True)",
    )
    if mk.returncode != 0:
        raise RuntimeError(f"Failed to prepare chunk dir on Colab: {mk.stderr}")

    num_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
    log(
        f"[CHUNKED UPLOAD] Uploading {local_path.name} ({total_bytes / 1048576:.1f} MB, "
        f"sha256={expected_sha[:12]}) in {num_chunks} x {chunk_mb}MB chunks -> {remote_path}..."
    )
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="colab_chunk_stage_") as ctd:
        ctd_p = Path(ctd)
        with local_path.open("rb") as src:
            for idx in range(num_chunks):
                data = src.read(chunk_bytes)
                part_name = f"part_{idx:04d}"
                local_part = ctd_p / part_name
                local_part.write_bytes(data)
                remote_part = f"{remote_tmp_dir}/{part_name}"
                last_err = ""
                for attempt in range(1, 4):
                    up = run_colab(["upload", "-s", session_name, str(local_part), remote_part], timeout=180.0)
                    if up.returncode == 0:
                        last_err = ""
                        break
                    last_err = ((up.stdout or "") + " " + (up.stderr or "")).strip()[-200:]
                    log(f"[CHUNKED UPLOAD WARN] {part_name} attempt {attempt}/3 failed: {last_err}")
                    time.sleep(2.0 * attempt)
                local_part.unlink(missing_ok=True)
                if last_err:
                    raise RuntimeError(f"Chunked upload aborted at {part_name}/{num_chunks}: {last_err}")
                if (idx + 1) % 8 == 0 or (idx + 1) == num_chunks:
                    log(f"[CHUNKED UPLOAD] {local_path.name}: {idx + 1}/{num_chunks} chunks uploaded ({time.time() - t0:.1f}s)")

    reassemble_py = f'''
import hashlib, os, shutil
from pathlib import Path

cdir = Path({remote_tmp_dir!r})
dest = Path({remote_path!r})
tmp = Path({remote_path + ".reassemble.tmp"!r})
parts = sorted(cdir.glob("part_*"))
assert len(parts) == {num_chunks}, f"Expected {num_chunks} chunks, found {{len(parts)}}"
h = hashlib.sha256()
total = 0
with tmp.open("wb") as out:
    for p in parts:
        b = p.read_bytes()
        out.write(b)
        h.update(b)
        total += len(b)
got_sha = h.hexdigest()
shutil.rmtree(cdir, ignore_errors=True)
if total != {total_bytes} or got_sha != {expected_sha!r}:
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"SHA/size mismatch: got {{total}}/{{got_sha}}, expected {total_bytes}/{expected_sha}")
tmp.replace(dest)
print(f"CHUNKED_UPLOAD_VERIFIED:{{got_sha}}:{{total}}", flush=True)
'''
    fin = run_colab(["exec", "-s", session_name, "--timeout", "180"], timeout=240.0, input_text=reassemble_py)
    if fin.returncode != 0 or f"CHUNKED_UPLOAD_VERIFIED:{expected_sha}:{total_bytes}" not in (fin.stdout or ""):
        raise RuntimeError(
            f"Remote chunk reassembly/SHA256 verification failed for {remote_path}:\n"
            f"{(fin.stdout or '')[-400:]}\n{(fin.stderr or '')[-400:]}"
        )
    log(
        f"[CHUNKED UPLOAD OK] Verified {remote_path} ({total_bytes / 1048576:.1f} MB, "
        f"sha256={expected_sha[:12]}) in {time.time() - t0:.1f}s!"
    )


def bootstrap_remote_colab_env(
    session_name: str,
    model_name: str,
    hf_repo: str,
    hf_filename: str,
    local_model_dir: Path,
) -> None:
    """Bootstrap latest GitHub repo, Node 22+, Warp GPU, 4.5GB mirror, and verified resume checkpoints on >=80GB Colab VM."""
    # Fast-path check: if a live trainer process is ALREADY running on this >=80GB Colab VM,
    # return immediately without touching git, setup_env, or remote checkpoints.
    warm_chk = run_colab(
        ["exec", "-s", session_name, "--timeout", "45"],
        timeout=60.0,
        input_text=(
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "kt = '/content/KartSim-NVIDIA-Warp/kart-train'\n"
            "pid_file = Path('/content/xun_foundation_trainer.pid')\n"
            "live_pid = 0\n"
            "if pid_file.is_file():\n"
            "    try:\n"
            "        cand = int(pid_file.read_text().strip())\n"
            "        os.kill(cand, 0)\n"
            "        if 'train_xun_speed_foundation.py' in Path(f'/proc/{cand}/cmdline').read_text(errors='ignore'):\n"
            "            live_pid = cand\n"
            "    except Exception:\n"
            "        pass\n"
            "ckpt_p = Path(f'{kt}/models/" + model_name + "/last.pt')\n"
            "ckpt_sz = ckpt_p.stat().st_size if ckpt_p.is_file() else 0\n"
            "ok = (live_pid > 0) or (os.path.isdir(kt) and subprocess.run([sys.executable, 'webclone/setup_env.py', '--no-venv', '--check'], cwd=kt).returncode == 0)\n"
            "print(f'LIVE_PID={live_pid} WARM_VM={int(ok)} REMOTE_CKPT_BYTES={ckpt_sz}', flush=True)\n"
        ),
    )
    warm_out = warm_chk.stdout or ""
    live_pid = 0
    remote_ckpt_bytes = 0
    for tok in warm_out.split():
        if tok.startswith("LIVE_PID="):
            try:
                live_pid = int(tok.split("=", 1)[1])
            except ValueError:
                pass
        elif tok.startswith("REMOTE_CKPT_BYTES="):
            try:
                remote_ckpt_bytes = int(tok.split("=", 1)[1])
            except ValueError:
                pass
    if live_pid > 0:
        log(f"[BOOTSTRAP FAST-PATH] Live trainer PID={live_pid} already running on >=80GB Colab VM — skipping bootstrap & checkpoint upload completely!")
        return
    is_warm_vm = (warm_chk.returncode == 0) and ("WARM_VM=1" in warm_out)

    if not is_warm_vm:
        log("[BOOTSTRAP 1/4] Cloning/updating latest Cjy-CN/KartSim-NVIDIA-Warp from GitHub on Colab VM...")
        bootstrap_py = r'''
import os, shutil, subprocess, sys
from pathlib import Path

def run(cmd, cwd=None):
    print(f"[REMOTE] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)

repo = Path("/content/KartSim-NVIDIA-Warp")
if not (repo / ".git").is_dir():
    run("git clone --depth 1 https://github.com/Cjy-CN/KartSim-NVIDIA-Warp.git /content/KartSim-NVIDIA-Warp")
else:
    run("git fetch origin main && git reset --hard origin/main", cwd=repo)

run("git log -1 --oneline", cwd=repo)

# Ensure Node.js >= 22 is available
need_node22 = True
if shutil.which("node"):
    out = subprocess.check_output(["node", "--version"], text=True).strip().lstrip("v")
    if out.split(".")[0].isdigit() and int(out.split(".")[0]) >= 22:
        need_node22 = False
        print(f"[REMOTE] Node.js {out} already >= 22", flush=True)
if need_node22:
    run("curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && DEBIAN_FRONTEND=noninteractive apt-get install -y nodejs")
    run("node --version && npm --version")

# Install warp-lang>=1.20.0 into Colab's system CUDA Python
run(f"{sys.executable} -m pip install -q -U 'warp-lang>=1.20.0' 'huggingface_hub>=2.6.0'")
'''
        res = run_colab(["exec", "-s", session_name, "--timeout", "600"], timeout=900.0, input_text=bootstrap_py)
        if res.returncode != 0:
            raise RuntimeError(f"Remote bootstrap step 1 failed:\n{res.stdout}\n{res.stderr}")
        log("[BOOTSTRAP 1/4] Repo, Node 22+, and warp-lang installed on Colab.")
    else:
        log("[BOOTSTRAP FAST-PATH] Existing >=80GB Colab VM environment & Warp cache already ready (leaving live codebase untouched)!")

    # Restore existing checkpoint (+ best.pt + metrics history) via SHA-256 verified chunked upload.
    # Hard-fail if resume checkpoint cannot be verified on Colab so training NEVER accidentally restarts from Round 1!
    local_last = local_model_dir / "last.pt"
    if maybe_fetch_existing_hf_checkpoint(hf_repo, hf_filename, local_last):
        expected_round = 0
        local_mf = local_model_dir / "manifest.json"
        if local_mf.is_file():
            try:
                expected_round = int(json.loads(local_mf.read_text("utf-8")).get("rounds") or 0)
            except Exception:
                pass
        remote_mdir = f"/content/KartSim-NVIDIA-Warp/kart-train/models/{model_name}"
        need_upload_last = True
        if remote_ckpt_bytes >= 400_000_000:
            chk_r = run_colab(
                ["exec", "-s", session_name, "--timeout", "60"],
                timeout=90.0,
                input_text=(
                    "import torch\n"
                    f"ck = torch.load({remote_mdir + '/last.pt'!r}, map_location='cpu', weights_only=False)\n"
                    "st = ck.get('state', {})\n"
                    "print(f'REMOTE_CKPT_ROUND={int(st.get(\"rounds\", 0))} REMOTE_CKPT_STEPS={int(st.get(\"steps\", 0))}', flush=True)\n"
                ),
            )
            for tok in (chk_r.stdout or "").split():
                if tok.startswith("REMOTE_CKPT_ROUND="):
                    try:
                        rem_r = int(tok.split("=", 1)[1])
                        if rem_r >= expected_round and rem_r > 0:
                            need_upload_last = False
                            log(f"[BOOTSTRAP 2/4] Remote last.pt already verified at round={rem_r} (>= expected {expected_round}).")
                    except ValueError:
                        pass

        if need_upload_last:
            upload_file_chunked_to_colab(session_name, local_last, f"{remote_mdir}/last.pt", chunk_mb=24)
            local_best = local_model_dir / "best.pt"
            if local_best.is_file() and local_best.stat().st_size > 1024 * 1024:
                upload_file_chunked_to_colab(session_name, local_best, f"{remote_mdir}/best.pt", chunk_mb=24)

        # Ensure remote `output/` directory exists and sync aux metadata/history logs before launching trainer
        run_colab(
            ["exec", "-s", session_name, "--timeout", "30"],
            timeout=45.0,
            input_text=f"import os; os.makedirs({remote_mdir + '/output'!r}, exist_ok=True)\n",
        )
        for aux_rel in ("manifest.json", "output/metrics.jsonl", "output/progress.csv", "output/log.txt"):
            aux_p = local_model_dir / aux_rel
            if aux_p.is_file() and aux_p.stat().st_size > 0:
                up_aux = run_colab(["upload", "-s", session_name, str(aux_p), f"{remote_mdir}/{aux_rel}"], timeout=60.0)
                if up_aux.returncode != 0:
                    log(f"[BOOTSTRAP WARN] Could not upload {aux_rel} to Colab: {(up_aux.stderr or '').strip()[-200:]}")

        if need_upload_last:
            # Final PyTorch deserialization gate on Colab before launching trainer
            verify_r = run_colab(
                ["exec", "-s", session_name, "--timeout", "90"],
                timeout=120.0,
                input_text=(
                    "import torch\n"
                    f"ck = torch.load({remote_mdir + '/last.pt'!r}, map_location='cpu', weights_only=False)\n"
                    "st = ck.get('state', {})\n"
                    "r = int(st.get('rounds', 0))\n"
                    "s = int(st.get('steps', 0))\n"
                    f"assert r >= {expected_round}, f'Expected round >= {expected_round}, got {{r}}'\n"
                    "print(f'RESUME_GATE_OK round={r} steps={s} has_optim={\"optim\" in ck}', flush=True)\n"
                ),
            )
            if verify_r.returncode != 0 or "RESUME_GATE_OK" not in (verify_r.stdout or ""):
                raise RuntimeError(
                    f"Remote PyTorch resume gate failed (refusing to start from Round 1):\n"
                    f"{(verify_r.stdout or '')[-400:]}\n{(verify_r.stderr or '')[-400:]}"
                )
            log(f"[BOOTSTRAP 2/4] {(verify_r.stdout or '').strip().splitlines()[-1]}")

    if not is_warm_vm:
        log("[BOOTSTRAP 3/4] Syncing 4.5GB KartSim resource mirror & building KartSim-src/client on Colab...")
        mirror_py = r'''
import subprocess, sys
from pathlib import Path

kt = Path("/content/KartSim-NVIDIA-Warp/kart-train")
def run(cmd, cwd=kt):
    print(f"[REMOTE-SETUP] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)

run(f"{sys.executable} webclone/mirror.py sync")
run(f"{sys.executable} webclone/mirror.py binaries")
run(f"{sys.executable} webclone/fetch_packs.py --workers 32")
# Run setup_env.py --no-venv first (or repair esbuild postinstall if npm 12 blocked install.js)
rc = subprocess.run([sys.executable, "webclone/setup_env.py", "--no-venv"], cwd=kt).returncode
esb_install = kt / "webclone/KartSim-src/client/node_modules/esbuild/install.js"
if esb_install.is_file():
    run("node node_modules/esbuild/install.js", cwd=kt / "webclone/KartSim-src/client")
if rc != 0:
    run(f"{sys.executable} webclone/setup_env.py --no-venv")
run(f"{sys.executable} webclone/setup_env.py --no-venv --check")
run(f"{sys.executable} webclone/rl/train_xun_speed_foundation.py --dry-run")
'''
        res3 = run_colab(["exec", "-s", session_name, "--timeout", "1800"], timeout=2400.0, input_text=mirror_py)
        if res3.returncode != 0:
            raise RuntimeError(f"Remote mirror/setup failed:\n{res3.stdout}\n{res3.stderr}")
    log("[BOOTSTRAP 4/4] Remote KartSim environment & universe dry-run verified 100% ready!")


def run_training_with_keepalive_and_hf_backup(
    session_name: str,
    model_name: str,
    hf_repo: str,
    hf_filename: str,
    backup_interval_sec: float,
    train_hours: float,
    active_slots: int,
    total_envs: int,
    local_model_dir: Path,
    status_path: Path,
    stop_event: threading.Event,
) -> bool:
    """Launch & supervise `train_xun_speed_foundation.py` on Colab with active 20s kernel heartbeats
    and completely non-blocking 30-minute Hugging Face backups (`latest` + `best` + metric JSONs).
    Returns True if the target training horizon completed cleanly, False if interrupted/reclaimed."""
    remote_kt = "/content/KartSim-NVIDIA-Warp/kart-train"
    remote_mdir = f"{remote_kt}/models/{model_name}"
    remote_last_pt = f"{remote_mdir}/last.pt"
    remote_best_pt = f"{remote_mdir}/best.pt"
    remote_manifest = f"{remote_mdir}/manifest.json"
    remote_progress = f"{remote_mdir}/output/progress.csv"
    remote_metrics_jsonl = f"{remote_mdir}/output/metrics.jsonl"

    last_backup_ts = time.time()
    last_uploaded_round = -1
    last_pulled_latest_round = -1
    last_uploaded_best_round = -1
    last_uploaded_best_is_prov = True
    last_pulled_best_round = -1
    backup_count = 0
    # Seed state from prior supervisor status JSON so hot-restarting the local daemon
    # preserves exact backup cadence, numbering, and best-checkpoint tracking seamlessly.
    if status_path.is_file():
        try:
            prev_st = json.loads(status_path.read_text("utf-8"))
            if prev_st.get("modelName") == model_name and int(prev_st.get("lastUploadedRound") or -1) > 0:
                last_uploaded_round = int(prev_st["lastUploadedRound"])
                if prev_st.get("lastUploadedBestRound") is not None:
                    last_uploaded_best_round = int(prev_st["lastUploadedBestRound"])
                if prev_st.get("bestIsProvisional") is not None:
                    last_uploaded_best_is_prov = bool(prev_st["bestIsProvisional"])
                if int(prev_st.get("backupsCompleted") or 0) > 0:
                    backup_count = int(prev_st["backupsCompleted"])
                last_backup_ts = float(status_path.stat().st_mtime)
                log(
                    f"[SUPERVISOR INIT] Seeded prior backup state: backupsCompleted={backup_count}, "
                    f"lastUploadedRound={last_uploaded_round}, lastUploadedBestRound={last_uploaded_best_round} "
                    f"(provisional={last_uploaded_best_is_prov}), next periodic backup in "
                    f"~{max(0.0, backup_interval_sec - (time.time() - last_backup_ts)):.0f}s."
                )
        except Exception as exc:
            log(f"[SUPERVISOR INIT WARN] Could not seed prior status ({exc}); starting fresh counters.")

    backup_lock = threading.Lock()
    cycle_stop = threading.Event()
    periodic_tag = f"periodic_{max(1, int(round(backup_interval_sec / 60.0)))}m"

    def do_one_backup(reason: str) -> None:
        nonlocal last_backup_ts, last_uploaded_round, last_pulled_latest_round
        nonlocal last_uploaded_best_round, last_uploaded_best_is_prov, last_pulled_best_round, backup_count
        if not backup_lock.acquire(blocking=False):
            return
        try:
            with tempfile.TemporaryDirectory(prefix="colab_hf_pull_") as td:
                td_path = Path(td)
                pulled_pt = td_path / "last.pt"
                pulled_best = td_path / "best.pt"
                pulled_mf = td_path / "manifest.json"
                pulled_csv = td_path / "progress.csv"
                pulled_jsonl = td_path / "metrics.jsonl"

                dl_mf = run_colab(["download", "-s", session_name, remote_manifest, str(pulled_mf)], timeout=60.0)
                mf_data: dict[str, Any] = {}
                cur_round = 0
                cur_steps = 0
                if dl_mf.returncode == 0 and pulled_mf.is_file():
                    try:
                        mf_data = json.loads(pulled_mf.read_text("utf-8"))
                        cur_round = int(mf_data.get("rounds") or 0)
                        cur_steps = int(mf_data.get("steps") or 0)
                    except Exception:
                        pass
                if reason == "first_trained_round" and cur_round < 5:
                    return
                if reason.startswith("periodic") and cur_round <= 0:
                    return

                local_model_dir.mkdir(parents=True, exist_ok=True)
                local_out_dir = local_model_dir / "output"
                local_out_dir.mkdir(parents=True, exist_ok=True)

                dl_csv = run_colab(["download", "-s", session_name, remote_progress, str(pulled_csv)], timeout=60.0)
                if dl_csv.returncode == 0 and pulled_csv.is_file():
                    shutil.copy2(pulled_csv, local_out_dir / "progress.csv")
                dl_jl = run_colab(["download", "-s", session_name, remote_metrics_jsonl, str(pulled_jsonl)], timeout=60.0)
                if dl_jl.returncode == 0 and pulled_jsonl.is_file():
                    shutil.copy2(pulled_jsonl, local_out_dir / "metrics.jsonl")
                pulled_tlog = td_path / "log.txt"
                dl_tlog = run_colab(["download", "-s", session_name, f"{remote_mdir}/output/log.txt", str(pulled_tlog)], timeout=30.0)
                if dl_tlog.returncode == 0 and pulled_tlog.is_file() and pulled_tlog.stat().st_size > 0:
                    shutil.copy2(pulled_tlog, local_out_dir / "log.txt")

                best_eval_rec, _ = _select_best_eval_from_jsonl(local_out_dir / "metrics.jsonl")
                auth_best_round = int(best_eval_rec.get("round") or 0) if best_eval_rec is not None else 0
                best_changed = (
                    (auth_best_round > 0 and (last_uploaded_best_is_prov or auth_best_round != last_uploaded_best_round))
                    or (auth_best_round == 0 and last_uploaded_best_round < 0)
                )

                if reason.startswith("periodic") and cur_round == last_uploaded_round and not best_changed:
                    # Remote checkpoint save cadence may slightly lag a 15m tick (e.g. save-every 5 takes ~16m);
                    # retry in 60s instead of skipping an entire 15m window.
                    last_backup_ts = time.time() - backup_interval_sec + 60.0
                    return
                if last_uploaded_round > 0 and cur_round < last_uploaded_round:
                    log(
                        f"[HF-BACKUP ABORTED — ROUND REGRESSION] Remote round={cur_round} < "
                        f"last_uploaded_round={last_uploaded_round}; refusing to overwrite checkpoints!"
                    )
                    return

                t0 = time.time()
                local_last_path = local_model_dir / "last.pt"
                prev_local_last_sz = local_last_path.stat().st_size if local_last_path.is_file() else 0
                if cur_round != last_pulled_latest_round or not local_last_path.is_file() or prev_local_last_sz < 1024 * 1024:
                    dl = run_colab(["download", "-s", session_name, remote_last_pt, str(pulled_pt)], timeout=600.0)
                    if dl.returncode != 0 or not pulled_pt.is_file() or pulled_pt.stat().st_size < 1024 * 1024:
                        log(f"[HF-BACKUP WARN] Could not pull {remote_last_pt} ({dl.stderr.strip()[-200:]})")
                        return
                    if prev_local_last_sz > 500_000_000 and pulled_pt.stat().st_size < 400_000_000:
                        log(
                            f"[HF-BACKUP ABORTED — SIZE REGRESSION] Pulled last.pt ({pulled_pt.stat().st_size / 1048576:.1f} MB) "
                            f"shrank drastically vs existing ({prev_local_last_sz / 1048576:.1f} MB); refusing overwrite!"
                        )
                        return
                    tmp_local = local_model_dir / "last.pt.tmp"
                    shutil.copy2(pulled_pt, tmp_local)
                    tmp_local.replace(local_last_path)
                    last_pulled_latest_round = cur_round

                if pulled_mf.is_file():
                    shutil.copy2(pulled_mf, local_model_dir / "manifest.json")

                local_best_path = local_model_dir / "best.pt"
                prev_local_best_sz = local_best_path.stat().st_size if local_best_path.is_file() else 0
                effective_best_pt: Path | None = None
                if auth_best_round > 0:
                    if auth_best_round != last_pulled_best_round or not local_best_path.is_file() or prev_local_best_sz < 1024 * 1024:
                        dl_b = run_colab(["download", "-s", session_name, remote_best_pt, str(pulled_best)], timeout=600.0)
                        if dl_b.returncode == 0 and pulled_best.is_file() and pulled_best.stat().st_size >= 1024 * 1024:
                            if prev_local_best_sz > 500_000_000 and pulled_best.stat().st_size < 400_000_000:
                                log(
                                    f"[HF-BACKUP WARN — BEST SIZE REGRESSION] Pulled best.pt ({pulled_best.stat().st_size / 1048576:.1f} MB) "
                                    f"shrank vs existing ({prev_local_best_sz / 1048576:.1f} MB); keeping existing best.pt!"
                                )
                            else:
                                tmp_b = local_model_dir / "best.pt.tmp"
                                shutil.copy2(pulled_best, tmp_b)
                                tmp_b.replace(local_best_path)
                                last_pulled_best_round = auth_best_round
                        else:
                            log(f"[HF-BACKUP WARN] Could not pull {remote_best_pt}, falling back to existing best/latest.")
                    if local_best_path.is_file():
                        effective_best_pt = local_best_path
                if effective_best_pt is None:
                    # Pre-eval fallback: seed `best` with trained `last.pt` rather than Round-0 untrained seed
                    effective_best_pt = local_last_path

                latest_metrics, best_metrics, resolved_best_round, best_is_prov = build_latest_and_best_metrics_payloads(
                    model_name=model_name,
                    mf_data=mf_data,
                    csv_path=local_out_dir / "progress.csv",
                    jsonl_path=local_out_dir / "metrics.jsonl",
                    latest_pt=local_last_path,
                    best_pt=effective_best_pt if auth_best_round > 0 else None,
                )
                (local_out_dir / LATEST_METRICS_NAME).write_text(
                    json.dumps(latest_metrics, indent=2, ensure_ascii=False) + "\n", "utf-8"
                )
                (local_out_dir / BEST_METRICS_NAME).write_text(
                    json.dumps(best_metrics, indent=2, ensure_ascii=False) + "\n", "utf-8"
                )

                should_update_best = (
                    (resolved_best_round != last_uploaded_best_round)
                    or (best_is_prov != last_uploaded_best_is_prov)
                )
                best_tag = f"{resolved_best_round}{'(provisional)' if best_is_prov else '(NodeV8)'}"
                log_bundle = {
                    "logs/progress.csv": local_out_dir / "progress.csv",
                    "logs/metrics.jsonl": local_out_dir / "metrics.jsonl",
                    "logs/manifest.json": local_model_dir / "manifest.json",
                    "logs/training_log.txt": local_out_dir / "log.txt",
                    "logs/training_report.md": local_out_dir / "training_report.md",
                }
                info = sync_latest_and_best_to_hf(
                    repo_id=hf_repo,
                    latest_pt=local_last_path,
                    latest_metrics=latest_metrics,
                    best_pt=effective_best_pt,
                    best_metrics=best_metrics,
                    update_best=should_update_best,
                    commit_msg=(
                        f"[{reason}] Sync latest(round={cur_round}, steps={cur_steps}) "
                        f"& best(round={best_tag}) + metrics & logs"
                    ),
                    extra_files=log_bundle,
                )
                backup_count += 1
                last_uploaded_round = cur_round
                if info["uploadedBest"]:
                    last_uploaded_best_round = resolved_best_round
                    last_uploaded_best_is_prov = best_is_prov
                last_backup_ts = time.time()
                write_status(status_path, {
                    "phase": "training_on_80g_colab",
                    "session": session_name,
                    "modelName": model_name,
                    "hfRepo": hf_repo,
                    "repoFiles": info["repoFilesNow"],
                    "backupsCompleted": backup_count,
                    "lastUploadedRound": last_uploaded_round,
                    "lastUploadedSteps": cur_steps,
                    "lastUploadedBestRound": last_uploaded_best_round,
                    "bestIsProvisional": last_uploaded_best_is_prov,
                    "lastCommitOid": info["commitOid"],
                    "backupIntervalSec": backup_interval_sec,
                    "trainHours": train_hours,
                })
                log(
                    f"[HF-BACKUP #{backup_count} OK] ({reason}, {time.time() - t0:.1f}s non-blocking) "
                    f"Synced {info['repoId']} latest=r{cur_round} ({info['latestSizeMB']} MB) "
                    f"best=r{best_tag} (updatedBest={info['uploadedBest']}) "
                    f"removedOld={info['removedOldFiles']} repoFiles={info['repoFilesNow']}"
                )
        except Exception as exc:
            log(f"[HF-BACKUP ERROR] {exc}")
            if reason.startswith("periodic"):
                last_backup_ts = time.time() - backup_interval_sec + 90.0
        finally:
            backup_lock.release()

    def background_maintenance_loop() -> None:
        """Runs every 30s on local VM: refreshes Colab runtime proxy token, watches for new Node V8 best evals,
        and triggers periodic non-blocking HF backups."""
        token_refresh_ts = time.time()
        eval_peek_ts = time.time()
        first_milestone_uploaded = last_uploaded_round >= 5
        while not stop_event.is_set() and not cycle_stop.wait(30.0):
            now = time.time()
            # 1) Proactive Colab session/proxy-token sync every 20 minutes
            if (now - token_refresh_ts) >= 1200.0:
                try:
                    run_colab(["sessions"], timeout=30.0)
                    token_refresh_ts = now
                except Exception as exc:
                    log(f"[KEEPALIVE WARN] proxy-token sync check: {exc}")

            # 2) Upload initial/migrated 4-file bundle as soon as round >= 5 is saved, then every `backup_interval_sec`
            if not first_milestone_uploaded:
                do_one_backup("first_trained_round")
                if last_uploaded_round >= 5:
                    first_milestone_uploaded = True
                continue

            if (now - last_backup_ts) >= backup_interval_sec:
                threading.Thread(target=do_one_backup, args=(periodic_tag,), daemon=True).start()
                eval_peek_ts = now
                continue

            # 3) Lightweight 2-minute peek at 2KB `metrics.jsonl` so whenever a 25-round Node V8 benchmark
            #    elects a new `best.pt`, `best` + `best_metrics.json` go live on Hugging Face immediately!
            if (now - eval_peek_ts) >= 120.0:
                eval_peek_ts = now
                try:
                    with tempfile.TemporaryDirectory(prefix="colab_peek_eval_") as ptd:
                        p_jl = Path(ptd) / "metrics.jsonl"
                        dl_p = run_colab(["download", "-s", session_name, remote_metrics_jsonl, str(p_jl)], timeout=30.0)
                        if dl_p.returncode == 0 and p_jl.is_file():
                            b_rec, _ = _select_best_eval_from_jsonl(p_jl)
                            if b_rec is not None:
                                b_rnd = int(b_rec.get("round") or 0)
                                if b_rnd > 0 and (last_uploaded_best_is_prov or b_rnd != last_uploaded_best_round):
                                    threading.Thread(target=do_one_backup, args=(f"new_best_eval_r{b_rnd}",), daemon=True).start()
                except Exception:
                    pass

    maint_thread = threading.Thread(target=background_maintenance_loop, daemon=True)
    maint_thread.start()

    # Remote kernel supervisor script: launches trainer if not already running & streams iopub heartbeats every 20s
    remote_supervisor = f'''
import os, subprocess, sys, time
from pathlib import Path

kt = Path({remote_kt!r})
pid_file = Path("/content/xun_foundation_trainer.pid")
detach_file = Path("/content/detach_supervisor")
detach_file.unlink(missing_ok=True)
out_log = Path({remote_mdir!r}) / "output" / "log.txt"
out_log.parent.mkdir(parents=True, exist_ok=True)
raw_path = Path("/content/trainer_stdout.log")

def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{{pid}}/cmdline").read_text(errors="ignore")
        return "train_xun_speed_foundation.py" in cmdline
    except Exception:
        return False

existing_pid = 0
if pid_file.is_file():
    try:
        cand = int(pid_file.read_text().strip())
        if pid_alive(cand):
            existing_pid = cand
    except Exception:
        pass

if existing_pid:
    print(f"[REMOTE-KEEPALIVE] Reattached to running trainer PID={{existing_pid}}", flush=True)
    proc = None
    watched_pid = existing_pid
    last_pos = max(0, raw_path.stat().st_size - 4096) if raw_path.is_file() else 0
else:
    last_pos = raw_path.stat().st_size if raw_path.is_file() else 0
    cmd = [
        sys.executable,
        "-u",
        "webclone/rl/train_xun_speed_foundation.py",
        "--name", {model_name!r},
        "--arch", "foundation_xl",
        "--hours", "{train_hours:g}",
        "--active-slots", "{active_slots}",
        "--total-envs", "{total_envs}",
        "--rollout", "128",
        "--minibatch", "4096",
        "--microbatch", "4096",
        "--amp-bf16",
        "--rotate-every", "4",
        "--save-every", "3",
        "--eval-every", "25",
        "--min-vram-gb", "{MIN_VRAM_GIB}",
        "--resume", "auto",
    ]
    child_env = dict(os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print(f"[REMOTE-KEEPALIVE] Launching trainer: {{' '.join(cmd)}}", flush=True)
    raw_log = open(raw_path, "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=kt, stdout=raw_log, stderr=subprocess.STDOUT, env=child_env, start_new_session=True)
    watched_pid = proc.pid
    pid_file.write_text(str(watched_pid))
    print(f"[REMOTE-KEEPALIVE] Trainer started with PID={{watched_pid}}", flush=True)

while True:
    if detach_file.is_file():
        detach_file.unlink(missing_ok=True)
        print(f"[REMOTE-KEEPALIVE] Clean supervisor detach requested; trainer PID={{watched_pid}} continues undisturbed.", flush=True)
        sys.exit(0)
    alive = (proc.poll() is None) if proc is not None else pid_alive(watched_pid)
    if raw_path.is_file():
        with raw_path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(last_pos)
            chunk = f.read()
            last_pos = f.tell()
        if chunk:
            print(chunk, end="", flush=True)
    smi = ""
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=10
        ).strip()
    except Exception:
        pass
    print(f"[HEARTBEAT] pid={{watched_pid}} alive={{alive}} gpu=[{{smi}}]", flush=True)
    if not alive:
        rc = proc.returncode if proc is not None else 0
        print(f"[REMOTE-KEEPALIVE] Trainer PID={{watched_pid}} exited with code={{rc}}", flush=True)
        sys.exit(rc or 0)
    time.sleep(20.0)
'''

    local_stop_sentinel = local_model_dir / "STOP_PRETRAINING"
    consecutive_fast_exits = 0

    try:
        # Keep active `colab exec --timeout 0` connected; auto-reattach if websocket ever drops while VM lives!
        while not stop_event.is_set():
            write_status(status_path, {
                "phase": "training_on_80g_colab",
                "session": session_name,
                "modelName": model_name,
                "hfRepo": hf_repo,
                "backupsCompleted": backup_count,
                "lastUploadedRound": last_uploaded_round,
                "lastUploadedBestRound": last_uploaded_best_round,
                "bestIsProvisional": last_uploaded_best_is_prov,
                "backupIntervalSec": backup_interval_sec,
                "trainHours": train_hours,
            })
            exec_t0 = time.time()
            env = dict(os.environ)
            env["PATH"] = f"{LOCAL_BIN_DIR}:{env.get('PATH', '')}"
            proc = subprocess.Popen(
                [COLAB_BIN, "exec", "-s", session_name, "--timeout", "0"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(remote_supervisor)
            proc.stdin.close()

            trainer_finished_cleanly = False
            trainer_crashed = False
            ws_dropped = False
            last_line_ts = [time.time()]
            exec_done = threading.Event()

            def _exec_silence_watchdog() -> None:
                nonlocal ws_dropped
                while not exec_done.wait(15.0):
                    if stop_event.is_set() or proc.poll() is not None:
                        return
                    if (time.time() - last_line_ts[0]) > 120.0:
                        log("[KEEPALIVE WATCHDOG] No output from colab exec for >120s; killing wedged colab-cli process...")
                        ws_dropped = True
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return

            wd_thread = threading.Thread(target=_exec_silence_watchdog, daemon=True)
            wd_thread.start()
            try:
                for line in proc.stdout:
                    last_line_ts[0] = time.time()
                    text = line.rstrip("\n")
                    print(text, flush=True)
                    if "RESULT XUN_SPEED_FOUNDATION COMPLETED_CLEANLY" in text:
                        trainer_finished_cleanly = True
                    elif "RESULT XUN_SPEED_FOUNDATION CRASHED_OR_ABORTED" in text:
                        trainer_crashed = True
                    elif "RuntimeError: Connection was lost." in text:
                        ws_dropped = True
                        log("[KEEPALIVE WS-DROP] Detected hung google-colab-cli websocket drop; force-closing client to self-heal...")
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        break
                    if stop_event.is_set():
                        proc.terminate()
                        break
            finally:
                exec_done.set()
            rc = proc.wait()
            exec_dur = time.time() - exec_t0

            if trainer_finished_cleanly and not trainer_crashed:
                if train_hours <= 0.0 and not local_stop_sentinel.exists():
                    log(
                        "[HORIZON ROLLOVER] Prior finite-horizon trainer finished cleanly while supervisor is in "
                        "unlimited convergence-driven mode (--hours 0); backing up, syncing KartSim-src with "
                        "latest origin/main, and seamlessly continuing with --hours 0 --save-every 3 --resume auto!"
                    )
                    do_one_backup("horizon_rollover")
                    sync_res = run_colab(
                        ["exec", "-s", session_name, "--timeout", "300"],
                        timeout=360.0,
                        input_text=(
                            "import subprocess, sys\n"
                            "repo = '/content/KartSim-NVIDIA-Warp'\n"
                            "kt = repo + '/kart-train'\n"
                            "subprocess.run('git fetch origin main && git reset --hard origin/main', shell=True, cwd=repo, check=True)\n"
                            "subprocess.run([sys.executable, 'webclone/setup_env.py', '--no-venv'], cwd=kt, check=True)\n"
                            "print('ROLLOVER_SYNC_OK', flush=True)\n"
                        ),
                    )
                    if sync_res.returncode != 0:
                        log(f"[HORIZON ROLLOVER WARN] setup_env sync returned rc={sync_res.returncode}: {(sync_res.stderr or '')[-200:]}")
                    time.sleep(3.0)
                    consecutive_fast_exits = 0
                    continue
                log("[COMPLETE] Pretraining completed cleanly on Colab! Running final Hugging Face backup...")
                do_one_backup("final_complete")
                return True

            if stop_event.is_set():
                log("[STOP] Supervisor stopping; running final checkpoint backup...")
                do_one_backup("supervisor_stop")
                return False

            # Check if session is still alive on Colab server (transient websocket drop / trainer restart vs Colab VM preemption)
            chk = run_colab(["sessions"], timeout=30.0)
            if f"[{session_name}]" in (chk.stdout or ""):
                if ws_dropped and not trainer_crashed:
                    log(
                        f"[KEEPALIVE SELF-HEAL] Session '{session_name}' is alive after websocket drop; "
                        f"restarting Jupyter kernel (detached GPU trainer stays 100% undisturbed) & reattaching in 3s..."
                    )
                    try:
                        run_colab(["restart-kernel", "-s", session_name], timeout=30.0)
                    except Exception as k_exc:
                        log(f"[KEEPALIVE WARN] restart-kernel: {k_exc}")
                    consecutive_fast_exits = 0
                    time.sleep(3.0)
                    continue
                if trainer_crashed or rc != 0:
                    if exec_dur < 15.0 and not trainer_crashed:
                        consecutive_fast_exits += 1
                    else:
                        consecutive_fast_exits = 0
                    if consecutive_fast_exits >= 2:
                        log(
                            f"[KEEPALIVE KERNEL-RECOVERY] colab exec failed fast {consecutive_fast_exits}x "
                            f"(rc={rc}) while session '{session_name}' is alive; restarting Jupyter kernel "
                            f"(detached GPU trainer remains undisturbed) before reattaching..."
                        )
                        try:
                            run_colab(["restart-kernel", "-s", session_name], timeout=30.0)
                        except Exception as k_exc:
                            log(f"[KEEPALIVE WARN] restart-kernel: {k_exc}")
                        consecutive_fast_exits = 0
                        time.sleep(3.0)
                        continue
                    log(f"[TRAINER/EXEC EXIT] Remote exec exited (rc={rc}, crashed={trainer_crashed}) while session '{session_name}' is alive; backing up & reattaching in 10s...")
                    do_one_backup("crash_recovery")
                    time.sleep(10.0)
                else:
                    consecutive_fast_exits = 0
                    log(f"[KEEPALIVE REATTACH] colab exec exited (rc={rc}) while session '{session_name}' is alive; reattaching in 5s...")
                    time.sleep(5.0)
                continue
            else:
                log(
                    f"[SESSION RECLAIMED BY COLAB] Session '{session_name}' was reclaimed by Google Colab backend. "
                    f"Re-entering high-frequency >=80GB GPU sniper to pull latest GitHub repo & auto-resume from latest backup!"
                )
                return False
        return False
    finally:
        cycle_stop.set()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="kart-xun-80g", help="Colab CLI session name")
    ap.add_argument("--model-name", default="xun_speed_foundation_v1")
    ap.add_argument("--hf-repo", default="Jaython/kartsim-xun-speed-foundation")
    ap.add_argument("--hf-filename", default="kartsim_xun_speed_foundation.pt")
    ap.add_argument("--backup-interval-sec", type=float, default=900.0, help="15-minute HF 4-file backup interval")
    ap.add_argument("--hours", type=float, default=0.0, help="Target training hours per session (0 = unlimited convergence-driven)")
    ap.add_argument("--active-slots", type=int, default=42, help="Concurrent WarpKartVecEnv slots on >=80GB GPU")
    ap.add_argument("--total-envs", type=int, default=5376, help="Total parallel GPU environments on >=80GB GPU")
    ap.add_argument(
        "--status-file",
        default=str(HERE / "models" / "xun_speed_foundation_v1" / "colab_80g_supervisor_status.json"),
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    status_path = Path(args.status_file)
    local_model_dir = HERE / "models" / args.model_name
    stop_event = threading.Event()

    def _handle_sig(signum, _frame):
        log(f"Received signal {signum}, shutting down supervisor gracefully...")
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    while not stop_event.is_set():
        gpu_probe = snipe_80gb_colab_session(args.session, status_path, stop_event)
        try:
            bootstrap_remote_colab_env(
                session_name=args.session,
                model_name=args.model_name,
                hf_repo=args.hf_repo,
                hf_filename=args.hf_filename,
                local_model_dir=local_model_dir,
            )
            completed_all = run_training_with_keepalive_and_hf_backup(
                session_name=args.session,
                model_name=args.model_name,
                hf_repo=args.hf_repo,
                hf_filename=args.hf_filename,
                backup_interval_sec=args.backup_interval_sec,
                train_hours=args.hours,
                active_slots=args.active_slots,
                total_envs=args.total_envs,
                local_model_dir=local_model_dir,
                status_path=status_path,
                stop_event=stop_event,
            )
            mf_path = local_model_dir / "manifest.json"
            if mf_path.is_file():
                mf = json.loads(mf_path.read_text("utf-8"))
                log(f"Session cycle ended; latest synced manifest rounds={mf.get('rounds')} steps={mf.get('steps')}.")
            if completed_all:
                log("[ALL DONE] Xun-Speed Foundation pretraining completed cleanly and backed up to Hugging Face!")
                write_status(status_path, {
                    "phase": "completed",
                    "session": args.session,
                    "modelName": args.model_name,
                    "hfRepo": args.hf_repo,
                    "gpu": gpu_probe,
                })
                return 0
        except Exception as exc:
            log(f"[SUPERVISOR CYCLE ERROR] {exc}")
            stop_event.wait(5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
