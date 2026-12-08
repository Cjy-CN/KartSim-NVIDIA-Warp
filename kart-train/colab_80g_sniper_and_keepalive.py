#!/usr/bin/env python3
"""High-Frequency Colab >=80GB GPU Sniper, Remote Environment Bootstrapper,
Perpetual Jupyter-Kernel Keepalive Supervisor, and Non-Blocking 30-Minute
Hugging Face Single-File Backup Daemon for KartSim Foundation Base Training.

Strict guarantees:
  1. ONLY requests 80GB-capable GPUs (`H100 --high-mem`, `H100`, `A100 --high-mem`, `A100`).
     NEVER downgrades to G4, L4, T4, or CPU.
  2. Immediately probes actual allocated GPU VRAM (`torch.cuda.get_device_properties(0).total_memory`
     and `nvidia-smi`). Any card below 80GB class (`< 75.0 GiB` / `< 76000 MiB`, e.g. A100-40GB)
     is IMMEDIATELY released via `colab stop` within seconds without starting training.
  3. High-frequency preemption loop (`COLAB_CLI_ASSIGN_RETRIES=0`, ~1.5-2.5s jittered interval,
     auto-reconciling timeouts and respecting 429 rate limits).
  4. Syncs latest `origin/main` from GitHub + local trainer scripts, restores latest checkpoint
     from Hugging Face private repo if resuming, and bootstraps Node 22 + Warp + 4.5GB mirror.
  5. Maintains 24/7 Colab VM liveness via continuous 20-second Jupyter kernel `iopub` heartbeats
     + periodic proxy-token refresh (`colab sessions`).
  6. Every 30 minutes (`1800s`), pulls `last.pt` out-of-band via `colab download` (0ms blocking
     on the GPU training process) and replaces the SINGLE model file
     `kartsim_xun_speed_foundation.pt` in private repo `Jaython/kartsim-xun-speed-foundation`.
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
COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or "/home/antigravity/.local/bin/colab"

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
    env["PATH"] = f"/home/antigravity/.local/bin:{env.get('PATH', '')}"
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


def upload_single_model_to_hf(
    local_pt: Path,
    repo_id: str,
    filename_in_repo: str,
    commit_msg: str,
) -> dict[str, Any]:
    """Replace the single model file in `repo_id` (private=True) and remove any stray non-.gitattributes files."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    ops: list[Any] = [CommitOperationAdd(path_in_repo=filename_in_repo, path_or_fileobj=str(local_pt))]
    removed: list[str] = []
    for sib in (info.siblings or []):
        fn = sib.rfilename
        if fn not in (filename_in_repo, ".gitattributes"):
            ops.append(CommitOperationDelete(path_in_repo=fn))
            removed.append(fn)
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=commit_msg,
    )
    verify_info = api.repo_info(repo_id=repo_id, repo_type="model")
    files_now = sorted(s.rfilename for s in (verify_info.siblings or []))
    return {
        "repoId": repo_id,
        "private": bool(verify_info.private),
        "file": filename_in_repo,
        "sizeMB": round(local_pt.stat().st_size / (1024 * 1024), 2),
        "commitOid": getattr(commit_info, "oid", ""),
        "removedOldFiles": removed,
        "repoFilesNow": files_now,
    }


def maybe_fetch_existing_hf_checkpoint(repo_id: str, filename_in_repo: str, dest_pt: Path) -> bool:
    """If `repo_id` already has `filename_in_repo` (or local `dest_pt` exists), ensure latest checkpoint is ready for resume."""
    if dest_pt.is_file() and dest_pt.stat().st_size > 1024 * 1024:
        log(f"[RESUME] Found local checkpoint {dest_pt} ({dest_pt.stat().st_size / 1048576:.1f} MB).")
        return True
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        names = {s.rfilename for s in (info.siblings or [])}
        if filename_in_repo not in names:
            return False
        log(f"[RESUME] Downloading existing checkpoint {repo_id}/{filename_in_repo} from Hugging Face...")
        cached = hf_hub_download(repo_id=repo_id, filename=filename_in_repo, repo_type="model")
        dest_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dest_pt)
        log(f"[RESUME] Downloaded {dest_pt} ({dest_pt.stat().st_size / 1048576:.1f} MB).")
        return True
    except Exception as exc:
        log(f"[RESUME] No remote HF checkpoint to restore yet ({exc}).")
        return False


def bootstrap_remote_colab_env(
    session_name: str,
    model_name: str,
    hf_repo: str,
    hf_filename: str,
    local_model_dir: Path,
) -> None:
    """Bootstrap latest GitHub repo, Node 22+, Warp GPU, 4.5GB mirror, and trainer scripts on the >=80GB Colab VM."""
    # Fast-path check if this live >=80GB Colab VM is already bootstrapped
    warm_chk = run_colab(
        ["exec", "-s", session_name, "--timeout", "45"],
        timeout=60.0,
        input_text=(
            "import os, subprocess, sys\n"
            "kt = '/content/KartSim-NVIDIA-Warp/kart-train'\n"
            "ok = os.path.isdir(kt) and subprocess.run([sys.executable, 'webclone/setup_env.py', '--no-venv', '--check'], cwd=kt).returncode == 0\n"
            "has_ckpt = os.path.isfile(f'{kt}/models/" + model_name + "/last.pt')\n"
            "print(f'WARM_VM={int(ok)} HAS_REMOTE_CKPT={int(has_ckpt)}', flush=True)\n"
        ),
    )
    warm_out = warm_chk.stdout or ""
    is_warm_vm = (warm_chk.returncode == 0) and ("WARM_VM=1" in warm_out)
    has_remote_ckpt = "HAS_REMOTE_CKPT=1" in warm_out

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
        log("[BOOTSTRAP FAST-PATH] Existing >=80GB Colab VM environment & Warp cache already ready!")

    log("[BOOTSTRAP 2/4] Uploading latest trainer & fixed CLI files to Colab VM...")
    files_to_sync = [
        (
            REPO_ROOT / "kart-train/webclone/rl/kart_cli.py",
            "/content/KartSim-NVIDIA-Warp/kart-train/webclone/rl/kart_cli.py",
        ),
        (
            REPO_ROOT / "kart-train/webclone/rl/foundation_model.py",
            "/content/KartSim-NVIDIA-Warp/kart-train/webclone/rl/foundation_model.py",
        ),
        (
            REPO_ROOT / "kart-train/webclone/rl/train_xun_speed_foundation.py",
            "/content/KartSim-NVIDIA-Warp/kart-train/webclone/rl/train_xun_speed_foundation.py",
        ),
    ]
    for local_f, remote_f in files_to_sync:
        up = run_colab(["upload", "-s", session_name, str(local_f), remote_f], timeout=120.0)
        if up.returncode != 0:
            raise RuntimeError(f"Failed to upload {local_f} -> {remote_f}: {up.stdout} {up.stderr}")

    # Restore existing checkpoint for seamless resume if not already present on remote Colab VM
    local_last = local_model_dir / "last.pt"
    if not has_remote_ckpt and maybe_fetch_existing_hf_checkpoint(hf_repo, hf_filename, local_last):
        remote_mdir = f"/content/KartSim-NVIDIA-Warp/kart-train/models/{model_name}"
        mk = run_colab(
            ["exec", "-s", session_name, "--timeout", "60"],
            timeout=90.0,
            input_text=f"import os; os.makedirs({remote_mdir!r}, exist_ok=True)",
        )
        if mk.returncode == 0:
            log(f"[BOOTSTRAP 2/4] Uploading resume checkpoint ({local_last.stat().st_size / 1048576:.1f} MB) to Colab...")
            up_ckpt = run_colab(["upload", "-s", session_name, str(local_last), f"{remote_mdir}/last.pt"], timeout=600.0)
            if up_ckpt.returncode != 0:
                log(f"[WARN] Resume checkpoint upload returned non-zero: {up_ckpt.stderr}")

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
    and completely non-blocking 30-minute single-file Hugging Face backups.
    Returns True if the target training horizon completed cleanly, False if interrupted/reclaimed."""
    remote_kt = "/content/KartSim-NVIDIA-Warp/kart-train"
    remote_mdir = f"{remote_kt}/models/{model_name}"
    remote_last_pt = f"{remote_mdir}/last.pt"
    remote_manifest = f"{remote_mdir}/manifest.json"
    remote_progress = f"{remote_mdir}/output/progress.csv"

    last_backup_ts = time.time()
    last_uploaded_round = -1
    backup_count = 0
    backup_lock = threading.Lock()
    cycle_stop = threading.Event()

    def do_one_backup(reason: str) -> None:
        nonlocal last_backup_ts, last_uploaded_round, backup_count
        if not backup_lock.acquire(blocking=False):
            return
        try:
            with tempfile.TemporaryDirectory(prefix="colab_hf_pull_") as td:
                td_path = Path(td)
                pulled_pt = td_path / "last.pt"
                pulled_mf = td_path / "manifest.json"
                pulled_csv = td_path / "progress.csv"

                dl_mf = run_colab(["download", "-s", session_name, remote_manifest, str(pulled_mf)], timeout=60.0)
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
                if reason.startswith("periodic") and cur_round == last_uploaded_round:
                    last_backup_ts = time.time()
                    return

                t0 = time.time()
                dl = run_colab(["download", "-s", session_name, remote_last_pt, str(pulled_pt)], timeout=600.0)
                if dl.returncode != 0 or not pulled_pt.is_file() or pulled_pt.stat().st_size < 1024 * 1024:
                    log(f"[HF-BACKUP WARN] Could not pull {remote_last_pt} ({dl.stderr.strip()[-200:]})")
                    return

                # Mirror locally first (atomic replace)
                local_model_dir.mkdir(parents=True, exist_ok=True)
                (local_model_dir / "output").mkdir(parents=True, exist_ok=True)
                tmp_local = local_model_dir / "last.pt.tmp"
                shutil.copy2(pulled_pt, tmp_local)
                tmp_local.replace(local_model_dir / "last.pt")
                if pulled_mf.is_file():
                    shutil.copy2(pulled_mf, local_model_dir / "manifest.json")
                dl_csv = run_colab(["download", "-s", session_name, remote_progress, str(pulled_csv)], timeout=60.0)
                if dl_csv.returncode == 0 and pulled_csv.is_file():
                    shutil.copy2(pulled_csv, local_model_dir / "output" / "progress.csv")

                # Upload to private Hugging Face repo, replacing the SINGLE model file in place
                info = upload_single_model_to_hf(
                    local_model_dir / "last.pt",
                    repo_id=hf_repo,
                    filename_in_repo=hf_filename,
                    commit_msg=f"[{reason}] Update Xun-Speed Foundation checkpoint (round={cur_round}, steps={cur_steps})",
                )
                backup_count += 1
                last_uploaded_round = cur_round
                last_backup_ts = time.time()
                write_status(status_path, {
                    "phase": "training_on_80g_colab",
                    "session": session_name,
                    "modelName": model_name,
                    "hfRepo": f"{hf_repo}/{hf_filename}",
                    "backupsCompleted": backup_count,
                    "lastUploadedRound": last_uploaded_round,
                    "lastUploadedSteps": cur_steps,
                    "lastCommitOid": info["commitOid"],
                })
                log(
                    f"[HF-BACKUP #{backup_count} OK] ({reason}, {time.time() - t0:.1f}s non-blocking) "
                    f"Replaced {info['repoId']}/{info['file']} ({info['sizeMB']} MB, round={cur_round}, "
                    f"steps={cur_steps}, private={info['private']}, repoFiles={info['repoFilesNow']})"
                )
        except Exception as exc:
            log(f"[HF-BACKUP ERROR] {exc}")
        finally:
            backup_lock.release()

    def background_maintenance_loop() -> None:
        """Runs every 30s on local VM: refreshes Colab runtime proxy token & triggers 30m non-blocking HF backups."""
        token_refresh_ts = time.time()
        first_milestone_uploaded = False
        while not stop_event.is_set() and not cycle_stop.wait(30.0):
            now = time.time()
            # 1) Proactive Colab session/proxy-token sync every 20 minutes
            if (now - token_refresh_ts) >= 1200.0:
                try:
                    run_colab(["sessions"], timeout=30.0)
                    token_refresh_ts = now
                except Exception as exc:
                    log(f"[KEEPALIVE WARN] proxy-token sync check: {exc}")

            # 2) Upload first trained milestone as soon as round >= 5 is saved, then strictly every 30 minutes (`1800s`)
            if not first_milestone_uploaded:
                do_one_backup("first_trained_round")
                if last_uploaded_round >= 5:
                    first_milestone_uploaded = True
            elif (now - last_backup_ts) >= backup_interval_sec:
                threading.Thread(target=do_one_backup, args=("periodic_30m",), daemon=True).start()

    maint_thread = threading.Thread(target=background_maintenance_loop, daemon=True)
    maint_thread.start()

    # Remote kernel supervisor script: launches trainer if not already running & streams iopub heartbeats every 20s
    remote_supervisor = f'''
import os, subprocess, sys, time
from pathlib import Path

kt = Path({remote_kt!r})
pid_file = Path("/content/xun_foundation_trainer.pid")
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
        "--save-every", "5",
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

    try:
        # Keep active `colab exec --timeout 0` connected; auto-reattach if websocket ever drops while VM lives!
        while not stop_event.is_set():
            write_status(status_path, {
                "phase": "training_on_80g_colab",
                "session": session_name,
                "modelName": model_name,
                "hfRepo": f"{hf_repo}/{hf_filename}",
                "backupsCompleted": backup_count,
                "lastUploadedRound": last_uploaded_round,
            })
            env = dict(os.environ)
            env["PATH"] = f"/home/antigravity/.local/bin:{env.get('PATH', '')}"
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
            for line in proc.stdout:
                text = line.rstrip("\n")
                print(text, flush=True)
                if "RESULT XUN_SPEED_FOUNDATION COMPLETED_CLEANLY" in text:
                    trainer_finished_cleanly = True
                elif "RESULT XUN_SPEED_FOUNDATION CRASHED_OR_ABORTED" in text:
                    trainer_crashed = True
                if stop_event.is_set():
                    proc.terminate()
                    break
            rc = proc.wait()

            if trainer_finished_cleanly and not trainer_crashed:
                log("[COMPLETE] Full target training finished cleanly on Colab! Running final single-file Hugging Face backup...")
                do_one_backup("final_complete")
                return True

            if stop_event.is_set():
                log("[STOP] Supervisor stopping; running final checkpoint backup...")
                do_one_backup("supervisor_stop")
                return False

            # Check if session is still alive on Colab server (transient websocket drop / trainer restart vs Colab VM preemption)
            chk = run_colab(["sessions"], timeout=30.0)
            if f"[{session_name}]" in (chk.stdout or ""):
                if trainer_crashed or rc != 0:
                    log(f"[TRAINER CRASHED] Remote trainer exited (rc={rc}) while session '{session_name}' is alive; backing up & restarting in 10s...")
                    do_one_backup("crash_recovery")
                    time.sleep(10.0)
                else:
                    log(f"[KEEPALIVE REATTACH] colab exec exited (rc={rc}) while session '{session_name}' is alive; reattaching in 5s...")
                    time.sleep(5.0)
                continue
            else:
                log(
                    f"[SESSION RECLAIMED BY COLAB] Session '{session_name}' was reclaimed by Google Colab backend. "
                    f"Re-entering high-frequency >=80GB GPU sniper to auto-resume from latest backup!"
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
    ap.add_argument("--backup-interval-sec", type=float, default=1800.0, help="30-minute HF single-file backup interval")
    ap.add_argument("--hours", type=float, default=24.0, help="Target training hours per session")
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
                log("[ALL DONE] 24-hour Xun-Speed Foundation training target completed and backed up to Hugging Face!")
                write_status(status_path, {
                    "phase": "completed",
                    "session": args.session,
                    "modelName": args.model_name,
                    "hfRepo": f"{args.hf_repo}/{args.hf_filename}",
                    "gpu": gpu_probe,
                })
                return 0
        except Exception as exc:
            log(f"[SUPERVISOR CYCLE ERROR] {exc}")
            stop_event.wait(5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
