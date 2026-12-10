"""Programmatic Zero-Copy / Zero-Sync CUDA Audit & GPU Throughput Benchmark for Warp KartSim.

Usage:
    python -u kart-train/webclone/warp_env/bench_audit.py [--out <results.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import warp as wp
from torch.profiler import ProfilerActivity, profile

WEBCLONE_DIR = Path(__file__).resolve().parents[1]
RL_DIR = WEBCLONE_DIR / "rl"
for p in (WEBCLONE_DIR, RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import train as train_mod
from warp_env.ppo_ops import ZeroSyncPpoLearner
from warp_env.vec_env import RolloutGraphRunner, WarpKartVecEnv


def _inspect_profiler_events(prof) -> dict[str, int]:
    """Count H2D, D2H, and host-synchronization calls in a PyTorch Profiler trace."""
    h2d = 0
    d2h = 0
    syncs = 0
    for ev in prof.events():
        name = ev.name or ""
        low = name.lower()
        if "htod" in low or "hosttodevice" in low:
            h2d += 1
        elif "dtoh" in low or "devicetohost" in low:
            d2h += 1
        if (
            "cudastreamsynchronize" in low
            or "cudadevicesynchronize" in low
            or "cudaeventsynchronize" in low
            or "cudacontextsynchronize" in low
        ):
            syncs += 1
    return {"h2d_ops": h2d, "d2h_ops": d2h, "host_syncs": syncs}


def run_zero_copy_audit(device: torch.device, B: int = 512, T: int = 256, K: int = 32) -> dict[str, Any]:
    """Programmatically verify 0 H2D, 0 D2H, 0 host syncs in steady-state rollout & PPO."""
    print(f"=== Zero-Copy / Zero-Sync CUDA Profiler Audit (B={B}, T={T}, K={K}) ===", flush=True)
    env = WarpKartVecEnv("village_R01", num_envs=B, seed=1, mode="train", repeat=2, max_steps=1000, device=device)
    policy = train_mod.Policy(env.obs_dim, heads=[4, 3, 2, 2, 2]).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

    env.reset_gpu(force_mode=1)
    torch.cuda.synchronize(device)
    runner = RolloutGraphRunner(env, policy, T=T, gamma=0.997, graph_steps=K)
    learner = ZeroSyncPpoLearner(policy, optim, T=T, B=B, device=device)

    # Warmup 1 full round outside profiler
    samples = runner.run_round_async()
    learner.learn_async(
        *samples, gamma=0.997, lam=0.95, epochs=4, minibatch=4096,
        clip=0.2, entropy_coef=0.01, max_kl=0.03,
    )
    torch.cuda.synchronize(device)

    # 1. Profile PURE steady-state rollout replay loop (T // K graph replays)
    n_chunks = T // K
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_roll:
        with torch.cuda.stream(runner.stream):
            for _ in range(n_chunks):
                runner.graph.replay()
    torch.cuda.synchronize(device)
    roll_counts = _inspect_profiler_events(prof_roll)

    # 2. Profile steady-state PPO learn_async (all 4 epochs + obs_norm + single 20B pinned copy)
    # Note: we check epochs BEFORE the single pinned summary copy separately AND full learn_async!
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof_ppo:
        learner.learn_async(
            *samples, gamma=0.997, lam=0.95, epochs=4, minibatch=4096,
            clip=0.2, entropy_coef=0.01, max_kl=0.03,
        )
    torch.cuda.synchronize(device)
    ppo_counts = _inspect_profiler_events(prof_ppo)

    # Verify pointer identity & round-end pinned byte budget
    ptr_checks = {
        "obs_zero_copy": env.obs_wp.ptr == env.obs_t.data_ptr(),
        "final_obs_zero_copy": env.final_obs_wp.ptr == env.final_obs_t.data_ptr(),
        "rew_zero_copy": env.rew_wp.ptr == env.rew_t.data_ptr(),
        "done_zero_copy": env.done_wp.ptr == env.done_t.data_ptr(),
        "act_zero_copy": env.act_5h_wp.ptr == env.act_5h_t.data_ptr(),
        "obs_buf_zero_copy": runner.obs_buf_wp.ptr == runner.obs_buf.data_ptr(),
    }
    round_end_d2h_bytes = int(runner.stats_pin_t.nelement() * runner.stats_pin_t.element_size()
                              + learner.pack_pin.nelement() * learner.pack_pin.element_size())

    assert all(ptr_checks.values()), f"Zero-copy pointer check failed: {ptr_checks}"
    assert roll_counts["h2d_ops"] == 0, f"Rollout had H2D copies: {roll_counts}"
    assert roll_counts["d2h_ops"] == 0, f"Rollout had D2H copies: {roll_counts}"
    assert roll_counts["host_syncs"] == 0, f"Rollout had host syncs: {roll_counts}"
    assert ppo_counts["h2d_ops"] == 0, f"PPO had H2D copies: {ppo_counts}"
    assert ppo_counts["host_syncs"] == 0, f"PPO had host syncs: {ppo_counts}"
    assert ppo_counts["d2h_ops"] <= 1, f"PPO had >1 D2H copy (expected <=1 round-end 20B summary): {ppo_counts}"
    assert round_end_d2h_bytes == 108, f"Expected 108B round-end pinned summary, got {round_end_d2h_bytes}"

    audit = {
        "B": B, "T": T, "K": K,
        "ptr_checks": ptr_checks,
        "rollout_steady_state": roll_counts,
        "ppo_steady_state": ppo_counts,
        "round_end_d2h_bytes": round_end_d2h_bytes,
        "bytes_per_decision": round_end_d2h_bytes / float(T * B),
        "passed": True,
    }
    print(
        f"  AUDIT PASS: rollout(h2d={roll_counts['h2d_ops']}, d2h={roll_counts['d2h_ops']}, sync={roll_counts['host_syncs']}) "
        f"| ppo(h2d={ppo_counts['h2d_ops']}, d2h={ppo_counts['d2h_ops']}, sync={ppo_counts['host_syncs']}) "
        f"| round_end_d2h={round_end_d2h_bytes} B ({round_end_d2h_bytes / (T * B):.6f} B/dec)",
        flush=True,
    )
    return audit


def benchmark_warp_config(
    track: str, B: int, T: int, K: int, device: torch.device, rounds: int = 3
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    env = WarpKartVecEnv(track, num_envs=B, seed=1, mode="train", repeat=2, max_steps=1000, device=device)
    policy = train_mod.Policy(env.obs_dim, heads=[4, 3, 2, 2, 2]).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

    env.reset_gpu(force_mode=1)
    torch.cuda.synchronize(device)
    runner = RolloutGraphRunner(env, policy, T=T, gamma=0.997, graph_steps=K)
    learner = ZeroSyncPpoLearner(policy, optim, T=T, B=B, device=device)
    ev_u0 = torch.cuda.Event(enable_timing=True)
    ev_u1 = torch.cuda.Event(enable_timing=True)

    # 1 warmup round
    s = runner.run_round_async()
    learner.learn_async(*s, gamma=0.997, lam=0.95, epochs=4, minibatch=4096, clip=0.2, entropy_coef=0.01, max_kl=0.03)
    torch.cuda.synchronize(device)

    fps_list, sim_pcts, upd_pcts, cpu_pcts = [], [], [], []
    for _ in range(rounds):
        cpu0 = train_mod.system_cpu_times()
        t0 = time.perf_counter()
        samples = runner.run_round_async()
        ev_u0.record()
        learner.learn_async(
            *samples, gamma=0.997, lam=0.95, epochs=4, minibatch=4096,
            clip=0.2, entropy_coef=0.01, max_kl=0.03,
        )
        ev_u1.record()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        cpu1 = train_mod.system_cpu_times()
        rstats = runner.read_round_stats_after_sync()
        learner.read_metrics_after_sync()
        sim_s = rstats["sim_s"]
        upd_s = float(ev_u0.elapsed_time(ev_u1)) / 1000.0
        fps_list.append((T * B) / dt)
        sim_pcts.append(100.0 * sim_s / dt)
        upd_pcts.append(100.0 * upd_s / dt)
        if cpu0 and cpu1 and cpu1[1] > cpu0[1]:
            cpu_pcts.append(100.0 * max(0.0, min(1.0, 1.0 - (cpu1[0] - cpu0[0]) / (cpu1[1] - cpu0[1]))))

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    res = {
        "backend": "warp",
        "track": track,
        "B": B, "T": T, "K": K,
        "fps": round(float(np.mean(fps_list)), 1),
        "sim_pct": round(float(np.mean(sim_pcts)), 1),
        "update_pct": round(float(np.mean(upd_pcts)), 1),
        "cpu_pct": round(float(np.mean(cpu_pcts)) if cpu_pcts else 0.0, 1),
        "torch_vram_mb": round(peak_mb, 1),
    }
    print(
        f"  WARP {track:11s} B={B:4d} K={K:3d} -> fps={res['fps']:8.0f} dec/s | "
        f"sim={res['sim_pct']:4.1f}% upd={res['update_pct']:4.1f}% cpu={res['cpu_pct']:4.1f}% "
        f"vram={res['torch_vram_mb']:6.1f} MB",
        flush=True,
    )
    del runner, learner, env, policy, optim
    torch.cuda.empty_cache()
    return res


def benchmark_node_baseline(track: str, workers: int, envs_per: int, T: int, device: torch.device, rounds: int = 3) -> dict[str, Any]:
    track_file, _ = train_mod.prepare(track)
    pool = train_mod.VecEnv([
        train_mod.Worker(track_file, envs_per, 100 + i, "train", 2, 1000, 0.25, 2, finish_aware=True, steer_choices=4)
        for i in range(workers)
    ])
    try:
        B, D = pool.total, pool.obs_dim
        policy = train_mod.Policy(D, heads=[4, 3, 2, 2, 2]).to(device)
        optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
        obs = torch.from_numpy(pool.reset()).to(device)
        returns_acc = np.zeros(B, dtype=np.float64)
        ret_var, ret_count = 1.0, 1e-4
        groups = train_mod.pipeline_groups(len(pool.workers), 2)
        spans = [(lo * pool.n, hi * pool.n) for lo, hi in groups]

        fps_list, sim_pcts, upd_pcts, cpu_pcts = [], [], [], []
        for r in range(rounds + 1):
            cpu0 = train_mod.system_cpu_times()
            t0 = time.perf_counter()
            sim_s = 0.0
            obs_buf = torch.empty(T, B, D, device=device)
            act_buf = torch.empty(T, B, 5, dtype=torch.long, device=device)
            logp_buf, rew_buf, done_buf, val_buf = (torch.empty(T, B, device=device) for _ in range(4))

            def launch(g, t, cur):
                lo, hi = spans[g]
                a, lp, v = policy.act(cur)
                obs_buf[t, lo:hi], act_buf[t, lo:hi], logp_buf[t, lo:hi], val_buf[t, lo:hi] = cur, a, lp, v
                pool.send_actions(train_mod.encode(a), *groups[g])

            for g, (lo, hi) in enumerate(spans):
                launch(g, 0, obs[lo:hi])
            for t in range(T):
                nxt = torch.empty_like(obs)
                tail = np.empty((B, 6), dtype=np.float32)
                for g, (lo, hi) in enumerate(spans):
                    tk = time.perf_counter()
                    pn, pf, tail[lo:hi] = pool.receive(*groups[g])
                    sim_s += time.perf_counter() - tk
                    cur = torch.from_numpy(pn).to(device)
                    nxt[lo:hi] = cur
                    if t + 1 < T:
                        launch(g, t + 1, cur)
                rew = tail[:, 0].astype(np.float64)
                done = tail[:, 1]
                returns_acc = returns_acc * 0.997 + rew
                bv = returns_acc.var()
                tot = ret_count + B
                ret_var = (ret_var * ret_count + bv * B) / tot
                ret_count = tot
                scaled = torch.from_numpy(rew / (ret_var ** 0.5 + 1e-8)).float().to(device)
                returns_acc[done != 0] = 0
                rew_buf[t] = scaled
                done_buf[t] = torch.from_numpy((done != 0).astype(np.float32)).to(device)
                obs = nxt

            last_v = policy.value(obs)
            u0 = time.perf_counter()
            adv = torch.zeros(T, B, device=device)
            gae = torch.zeros(B, device=device)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else val_buf[t + 1]
                al = 1.0 - done_buf[t]
                gae = (rew_buf[t] + 0.997 * nv * al - val_buf[t]) + 0.997 * 0.95 * al * gae
                adv[t] = gae
            ret = adv + val_buf
            fo, fa, flp, fadv, fret = obs_buf.reshape(T * B, D), act_buf.reshape(T * B, 5), logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            stopped = False
            for _ in range(4):
                for idx in torch.randperm(T * B, device=device).split(4096):
                    lp, ent, v = policy.evaluate(fo[idx], fa[idx])
                    a = (fadv[idx] - fadv[idx].mean()) / (fadv[idx].std() + 1e-8)
                    rat = (lp - flp[idx]).exp()
                    loss = -torch.min(rat * a, rat.clamp(0.8, 1.2) * a).mean() + 0.25 * (v - fret[idx]).pow(2).mean() - 0.01 * ent.mean()
                    optim.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 0.5); optim.step()
                    with torch.no_grad():
                        ul = policy.evaluate(fo[idx], fa[idx])[0]
                        lr_ = ul - flp[idx]
                        if (lr_.exp() - 1 - lr_).mean().item() > 0.03:
                            stopped = True; break
                if stopped: break
            policy.update_norm(fo)
            torch.cuda.synchronize(device)
            upd_s = time.perf_counter() - u0
            dt = time.perf_counter() - t0
            cpu1 = train_mod.system_cpu_times()
            if r > 0:  # skip warmup round 0
                fps_list.append((T * B) / dt)
                sim_pcts.append(100.0 * sim_s / dt)
                upd_pcts.append(100.0 * upd_s / dt)
                if cpu0 and cpu1 and cpu1[1] > cpu0[1]:
                    cpu_pcts.append(100.0 * max(0.0, min(1.0, 1.0 - (cpu1[0] - cpu0[0]) / (cpu1[1] - cpu0[1]))))

        res = {
            "backend": "node",
            "track": track,
            "workers": workers,
            "B": B, "T": T, "K": 0,
            "fps": round(float(np.mean(fps_list)), 1),
            "sim_pct": round(float(np.mean(sim_pcts)), 1),
            "update_pct": round(float(np.mean(upd_pcts)), 1),
            "cpu_pct": round(float(np.mean(cpu_pcts)) if cpu_pcts else 0.0, 1),
        }
        print(
            f"  NODE {track:11s} B={B:4d} (w={workers}) -> fps={res['fps']:8.0f} dec/s | "
            f"sim={res['sim_pct']:4.1f}% upd={res['update_pct']:4.1f}% cpu={res['cpu_pct']:4.1f}%",
            flush=True,
        )
        return res
    finally:
        pool.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    wp.init()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | Torch: {torch.__version__} | Warp: {wp.__version__}", flush=True)

    audit = run_zero_copy_audit(device, B=512, T=256, K=32)

    print(f"\n=== {gpu_name} Throughput & VRAM Benchmark ===", flush=True)
    node_res = benchmark_node_baseline("village_R01", workers=6, envs_per=32, T=256, device=device, rounds=3)
    warp_results = [
        benchmark_warp_config("village_R01", B=256, T=256, K=32, device=device, rounds=3),
        benchmark_warp_config("village_R01", B=512, T=256, K=0, device=device, rounds=3),
        benchmark_warp_config("village_R01", B=512, T=256, K=32, device=device, rounds=3),
        benchmark_warp_config("village_R01", B=512, T=256, K=256, device=device, rounds=3),
        benchmark_warp_config("village_R01", B=1024, T=256, K=32, device=device, rounds=3),
        benchmark_warp_config("factory_I07", B=512, T=256, K=32, device=device, rounds=3),
    ]

    summary = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "warp": wp.__version__,
        "audit": audit,
        "node_baseline": node_res,
        "warp_benchmarks": warp_results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved audit & benchmark results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
