"""Unit tests for VRAM zero-copy views, CUDA Graph rollout replay, and Zero-Sync PPO."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import warp as wp

WEBCLONE_DIR = Path(__file__).resolve().parents[2]
if str(WEBCLONE_DIR) not in sys.path:
    sys.path.insert(0, str(WEBCLONE_DIR))
RL_DIR = WEBCLONE_DIR / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from warp_env.ppo_ops import ZeroSyncPpoLearner, compute_gae_gpu
from warp_env.vec_env import RolloutGraphRunner, WarpKartVecEnv


def _make_policy(obs_dim: int = 82, heads=(4, 3, 2, 2, 2), device="cuda:0"):
    import train as train_mod
    return train_mod.Policy(obs_dim, heads=list(heads)).to(device)


class TestZeroCopyGraphAndPpo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        wp.init()
        cls.device = torch.device("cuda:0")
        cls.env = WarpKartVecEnv(
            "village_R01",
            num_envs=64,
            seed=7,
            mode="train",
            repeat=2,
            max_steps=400,
            official_prob=0.25,
            laps=2,
            device=cls.device,
        )

    def test_1_zero_copy_pointers(self) -> None:
        env = self.env
        self.assertEqual(env.obs_wp.ptr, env.obs_t.data_ptr())
        self.assertEqual(env.final_obs_wp.ptr, env.final_obs_t.data_ptr())
        self.assertEqual(env.rew_wp.ptr, env.rew_t.data_ptr())
        self.assertEqual(env.done_wp.ptr, env.done_t.data_ptr())
        self.assertEqual(env.tail_wp.ptr, env.tail_t.data_ptr())
        self.assertEqual(env.act_5h_wp.ptr, env.act_5h_t.data_ptr())

    def test_2_graph_runner_k32_and_k256_rng_progression(self) -> None:
        torch.manual_seed(42)
        policy = _make_policy(device=self.device)
        optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
        learner = ZeroSyncPpoLearner(policy, optim, T=256, B=64, device=self.device)

        for K in (32, 256):
            self.env.reset_gpu(force_mode=1)
            torch.cuda.synchronize()
            runner = RolloutGraphRunner(self.env, policy, T=256, gamma=0.99, graph_steps=K)

            # Verify runner buffer pointers match Warp views
            self.assertEqual(runner.obs_buf_wp.ptr, runner.obs_buf.data_ptr())
            self.assertEqual(runner.act_buf_wp.ptr, runner.act_buf.data_ptr())
            self.assertEqual(runner.rew_buf_wp.ptr, runner.rew_buf.data_ptr())

            # Round 1
            samples1 = runner.run_round_async()
            act1 = samples1[1].clone()
            obs1 = samples1[0].clone()
            learner.learn_async(
                *samples1,
                gamma=0.99, lam=0.95, epochs=2, minibatch=4096,
                clip=0.2, entropy_coef=0.01, max_kl=0.03,
            )
            torch.cuda.synchronize()
            stats1 = runner.read_round_stats_after_sync()
            kl1, vl1, en1, cnt1 = learner.read_metrics_after_sync()

            self.assertTrue(torch.isfinite(obs1).all().item(), f"K={K}: non-finite obs in round 1")
            self.assertTrue(torch.isfinite(samples1[3]).all().item(), f"K={K}: non-finite rew in round 1")
            self.assertEqual(int(runner.t_base_t.item()), 0, f"K={K}: t_base did not wrap cleanly to 0")
            self.assertGreater(stats1["ret_count"], 64 * 250)
            self.assertGreater(cnt1, 0)
            self.assertGreater(en1, 0.0)

            # Round 2 (same captured CUDA Graph, updated weights & fresh RNG)
            samples2 = runner.run_round_async()
            torch.cuda.synchronize()
            act2 = samples2[1].clone()
            stats2 = runner.read_round_stats_after_sync()

            # Actions MUST differ between rounds (proves Philox RNG advances inside graph replay)
            diff_frac = (act1 != act2).float().mean().item()
            self.assertGreater(diff_frac, 0.05, f"K={K}: RNG appears frozen across graph replays (diff_frac={diff_frac})")
            self.assertGreater(stats2["ret_count"], stats1["ret_count"])

            # Verify consecutive K-step chunks inside a single round also have fresh RNG (when K < T)
            if K < 256:
                chunk_diff = (act1[:K] != act1[K:2 * K]).float().mean().item()
                self.assertGreater(chunk_diff, 0.05, f"K={K}: consecutive chunks within round had identical actions")

    def test_3_return_variance_parity_vs_numpy_f64(self) -> None:
        torch.manual_seed(123)
        policy = _make_policy(device=self.device)
        self.env.reset_gpu(force_mode=1)
        torch.cuda.synchronize()

        # Run 32 eager steps manually on GPU & mirror return variance in exact NumPy float64
        B, T = self.env.B, 32
        gamma = 0.99
        runner = RolloutGraphRunner(self.env, policy, T=T, gamma=gamma, graph_steps=0, ret_var=1.0, ret_count=1e-4)

        snap = self.env.snapshot_state()
        torch_rng = torch.cuda.get_rng_state(self.device)

        # Reference step-by-step with exact train.py NumPy float64 logic
        returns_acc_np = np.zeros(B, dtype=np.float64)
        ret_var_np = 1.0
        ret_count_np = 1e-4
        ref_rew_buf = np.zeros((T, B), dtype=np.float32)
        with torch.no_grad():
            for t in range(T):
                act, _, _ = policy.act(self.env.obs_t)
                _, final_obs_t, rew_t, done_t = self.env.step_gpu(act)
                boot = policy.value(final_obs_t).cpu().numpy()
                rew = rew_t.cpu().numpy().astype(np.float64)
                done = done_t.cpu().numpy()
                returns_acc_np = returns_acc_np * gamma + rew
                batch_var = returns_acc_np.var()
                total = ret_count_np + B
                ret_var_np = (ret_var_np * ret_count_np + batch_var * B) / total
                ret_count_np = total
                scaled = (rew / (ret_var_np ** 0.5 + 1e-8)).astype(np.float32)
                scaled[done == 2] += gamma * boot[done == 2]
                returns_acc_np[done != 0] = 0.0
                ref_rew_buf[t] = scaled

        # Restore identical starting state + RNG and run RolloutGraphRunner
        self.env.restore_state(snap)
        torch.cuda.set_rng_state(torch_rng, self.device)
        samples = runner.run_round_async()
        torch.cuda.synchronize()
        stats = runner.read_round_stats_after_sync()

        self.assertAlmostEqual(stats["ret_var"], ret_var_np, places=10)
        self.assertAlmostEqual(stats["ret_count"], ret_count_np, places=6)
        max_rew_diff = float(np.max(np.abs(samples[3].cpu().numpy() - ref_rew_buf)))
        self.assertLess(max_rew_diff, 1e-5, f"Scaled reward mismatch vs train.py float64 ref: {max_rew_diff}")

    def test_4_zero_sync_ppo_parity_vs_pytorch_ref(self) -> None:
        torch.manual_seed(999)
        T, B, D = 32, 64, 82
        policy_ref = _make_policy(device=self.device)
        policy_gpu = copy.deepcopy(policy_ref)
        optim_ref = torch.optim.Adam(policy_ref.parameters(), lr=3e-4, eps=1e-5)
        optim_gpu = torch.optim.Adam(policy_gpu.parameters(), lr=3e-4, eps=1e-5)
        learner = ZeroSyncPpoLearner(policy_gpu, optim_gpu, T=T, B=B, device=self.device)

        # Synthetic rollout batch
        obs_buf = torch.randn(T, B, D, device=self.device)
        act_buf = torch.stack([torch.randint(0, h, (T, B), device=self.device) for h in (4, 3, 2, 2, 2)], dim=-1)
        with torch.no_grad():
            logp_buf, _, val_buf = policy_ref.evaluate(obs_buf.reshape(-1, D), act_buf.reshape(-1, 5))
            logp_buf = logp_buf.reshape(T, B)
            val_buf = val_buf.reshape(T, B)
            last_value = policy_ref.value(obs_buf[-1])
        rew_buf = torch.randn(T, B, device=self.device) * 0.2
        done_buf = (torch.rand(T, B, device=self.device) < 0.05).float()

        # Verify GAE parity first
        adv_ref = torch.zeros(T, B, device=self.device)
        gae = torch.zeros(B, device=self.device)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(T)):
            nv = last_value if t == T - 1 else val_buf[t + 1]
            alive = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * nv * alive - val_buf[t]
            gae = delta + gamma * lam * alive * gae
            adv_ref[t] = gae
        ret_ref = adv_ref + val_buf

        adv_gpu, ret_gpu = compute_gae_gpu(rew_buf, done_buf, val_buf, last_value, gamma, lam)
        torch.cuda.synchronize()
        self.assertLess((adv_gpu - adv_ref).abs().max().item(), 1e-6)
        self.assertLess((ret_gpu - ret_ref).abs().max().item(), 1e-6)

        # Verify PPO update + KL early-stop latch parity with identical randperm seed!
        # Use tight max_kl=0.002 to force early-stop mid-epoch on BOTH implementations.
        max_kl = 0.002
        epochs, minibatch, clip, ent_coef = 3, 512, 0.2, 0.01

        rng_snap = torch.cuda.get_rng_state(self.device)
        # Reference train.py loop
        flat_obs = obs_buf.reshape(T * B, D)
        flat_act = act_buf.reshape(T * B, 5)
        flat_logp = logp_buf.reshape(-1)
        flat_adv = adv_ref.reshape(-1)
        flat_ret = ret_ref.reshape(-1)
        kls_ref, vls_ref, ents_ref = [], [], []
        stopped = False
        for _ in range(epochs):
            for idx in torch.randperm(T * B, device=self.device).split(minibatch):
                logp, entropy, value = policy_ref.evaluate(flat_obs[idx], flat_act[idx])
                a = flat_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - flat_logp[idx]).exp()
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                v_loss = 0.5 * (value - flat_ret[idx]).pow(2).mean()
                loss = pi_loss + 0.5 * v_loss - ent_coef * entropy.mean()
                optim_ref.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_ref.parameters(), 0.5)
                optim_ref.step()
                with torch.no_grad():
                    upd = policy_ref.evaluate(flat_obs[idx], flat_act[idx])[0]
                    lr_ = upd - flat_logp[idx]
                    akl = (lr_.exp() - 1.0 - lr_).mean().item()
                kls_ref.append(akl)
                vls_ref.append(v_loss.item())
                ents_ref.append(entropy.mean().item())
                if max_kl and akl > max_kl:
                    stopped = True
                    break
            if stopped:
                break
        policy_ref.update_norm(flat_obs)

        # Zero-Sync GPU PPO with identical CUDA RNG state
        torch.cuda.set_rng_state(rng_snap, self.device)
        learner.learn_async(
            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value,
            gamma=gamma, lam=lam, epochs=epochs, minibatch=minibatch,
            clip=clip, entropy_coef=ent_coef, max_kl=max_kl,
        )
        torch.cuda.synchronize()
        kl_gpu, vl_gpu, ent_gpu, cnt_gpu = learner.read_metrics_after_sync()

        self.assertEqual(cnt_gpu, len(kls_ref), "KL early-stop minibatch count mismatch!")
        self.assertAlmostEqual(kl_gpu, float(np.mean(kls_ref)), places=5)
        self.assertAlmostEqual(vl_gpu, float(np.mean(vls_ref)), places=5)
        self.assertAlmostEqual(ent_gpu, float(np.mean(ents_ref)), places=5)

        for (n1, p1), (n2, p2) in zip(policy_ref.named_parameters(), policy_gpu.named_parameters()):
            diff = (p1 - p2).abs().max().item()
            self.assertLess(diff, 1e-5, f"Param {n1} diverged by {diff}")

        # Verify Adam optimizer state_dict parity
        for p_r, p_g in zip(policy_ref.parameters(), policy_gpu.parameters()):
            sr = optim_ref.state[p_r]
            sg = optim_gpu.state[p_g]
            self.assertEqual(float(sg["step"].item()), float(sr["step"].item()))
            self.assertLess((sg["exp_avg"] - sr["exp_avg"]).abs().max().item(), 1e-5)
            self.assertLess((sg["exp_avg_sq"] - sr["exp_avg_sq"]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
