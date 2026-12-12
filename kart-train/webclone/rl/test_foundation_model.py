"""Acceptance tests for the consensus KartSim Foundation + LoRA architecture (`foundation_base` & `foundation_xl`).

Verifies every quantitative acceptance criterion agreed between Antigravity and GPT-6.2-Astra (Max):
1. Exact parameter counts for `foundation_base` (18,110,607) and `foundation_xl` (56,643,279), Actor/Critic splits,
   and `foundation_track` / `foundation_full_adapt` LoRA module counts, parameter counts, and FP16 payload bytes.
2. SDPA global key-mask safety (missing BEV/alt_route/obstacles, CLS-only valid forward+backward finiteness,
   exact invariance to arbitrary garbage in invalid slots, and `query_known` preservation of confirmed abysses).
3. `pro137_bridge_v1` lossless round-trip, 84-dim `VehicleTuning` schema parity, and `SingleFrameHistoryBuffer`
   cross-rollout prefix retention, zero cross-episode reset leakage, and `done == 2` transient `final_obs` window.
4. `critic_stem_grad_scale` (`0.0 / 0.10 / 0.25 / 1.0`) forward identity + exact backward stem gradient scaling,
   2-round LoRA warmup Actor SHA-256 freeze under AdamW, and step-0 FP32 PPO `ratio == 1.0`.
5. `PopArt` rescaling output & Adam-moment invariance, step-0 LoRA identity, manifest-driven adapter save/load
   restoring both Actor and original-unit Twin-Gamma `[V_short, V_long]`, and FP32 merged `best.pt` parity.
6. Authoritative closed-loop Node V8 evaluation exporting `.ksv` + fingering `.json` in the same run with
   `>= 160 ms` release-to-repress physical-key cooldown compliance.
"""
from __future__ import annotations

import ast
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
for _p in (HERE, WEBCLONE, WEBCLONE / "farm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import foundation_model as fm
import lora as lora_mod
import model_registry
import pro_model
import race_options


def _make_synthetic_native_obs(batch_size: int = 4, seed: int = 123) -> fm.FoundationObs:
    g = torch.Generator().manual_seed(seed)
    B = batch_size
    bev = torch.randn((B, 2, 32, 24, 13), generator=g)
    bev[:, :, fm.BEV_CH_QUERY_KNOWN, :, :] = 1.0
    bev[:, :, fm.BEV_CH_FACE_VALID, :, :] = 1.0

    foot = torch.randn((B, fm.FOUNDATION_FOOT_DIM), generator=g)
    foot[:, 64:128] = 1.0
    foot[:, 40:47] = 0.0  # all keys cooled down -> unlocked
    foot[:, 152 + fm.BEV_CH_QUERY_KNOWN] = 1.0
    foot[:, 186] = 1.0

    return fm.FoundationObs(
        veh_phys=torch.randn((B, fm.FOUNDATION_VEH_DIM), generator=g).abs() + 0.5,
        veh_present=torch.ones((B,), dtype=torch.bool),
        obs_source=torch.ones((B,), dtype=torch.long),
        bev=bev,
        foot=foot,
        main_route_val=torch.randn((B, 16, 12), generator=g),
        main_route_known=torch.ones((B, 16, 12), dtype=torch.bool),
        main_route_flags=torch.zeros((B, 16, 3)),
        main_route_flags_known=torch.ones((B, 16, 3), dtype=torch.bool),
        main_route_valid=torch.ones((B, 16), dtype=torch.bool),
        alt_route_val=torch.randn((B, 12, 12), generator=g),
        alt_route_known=torch.ones((B, 12, 12), dtype=torch.bool),
        alt_route_flags=torch.zeros((B, 12, 3)),
        alt_route_flags_known=torch.ones((B, 12, 3), dtype=torch.bool),
        alt_route_valid=torch.ones((B, 12), dtype=torch.bool),
        obstacles_val=torch.randn((B, 6, 10), generator=g),
        obstacles_known=torch.ones((B, 6, 10), dtype=torch.bool),
        obstacles_valid=torch.ones((B, 6), dtype=torch.bool),
        history_val=torch.randn((B, 32, 64), generator=g),
        history_known=torch.ones((B, 32, 64), dtype=torch.bool),
        history_valid_frame=torch.ones((B, 32), dtype=torch.bool),
    ).validate_schema()


class FoundationConsensusTests(unittest.TestCase):
    def test_1_exact_parameter_and_lora_preset_counts(self):
        expected_models = {
            "foundation_base": {
                "actor": 12_532_109,
                "critic": 5_578_498,
                "total": 18_110_607,
                "critic_tail": 1_706_498,
                "foundation_track": (34, 502_825, 1_005_650),
                "foundation_full_adapt": (41, 584_745, 1_169_490),
            },
            "foundation_xl": {
                "actor": 25_038_285,
                "critic": 31_604_994,
                "total": 56_643_279,
                "critic_tail": 7_738_370,
                "foundation_track": (45, 826_025, 1_652_050),
                "foundation_full_adapt": (54, 972_457, 1_944_914),
            },
        }
        with torch.device("meta"):
            for arch, exp in expected_models.items():
                policy = model_registry.build_policy(arch)
                actor_n = sum(p.numel() for p in policy.actor.parameters())
                critic_n = sum(p.numel() for p in policy.critic.parameters())
                total_n = sum(p.numel() for p in policy.parameters())
                tail_n = sum(p.numel() for p in lora_mod.foundation_critic_tail_named_parameters(policy).values())

                self.assertEqual(actor_n, exp["actor"], f"{arch} actor param mismatch")
                self.assertEqual(critic_n, exp["critic"], f"{arch} critic param mismatch")
                self.assertEqual(total_n, exp["total"], f"{arch} total param mismatch")
                self.assertEqual(tail_n, exp["critic_tail"], f"{arch} critic tail param mismatch")

                # Actor-only deployment model carries 0 critic parameters
                actor_only = model_registry.build_policy(arch, include_critic=False)
                self.assertIsNone(actor_only.critic)
                self.assertEqual(sum(p.numel() for p in actor_only.parameters()), exp["actor"])

                for scope in ("foundation_track", "foundation_full_adapt"):
                    p_lora = model_registry.build_policy(arch)
                    cfg = lora_mod.LoRAConfig(rank=16, alpha=32.0, scope=scope)
                    info = lora_mod.inject_lora(p_lora, cfg)
                    exp_sites, exp_params, exp_fp16_bytes = exp[scope]
                    self.assertEqual(info["adapted_count"], exp_sites, f"{arch}/{scope} module count")
                    self.assertEqual(info["trainable_params"], exp_params, f"{arch}/{scope} trainable params")
                    self.assertEqual(info["actor_lora_fp16_bytes"], exp_fp16_bytes, f"{arch}/{scope} FP16 bytes")
                    self.assertEqual(info["module_ranks"]["actor.action_head"], 13)

        # Reject applying Foundation LoRA presets to non-Foundation backbones (no silent fallback!)
        mlp = model_registry.build_policy("mlp_82_wide")
        with self.assertRaises(ValueError):
            lora_mod.inject_lora(mlp, lora_mod.LoRAConfig(scope="foundation_track"))

    def test_2_sdpa_mask_safety_cls_only_and_invalid_slot_invariance(self):
        torch.manual_seed(11)
        policy = model_registry.build_policy("foundation_base")
        fobs = _make_synthetic_native_obs(batch_size=3, seed=77)

        # Case A: All BEV, all alt_route, and all obstacles missing (matches pro137_bridge_v1 mask pattern)
        sparse = dataclasses.replace(
            fobs,
            bev_valid=torch.zeros((3, 24), dtype=torch.bool),
            alt_route_valid=torch.zeros((3, 12), dtype=torch.bool),
            obstacles_valid=torch.zeros((3, 6), dtype=torch.bool),
        )
        act = torch.zeros((3, 5), dtype=torch.long)
        lp_a, ent_a, val_a = policy.evaluate(sparse, act)
        self.assertTrue(torch.isfinite(lp_a).all())
        self.assertTrue(torch.isfinite(ent_a).all())
        self.assertTrue(torch.isfinite(val_a).all())
        (lp_a.sum() + val_a.sum()).backward()
        for name, p in policy.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name} under sparse modalities")
        policy.zero_grad(set_to_none=True)

        # Case B: CLS-only valid (every single non-CLS token 1..63 disabled, veh_present=False)
        cls_only = dataclasses.replace(
            fobs,
            veh_present=torch.zeros((3,), dtype=torch.bool),
            bev_valid=torch.zeros((3, 24), dtype=torch.bool),
            foot_valid=torch.zeros((3,), dtype=torch.bool),
            main_route_valid=torch.zeros((3, 16), dtype=torch.bool),
            alt_route_valid=torch.zeros((3, 12), dtype=torch.bool),
            obstacles_valid=torch.zeros((3, 6), dtype=torch.bool),
            history_token_valid=torch.zeros((3, 4), dtype=torch.bool),
            valid_logit_mask=torch.ones((3, 13), dtype=torch.bool),
        )
        lp_cls, ent_cls, val_cls = policy.evaluate(cls_only, act)
        self.assertTrue(torch.isfinite(lp_cls).all())
        self.assertTrue(torch.isfinite(ent_cls).all())
        self.assertTrue(torch.isfinite(val_cls).all())
        (lp_cls.sum() + val_cls.sum()).backward()
        for name, p in policy.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name} under CLS-only")
        policy.zero_grad(set_to_none=True)

        # Case C: Overwriting invalid slots / unknown fields with huge garbage must NOT change logits or values
        policy.eval()
        partial = dataclasses.replace(
            fobs,
            veh_present=torch.tensor([True, False, True]),
            bev_valid=torch.zeros((3, 24), dtype=torch.bool),
            main_route_valid=torch.tensor([[True] * 8 + [False] * 8] * 3),
            alt_route_valid=torch.tensor([[True] * 4 + [False] * 8] * 3),
            obstacles_valid=torch.tensor([[True, True, False, False, False, False]] * 3),
        )
        corrupted = dataclasses.replace(
            partial,
            veh_phys=partial.veh_phys.clone(),
            bev=torch.full_like(partial.bev, 98765.0),
            main_route_val=partial.main_route_val.clone(),
            alt_route_val=partial.alt_route_val.clone(),
            obstacles_val=partial.obstacles_val.clone(),
        )
        corrupted.veh_phys[1] = 1e6
        corrupted.main_route_val[:, 8:, :] = -5e5
        corrupted.alt_route_val[:, 4:, :] = 7e5
        corrupted.obstacles_val[:, 2:, :] = -9e5

        with torch.no_grad():
            logits_1, _, val_1 = policy.forward_actor_and_critic(partial)
            logits_2, _, val_2 = policy.forward_actor_and_critic(corrupted)
        self.assertEqual((logits_1 - logits_2).abs().max().item(), 0.0)
        self.assertEqual((val_1 - val_2).abs().max().item(), 0.0)

        # Case D: Confirmed abyss (`query_known=1, face_valid=0`) remains a VALID BEV patch token
        abyss_bev = torch.zeros((1, 2, 32, 24, 13))
        abyss_bev[:, 0, fm.BEV_CH_QUERY_KNOWN, :, :] = 1.0
        abyss_bev[:, 0, fm.BEV_CH_FACE_VALID, :, :] = 0.0
        abyss_patch_valid = fm.compute_bev_patch_valid(abyss_bev)
        self.assertTrue(bool(abyss_patch_valid.all().item()))

    def test_3_vehicle_84_schema_pro137_bridge_and_single_frame_history(self):
        # The ranking clock controls input timing. It is not a vehicle feature.
        state_py = (WEBCLONE / "warp_env" / "state.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(state_py)
        vt_fields = next(
            [node.target.id for node in cls.body if isinstance(node, ast.AnnAssign)]
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == "VehicleTuning"
        )
        features = fm.VEHICLE_TUNING_84_FIELDS
        self.assertEqual(len(set(features)), 84)
        self.assertNotIn("dual_boost_ranking_clock", features)
        self.assertCountEqual(vt_fields, (*features, "dual_boost_ranking_clock"))
        tuning = dict.fromkeys(vt_fields, 1.0)
        with_clock = fm.extract_veh_phys_84(tuning)
        tuning["dual_boost_ranking_clock"] = 0
        self.assertEqual(with_clock.shape, (84,))
        self.assertTrue(torch.equal(with_clock, fm.extract_veh_phys_84(tuning)))

        # Verify deduplicated fitting on repeated vehicle/pet physics vectors
        norm = fm.VehPhysNormalizer()
        unique_3 = torch.randn(3, 84).abs() + 1.0
        duplicated_batch = torch.cat([unique_3, unique_3[0:1], unique_3[2:3]], dim=0)
        n_unique = norm.fit_deduplicated(duplicated_batch)
        self.assertEqual(n_unique, 3)
        self.assertEqual(len(norm.schema_digest()), 24)
        self.assertTrue(torch.isfinite(norm(duplicated_batch)).all())

        # Verify lossless Pro137 wire round-trip
        torch.manual_seed(75)
        raw137 = torch.randn(9, 137)
        raw_win16 = torch.randn(9, 16, 53)
        bridged = fm.bridge_from_pro137(raw137, raw_win16)
        reconstructed = fm.reconstruct_pro137_from_bridge(bridged)
        self.assertLess((raw137 - reconstructed).abs().max().item(), 1e-6)
        # Right-aligned 16-frame window: left 16 frames have valid_frame=False, right 16 have valid_frame=True
        self.assertFalse(bool(bridged.history_valid_frame[:, :16].any().item()))
        self.assertTrue(bool(bridged.history_valid_frame[:, 16:].all().item()))

        # Verify SingleFrameHistoryBuffer cross-rollout prefix, zero reset leakage, and done==2 final_obs window
        B, T, W = 2, 6, 32
        buf = fm.SingleFrameHistoryBuffer(B, window=W)
        init_obs = torch.full((B, 137), 100.0)
        buf.reset_all(init_obs)

        # Rollout 1: 6 steps without reset -> env 0 reaches age 7
        buf.begin_rollout(T)
        for t in range(T):
            buf.record_step(t)
            step_obs = torch.full((B, 137), float(t + 1))
            done = torch.zeros((B,), dtype=torch.long)
            buf.step(step_obs, done)

        # Rollout 2: env 0 resets at step t=1 (`done=[1, 0]`), env 1 truncates (`done==2`) at step t=3
        buf.begin_rollout(T)
        for t in range(T):
            buf.record_step(t)
            if t == 3:
                final_obs = torch.full((1, 137), 999.0)
                trunc_mask = torch.tensor([False, True])
                f_win, f_valid = buf.build_final_window(final_obs, env_mask=trunc_mask)
                self.assertTrue(torch.allclose(f_win[0, -1, :53], torch.full((53,), 999.0)))
                self.assertEqual(int(f_valid[0].sum().item()), 1 + T + 3 + 1)  # 11 valid frames in env 1
            nxt = torch.full((B, 137), float(200 + t))
            done = torch.tensor([1 if t == 1 else 0, 2 if t == 3 else 0], dtype=torch.long)
            buf.step(nxt, done)

        # Check gathered window for env 0 at step t=2 (immediately after reset at t=1, where obs became 201.0):
        # Must NOT leak any 100.0 or 1..6 values from previous episode, and only frame 31 is valid_frame=True!
        w_after_rst, v_after_rst = buf.gather_windows(torch.tensor([2 * B + 0]))
        self.assertEqual(int(v_after_rst[0].sum().item()), 1)
        self.assertTrue(bool(v_after_rst[0, -1].item()))
        self.assertTrue(torch.allclose(w_after_rst[0, :, :53], torch.full((W, 53), 201.0)))

        # Check gathered window for env 1 at step t=2 (no reset yet -> retains prefix from Rollout 1!)
        w_cont, v_cont = buf.gather_windows(torch.tensor([2 * B + 1]))
        self.assertEqual(int(v_cont[0].sum().item()), 1 + T + 2)  # init + 6 rollout1 + 2 rollout2 = 9 frames
        self.assertAlmostEqual(float(w_cont[0, -1, 0].item()), 201.0, places=5)
        self.assertAlmostEqual(float(w_cont[0, -3, 0].item()), 6.0, places=5)  # preserved from Rollout 1!

    def test_4_stem_grad_valve_warmup_freeze_and_step0_ppo_ratio(self):
        torch.manual_seed(29)
        fobs = _make_synthetic_native_obs(batch_size=4, seed=29)
        base_sd = model_registry.build_policy("foundation_base").state_dict()

        vals_by_scale: dict[float, torch.Tensor] = {}
        stem_grads_by_scale: dict[float, torch.Tensor] = {}

        for scale in (0.0, 0.10, 0.25, 1.0):
            pol = model_registry.build_policy("foundation_base", critic_stem_grad_scale=scale)
            pol.load_state_dict(base_sd, strict=True)
            _, _, values = pol.forward_actor_and_critic(fobs, need_critic=True)
            vals_by_scale[scale] = values.detach().clone()

            # Pure value loss backward -> Actor trunk blocks must have 0 grad; shared stem scales linearly with `scale`
            v_loss = (values.pow(2)).mean()
            v_loss.backward()
            for blk in pol.actor.blocks:
                for p in blk.parameters():
                    self.assertIsNone(p.grad)
            if scale == 0.0:
                self.assertIsNone(pol.actor.foot.weight.grad)
                self.assertIsNone(pol.actor.physics_encoder.last.weight.grad)
            else:
                assert pol.actor.foot.weight.grad is not None
                stem_grads_by_scale[scale] = pol.actor.foot.weight.grad.detach().clone()

        for s in (0.10, 0.25, 1.0):
            self.assertEqual((vals_by_scale[0.0] - vals_by_scale[s]).abs().max().item(), 0.0)
        self.assertLess((stem_grads_by_scale[0.25] - 0.25 * stem_grads_by_scale[1.0]).abs().max().item(), 1e-6)
        self.assertLess((stem_grads_by_scale[0.10] - 0.10 * stem_grads_by_scale[1.0]).abs().max().item(), 1e-6)

        # Verify 2-round LoRA warmup leaves Actor + LoRA weights bit-for-bit identical under AdamW(weight_decay=1e-4)
        pol_lora = model_registry.build_policy("foundation_base")
        pol_lora.load_state_dict(base_sd, strict=True)
        lora_mod.inject_lora(pol_lora, lora_mod.LoRAConfig(scope="foundation_full_adapt"))
        lora_mod.set_foundation_lora_phase(pol_lora, "warmup")
        actor_sha_before = lora_mod.compute_state_dict_sha256(pol_lora.state_dict(), actor_only=True)
        critic_sha_before = lora_mod.compute_state_dict_sha256(pol_lora.critic.state_dict())

        optim = torch.optim.AdamW(pol_lora.build_optimizer_param_groups(lr=5e-4, weight_decay=1e-4))
        targets = torch.tensor([[12.0, 85.0], [-4.0, 30.0], [8.0, 60.0], [15.0, 110.0]])
        for _round in range(2):
            pol_lora.critic.update_popart(targets, optim=optim)
            t_norm = pol_lora.critic.normalize_target(targets)
            with torch.no_grad():
                tok, tv, zv, _ = pol_lora.actor.encode_tokens(fobs, pol_lora.veh_normalizer)
            v_norm = pol_lora.critic.forward_normalized(tok.detach(), tv, zv.detach())
            loss = 0.5 * (v_norm - t_norm).pow(2).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

        actor_sha_after = lora_mod.compute_state_dict_sha256(pol_lora.state_dict(), actor_only=True)
        critic_sha_after = lora_mod.compute_state_dict_sha256(pol_lora.critic.state_dict())
        self.assertEqual(actor_sha_before, actor_sha_after, "Actor/LoRA weights changed during warmup!")
        self.assertNotEqual(critic_sha_before, critic_sha_after, "Critic tail failed to update during warmup!")

        # Verify step-0 FP32 PPO ratio == 1.0 before any optimizer step
        pol_ppo = model_registry.build_policy("foundation_base")
        pol_ppo.eval()
        raw_obs = torch.randn(6, 137)
        buf = fm.SingleFrameHistoryBuffer(6, window=32)
        win0, hv0 = buf.reset_all(raw_obs)
        buf.begin_rollout(1)
        buf.record_step(0)
        act0, old_logp, _ = pol_ppo.act(raw_obs, win0, deterministic=False, history_valid_frame=hv0)
        pol_ppo.train()  # dropout=0 everywhere -> train() and eval() produce identical FP32 logp!
        mb_win, mb_hv = buf.gather_windows(torch.arange(6))
        new_logp, _, _ = pol_ppo.evaluate(raw_obs, mb_win, act0, history_valid_frame=mb_hv)
        ratio = (new_logp - old_logp).exp()
        self.assertLess((ratio - 1.0).abs().max().item(), 1e-6)

    def test_5_popart_invariance_and_lora_manifest_roundtrip_and_merge(self):
        torch.manual_seed(42)
        base_pol = model_registry.build_policy("foundation_base")
        base_pol.eval()
        fobs = _make_synthetic_native_obs(batch_size=5, seed=42)

        # 1. PopArt rescaling preserves original-unit `[V_short, V_long]` AND rescales Adam moments
        optim = torch.optim.AdamW(base_pol.build_optimizer_param_groups(lr=3e-4, weight_decay=1e-4))
        _, _, v_init = base_pol.forward_actor_and_critic(fobs, return_normalized_value=True)
        v_init.sum().backward()
        optim.step()
        optim.zero_grad(set_to_none=True)

        w_exp_avg_before = optim.state[base_pol.critic.head.weight]["exp_avg"].clone()
        w_exp_sq_before = optim.state[base_pol.critic.head.weight]["exp_avg_sq"].clone()
        old_sigma = base_pol.critic.popart_sigma.clone()

        with torch.no_grad():
            _, _, v_orig_before = base_pol.forward_actor_and_critic(fobs, return_normalized_value=False)
        big_targets = torch.tensor([[120.0, -450.0], [240.0, 900.0], [-50.0, 310.0], [80.0, 620.0], [190.0, 1200.0]])
        base_pol.critic.update_popart(big_targets, optim=optim)
        with torch.no_grad():
            _, _, v_orig_after = base_pol.forward_actor_and_critic(fobs, return_normalized_value=False)
        self.assertLess((v_orig_before - v_orig_after).abs().max().item(), 1e-4)

        k = (old_sigma / base_pol.critic.popart_sigma).float().unsqueeze(-1)
        self.assertLess((optim.state[base_pol.critic.head.weight]["exp_avg"] - w_exp_avg_before * k).abs().max().item(), 1e-6)
        self.assertLess((optim.state[base_pol.critic.head.weight]["exp_avg_sq"] - w_exp_sq_before * k.pow(2)).abs().max().item(), 1e-5)

        # 2. Step-0 LoRA exact identity, non-zero adaptation, adapter save/load, and FP32 merge parity
        frozen_base_sd = {k_name: v.clone() for k_name, v in base_pol.state_dict().items()}
        lora_pol = model_registry.build_policy("foundation_base")
        lora_pol.load_state_dict(frozen_base_sd, strict=True)
        cfg = lora_mod.LoRAConfig(rank=16, alpha=32.0, scope="foundation_full_adapt")
        lora_mod.inject_lora(lora_pol, cfg)
        lora_pol.eval()

        # Match the frozen backbone in both runs. On CPU the history projection
        # can round differently for trainable weights even under no_grad().
        base_pol.requires_grad_(False)
        with torch.no_grad():
            log0_b, _, val0_b = base_pol.forward_actor_and_critic(fobs)
            log0_l, _, val0_l = lora_pol.forward_actor_and_critic(fobs)
        self.assertLess((log0_b - log0_l).abs().max().item(), 1e-7)
        self.assertLess((val0_b - val0_l).abs().max().item(), 1e-7)

        # Simulate post-warmup adaptation: perturb LoRA B, last Critic block, value head, and PopArt stats
        lora_mod.set_foundation_lora_phase(lora_pol, "adapt")
        with torch.no_grad():
            for name, p in lora_mod.actor_lora_named_parameters(lora_pol).items():
                if name.endswith(".lora_B"):
                    p.normal_(mean=0.0, std=0.02)
            for p in lora_mod.foundation_critic_tail_named_parameters(lora_pol).values():
                p.add_(torch.randn_like(p) * 0.01)
            lora_pol.critic.update_popart(big_targets * 1.7 + 25.0)

        with torch.no_grad():
            logits_live, _, vals_live = lora_pol.forward_actor_and_critic(fobs)

        # Even if saved while switched back to warmup (`requires_grad=False` on Actor), manifest saves all LoRA tensors!
        lora_mod.set_foundation_lora_phase(lora_pol, "warmup")
        adapter_ckpt = lora_mod.extract_lora_state(
            lora_pol,
            cfg,
            base_meta={"arch": "foundation_base", "base_model": "f_base", "base_sha256": "abc123"},
        )
        self.assertEqual(adapter_ckpt["manifest"]["actor_lora_params"], 584_745)
        self.assertTrue(adapter_ckpt["manifest"]["has_popart"])
        self.assertTrue(adapter_ckpt["manifest"]["has_critic_tail"])

        # Reload onto fresh base model -> restores BOTH Actor logits AND both original-unit Twin-Gamma values!
        reloaded = model_registry.build_policy("foundation_base")
        reloaded.load_state_dict(frozen_base_sd, strict=True)
        lora_mod.inject_lora(reloaded, lora_mod.LoRAConfig.from_dict(adapter_ckpt["config"]))
        lora_mod.load_lora_state(reloaded, adapter_ckpt)
        with torch.no_grad():
            logits_rel, _, vals_rel = reloaded.forward_actor_and_critic(fobs)
        self.assertLess((logits_live - logits_rel).abs().max().item(), 1e-6)
        self.assertLess((vals_live - vals_rel).abs().max().item(), 1e-6)

        # Merge into vanilla `best.pt` state_dict -> matches unmerged LoRA FP32 logits & normalized values within < 1e-5!
        merged_sd = lora_mod.export_merged_state_dict(reloaded)
        plain_merged = model_registry.build_policy("foundation_base")
        plain_merged.load_state_dict(merged_sd, strict=True)
        plain_merged.eval()
        reloaded.eval()
        with torch.no_grad():
            logits_l_n, _, vnorm_live = reloaded.forward_actor_and_critic(fobs, return_normalized_value=True)
            logits_m, _, vnorm_m = plain_merged.forward_actor_and_critic(fobs, return_normalized_value=True)
            _, _, vals_m = plain_merged.forward_actor_and_critic(fobs, return_normalized_value=False)
        self.assertLess((logits_l_n - logits_m).abs().max().item(), 1e-5)
        self.assertLess((vnorm_live - vnorm_m).abs().max().item(), 1e-6)
        scale_denom = torch.maximum(
            vals_live.abs(),
            plain_merged.critic.popart_sigma.to(device=vals_live.device, dtype=torch.float32).unsqueeze(0),
        ).clamp_min(1.0)
        rel_val_err = ((vals_live - vals_m).abs() / scale_denom).max().item()
        self.assertLess(rel_val_err, 1e-6)

        # Actor-only reader loads merged_sd without Critic and matches deterministic actions & logps
        actor_reader = model_registry.build_policy("foundation_base", include_critic=False)
        actor_reader.load_actor_only(merged_sd)
        with torch.no_grad():
            a_full, lp_full, _ = plain_merged.act(fobs, deterministic=True)
            a_only, lp_only = actor_reader.predict_actor(fobs, deterministic=True)
        self.assertTrue(torch.equal(a_full, a_only))
        self.assertLess((lp_full - lp_only).abs().max().item(), 1e-6)

    def test_foundation_track_action_head_receives_gradients_under_autocast(self):
        policy = model_registry.build_policy("foundation_base")
        lora_mod.inject_lora(policy, lora_mod.LoRAConfig(rank=16, alpha=32.0, scope="foundation_track"))
        head = policy.actor.action_head
        self.assertIsInstance(head, lora_mod.LoRALinear)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, _, _ = policy.forward_actor_and_critic(_make_synthetic_native_obs(batch_size=1))
        self.assertEqual(logits.dtype, torch.float32)
        logits.sum().backward()
        self.assertIsNone(head.base.weight.grad)
        self.assertIsNotNone(head.lora_B.grad)
        self.assertTrue(torch.isfinite(head.lora_B.grad).all())
        self.assertGreater(head.lora_B.grad.abs().sum().item(), 0.0)

    def test_6_authoritative_node_closed_loop_ksv_and_fingering_cooldown_export(self):
        import os
        import train as base_train

        torch.manual_seed(99)
        base_pol = model_registry.build_policy("foundation_base")
        lora_mod.inject_lora(base_pol, lora_mod.LoRAConfig(scope="foundation_track"))
        with torch.no_grad():
            # Encourage rapid key toggling so cooldown masking is actively exercised in Node V8 closed-loop feedback
            for name, p in lora_mod.actor_lora_named_parameters(base_pol).items():
                if name.endswith(".lora_B"):
                    p.normal_(mean=0.0, std=0.25)
        merged_sd = lora_mod.export_merged_state_dict(base_pol)

        # Load into actor-only deployment policy (`Critic` completely omitted)
        deploy_actor = model_registry.build_policy("foundation_base", include_critic=False)
        deploy_actor.load_actor_only(merged_sd)
        deploy_actor.eval()

        with tempfile.TemporaryDirectory(prefix="kart-foundation-eval-") as td:
            tdir = Path(td)
            ksv_path = tdir / "eval_run.ksv"
            traj_path = tdir / "eval_fingering.json"
            track_file, _ = base_train.prepare("village_R01")
            look_ksv = base_train.CLIENT / "result_r01.ksv"
            race_setting = race_options.normalize(
                race_options.DEFAULT_MODE,
                race_options.DEFAULT_VERSION,
                race_options.DEFAULT_TIER,
                "",
                0,
            )
            env_vars = {
                **os.environ,
                "KART_PRO_OBS": "1",
                "KART_MIN_REPRESS_TICKS": "10",
                "KART_DUAL_BOOST": "keys",
                "KART_KSV": str(ksv_path.resolve()),
                "KART_KSV_LOOK": str(look_ksv.resolve()),
                "KART_KSV_NAME": "FND",
                "KART_KSV_KART": "0",
                "KART_KSV_PARTIAL": "1",
                "KART_TRAJECTORY": str(traj_path.resolve()),
                "KART_TRAJECTORY_PARTIAL": "1",
            }
            worker = base_train.Worker(
                track_file,
                1,
                123,
                "eval",
                1,    # repeat=1 (16 ms per decision) -> tests strict >= 160 ms (10 ticks) physical-key cooldown!
                90,   # max_steps (90 ticks = 1.44s closed-loop feedback)
                1.0,
                1,
                kart=0,
                env=env_vars,
                steer_choices=4,
                finish_aware=True,
                race=race_setting,
            )
            env = base_train.VecEnv([worker])
            try:
                raw_obs = env.reset()
                obs_t = torch.from_numpy(raw_obs)
                f_hist = fm.SingleFrameHistoryBuffer(1, window=32)
                win_t, hvalid_t = f_hist.reset_all(obs_t)
                while True:
                    action, _ = deploy_actor.predict_actor(
                        obs_t,
                        win_t,
                        deterministic=False,
                        history_valid_frame=hvalid_t,
                    )
                    nxt_np, _, tail = env.step(base_train.encode_actions(action.numpy()))
                    if tail[0, 1] != 0:
                        break
                    obs_t = torch.from_numpy(nxt_np)
                    win_t, hvalid_t = f_hist.step(obs_t)
            finally:
                env.close()

            self.assertTrue(ksv_path.is_file() and ksv_path.stat().st_size > 128, "Authoritative .ksv not exported")
            self.assertTrue(traj_path.is_file() and traj_path.stat().st_size > 128, "Fingering .json not exported")
            audit = pro_model.verify_fingering_cooldown(traj_path, min_repress_ms=160)
            self.assertTrue(audit["ok"], f"Cooldown violations found: {audit['violations']}")

    def test_7_native_9464_pack_unpack_and_warp_vs_node_sensor_parity(self):
        import os
        import numpy as np
        import train as base_train

        # Part A: Lossless pack <-> unpack round-trip on structured `FoundationObs`
        g = torch.Generator().manual_seed(2026)
        B = 3
        bev = torch.zeros((B, 2, 32, 24, 13), dtype=torch.float32)
        bev[:, :, 0:12, :, :] = torch.randn((B, 2, 12, 24, 13), generator=g) * 0.5
        # Mix valid road triangles and confirmed abyss cells (`query_known=1, face_valid=0`)
        hit_mask = torch.rand((B, 2, 24, 13), generator=g) > 0.25
        surf_idx = torch.randint(0, 8, (B, 2, 24, 13), generator=g)
        cmd_idx = torch.randint(0, 6, (B, 2, 24, 13), generator=g)
        for s_i in range(8):
            bev[:, :, 12 + s_i, :, :] = ((surf_idx == s_i) & hit_mask).float()
        for c_i in range(6):
            bev[:, :, 20 + c_i, :, :] = ((cmd_idx == c_i) & hit_mask).float()
        bev[:, :, fm.BEV_CH_RAIL_PRESENT, :, :] = ((torch.rand((B, 2, 24, 13), generator=g) > 0.7) & hit_mask).float()
        bev[:, :, fm.BEV_CH_QUERY_KNOWN, :, :] = 1.0
        bev[:, :, fm.BEV_CH_FACE_VALID, :, :] = hit_mask.float()
        bev[:, :, fm.BEV_CH_CLEARANCE_BLOCKED, :, :] = ((torch.rand((B, 2, 24, 13), generator=g) > 0.8) & hit_mask).float()
        bev[:, :, fm.BEV_CH_REACH_KNOWN, :, :] = (hit_mask | (torch.arange(2).view(1, 2, 1, 1) == 1)).float()
        bev[:, :, fm.BEV_CH_REACH_SCORE, :, :] = torch.rand((B, 2, 24, 13), generator=g) * hit_mask.float()
        bev[:, :, 0:12, :, :] *= hit_mask.unsqueeze(2).float()

        foot = torch.zeros((B, fm.FOUNDATION_FOOT_DIM), dtype=torch.float32)
        foot[:, 0:64] = torch.randn((B, 64), generator=g)
        foot[:, 33:47] = 0.0
        foot[:, 64:128] = 1.0
        foot[:, 128:152] = torch.rand((B, 24), generator=g)
        foot[:, 152 + fm.BEV_CH_QUERY_KNOWN] = 1.0
        foot[:, 152 + 12] = 1.0
        foot[:, 152 + 20] = 1.0
        foot[:, 152 + fm.BEV_CH_FACE_VALID] = 1.0
        foot[:, 152 + fm.BEV_CH_REACH_KNOWN] = 1.0
        foot[:, 152 + fm.BEV_CH_REACH_SCORE] = 1.0
        foot[:, 184:186] = torch.tensor([[0.45, -0.12], [0.0, 0.0], [1.10, 0.25]])
        foot[:, 186] = torch.tensor([1.0, 0.0, 1.0])

        obs_valid = torch.tensor([[True, True, False, False, False, False], [False] * 6, [True, False, False, False, False, False]])
        obs_known = torch.zeros((B, 6, 10), dtype=torch.bool)
        obs_known[:, :, 0:3] = obs_valid.unsqueeze(-1)
        obs_known[:, :, 6:10] = obs_valid.unsqueeze(-1)
        # Slot 0 has vel_known=True, Slot 1 has vel_known=False (tick-0 obstacle!)
        obs_known[0, 0, 3:6] = True
        obs_known[2, 0, 3:6] = True
        obs_val = torch.randn((B, 6, 10), generator=g) * obs_known.float()

        alt_valid = torch.tensor([[True] * 8 + [False] * 4, [False] * 12, [True] * 12])
        fobs_orig = fm.FoundationObs(
            veh_phys=torch.rand((B, 84), generator=g) + 0.1,
            veh_present=torch.ones((B,), dtype=torch.bool),
            obs_source=torch.ones((B,), dtype=torch.long),
            bev=bev,
            foot=foot,
            main_route_val=torch.randn((B, 16, 12), generator=g),
            main_route_known=torch.ones((B, 16, 12), dtype=torch.bool),
            main_route_flags=(torch.rand((B, 16, 3), generator=g) > 0.5).float(),
            main_route_flags_known=torch.ones((B, 16, 3), dtype=torch.bool),
            main_route_valid=torch.ones((B, 16), dtype=torch.bool),
            alt_route_val=torch.randn((B, 12, 12), generator=g) * alt_valid.unsqueeze(-1).float(),
            alt_route_known=alt_valid.unsqueeze(-1).expand(B, 12, 12).clone(),
            alt_route_flags=((torch.rand((B, 12, 3), generator=g) > 0.5) & alt_valid.unsqueeze(-1)).float(),
            alt_route_flags_known=alt_valid.unsqueeze(-1).expand(B, 12, 3).clone(),
            alt_route_valid=alt_valid,
            obstacles_val=obs_val,
            obstacles_known=obs_known,
            obstacles_valid=obs_valid,
            history_val=foot[:, 0:64].unsqueeze(1).expand(B, 32, 64).clone(),
            history_known=torch.ones((B, 32, 64), dtype=torch.bool),
            history_valid_frame=torch.tensor([[False] * 31 + [True]] * B),
        ).validate_schema()

        wire_1 = fm.pack_native_foundation_obs(fobs_orig)
        self.assertEqual(wire_1.shape, (B, fm.FOUNDATION_NATIVE_OBS_DIM))
        unpacked_1 = fm.unpack_native_foundation_obs(wire_1)
        wire_2 = fm.pack_native_foundation_obs(unpacked_1)
        self.assertLess((wire_1 - wire_2).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(unpacked_1.bev_valid, fm.compute_bev_patch_valid(fobs_orig.bev)))
        self.assertTrue(torch.equal(unpacked_1.obstacles_known, fobs_orig.obstacles_known))
        self.assertTrue(torch.allclose(unpacked_1.bev, fobs_orig.bev, atol=1e-6))

        # Verify SingleFrameHistoryBuffer records all 64 native dynamic channels from 9464-dim wire packets
        hbuf9464 = fm.SingleFrameHistoryBuffer(B, window=32)
        w9464, hv9464 = hbuf9464.reset_all(wire_1)
        self.assertEqual(w9464.shape, (B, 32, 64))
        self.assertTrue(torch.allclose(w9464[:, -1, :], wire_1[:, :64]))
        self.assertTrue(bool(hv9464[:, -1].all().item()))

        # Part B: Live Warp (`strict`) vs Node V8 Native 9464-Dim Sensor Parity
        if not torch.cuda.is_available():
            return
        from warp_env.foundation_sensors import extract_veh_phys_84_np
        from warp_env.vec_env import WarpKartVecEnv

        action_script = [1, 1, 19, 19, 10, 10, 2, 2, 0, 1, 19, 1, 1, 11, 1]  # encoded action IDs (accel, boost, drift+steer)
        parity_cases = [
            ("village_R01", 1442, 1),   # Fork / shortcut track + custom kart 1442 + flying pet 1
            ("mine_R01", 0, 0),         # Multi-deck overpass + rails + road commands
            ("factory_I07", 0, 0),      # Dynamic PRS moving obstacles
        ]

        for track_id, kart_id, pet_id in parity_cases:
            track_file, about = base_train.prepare(track_id)
            laps = int(about.get("laps") or 2)
            race_setting = race_options.normalize(
                race_options.DEFAULT_MODE,
                race_options.DEFAULT_VERSION,
                race_options.DEFAULT_TIER,
                "",
                pet_id,
            )
            env_vars = {
                **os.environ,
                "KART_FOUNDATION_OBS": "1",
                "KART_PRO_OBS": "1",
                "KART_MIN_REPRESS_TICKS": "10",
                "KART_DUAL_BOOST": "keys",
            }
            worker = base_train.Worker(
                track_file,
                1,
                777,
                "eval",
                2,
                300,
                1.0,
                laps,
                kart=kart_id,
                env=env_vars,
                steer_choices=4,
                finish_aware=True,
                race=race_setting,
            )
            node_env = base_train.VecEnv([worker])
            warp_env = WarpKartVecEnv(
                str(base_train.CLIENT / track_file),
                1,
                seed=777,
                mode="eval",
                repeat=2,
                max_steps=300,
                official_prob=1.0,
                laps=laps,
                kart=kart_id,
                flying_pet=pet_id,
                finish_aware=True,
                finish_drift_guard=False,
                race_booster=bool(race_options.booster(race_setting[0])),
                race_speed=int(race_options.speed(*race_setting)),
                race_version=str(race_setting[1]),
                dual_boost="keys",
                min_repress_ticks=10,
                pro_obs=True,
                foundation_obs=True,
                parity="strict",
                device="cuda:0",
            )
            try:
                # Verify 84-dim `VehicleTuning` exact match across foundation_model.py, foundation_sensors.py, and Node TS
                py_v84 = fm.extract_veh_phys_84(warp_env.sim.tuning).numpy()
                wp_v84 = extract_veh_phys_84_np(warp_env.sim.tuning)
                self.assertLess(float(np.max(np.abs(py_v84 - wp_v84))), 1e-7)

                n_obs = node_env.reset()
                w_obs = warp_env.reset()
                self.assertEqual(n_obs.shape, (1, fm.FOUNDATION_NATIVE_OBS_DIM))
                self.assertEqual(w_obs.shape, (1, fm.FOUNDATION_NATIVE_OBS_DIM))

                for step_i in range(len(action_script) + 1):
                    diff = np.abs(n_obs[0] - w_obs[0])
                    dyn_tol = 2e-5 if step_i == 0 else 2e-3
                    geom_tol = 2e-5 if step_i == 0 else 1e-4
                    bev_tol = 2e-5 if step_i == 0 else 1e-3
                    self.assertLess(
                        float(np.max(diff[0:64])), dyn_tol,
                        f"{track_id} step={step_i} dyn[64] mismatch max={np.max(diff[0:64])}",
                    )
                    self.assertLess(
                        float(np.max(diff[64:88])), geom_tol,
                        f"{track_id} step={step_i} lidar+finish mismatch max={np.max(diff[64:88])}",
                    )
                    self.assertLess(
                        float(np.max(diff[88:120])), geom_tol,
                        f"{track_id} step={step_i} wheel_surf[32] mismatch max={np.max(diff[88:120])}",
                    )
                    self.assertLess(
                        float(np.max(diff[120:123])), geom_tol,
                        f"{track_id} step={step_i} fork_ctx[3] mismatch max={np.max(diff[120:123])}",
                    )
                    self.assertLess(
                        float(np.max(diff[123:208])), 1e-6,
                        f"{track_id} step={step_i} veh_phys[84] mismatch max={np.max(diff[123:208])}",
                    )
                    self.assertLess(
                        float(np.max(diff[208:656])), geom_tol,
                        f"{track_id} step={step_i} main+alt route gates mismatch max={np.max(diff[208:656])}",
                    )
                    self.assertLess(
                        float(np.max(diff[656:728])), 1e-3,
                        f"{track_id} step={step_i} obstacles[72] mismatch max={np.max(diff[656:728])}",
                    )
                    self.assertLess(
                        float(np.max(diff[728:9464])), bev_tol,
                        f"{track_id} step={step_i} BEV[8736] mismatch max={np.max(diff[728:9464])}",
                    )
                    if step_i < len(action_script):
                        act_arr = np.array([action_script[step_i]], dtype=np.uint8)
                        n_obs, _, _ = node_env.step(act_arr)
                        w_obs, _, _ = warp_env.step(act_arr)
            finally:
                node_env.close()
                warp_env.close()

        # Also verify live moving-obstacle slots at official start on `pirate_R01` (3 active animators within 120 m)
        pir_file, pir_about = base_train.prepare("pirate_R01")
        pir_laps = int(pir_about.get("laps") or 2)
        pir_rs = race_options.normalize(
            race_options.DEFAULT_MODE, race_options.DEFAULT_VERSION, race_options.DEFAULT_TIER, "", 0,
        )
        pir_ev = {
            **os.environ,
            "KART_FOUNDATION_OBS": "1",
            "KART_PRO_OBS": "1",
            "KART_MIN_REPRESS_TICKS": "10",
            "KART_DUAL_BOOST": "keys",
        }
        pir_node = base_train.VecEnv([
            base_train.Worker(
                pir_file, 1, 777, "eval", 2, 100, 1.0, pir_laps,
                kart=0, env=pir_ev, steer_choices=4, finish_aware=True, race=pir_rs,
            )
        ])
        pir_warp = WarpKartVecEnv(
            str(base_train.CLIENT / pir_file), 1, seed=777, mode="eval", repeat=2, max_steps=100,
            official_prob=1.0, laps=pir_laps, kart=0, dual_boost="keys", min_repress_ticks=10,
            pro_obs=True, foundation_obs=True, parity="strict", device="cuda:0",
        )
        try:
            pn = pir_node.reset()[0, 656:728].reshape(6, 12)
            pw = pir_warp.reset()[0, 656:728].reshape(6, 12)
            self.assertEqual(pn[:, 11].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.assertEqual(pw[:, 11].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.assertEqual(pn[:3, 10].tolist(), [1.0, 1.0, 1.0])
            self.assertEqual(pw[:3, 10].tolist(), [1.0, 1.0, 1.0])
            self.assertLess(float(np.max(np.abs(pn[:3, 9] - pw[:3, 9]))), 1e-6)    # exact age_s == 0.128s
            self.assertLess(float(np.max(np.abs(pn[:3, 6:9] - pw[:3, 6:9]))), 2e-3)  # half-extents match
        finally:
            pir_node.close()
            pir_warp.close()

        # Part C: `mine_R01` Section 24 Multi-Deck Overpass Test (Layer 0 must stay on lower ~128.9m deck, never bleed onto +7.8m upper deck)
        mine_file, _ = base_train.prepare("mine_R01")
        mine_sec24 = WarpKartVecEnv(
            str(base_train.CLIENT / mine_file),
            4,
            seed=42,
            mode="train",
            repeat=2,
            official_prob=0.0,
            start_section=24,
            foundation_obs=True,
            parity="strict",
            device="cuda:0",
        )
        try:
            obs24 = torch.from_numpy(mine_sec24.reset(force_mode=3))
            fobs24 = fm.unpack_native_foundation_obs(obs24)
            # Rows 1..4 (x_fwd = -1.5..+6.0m), center columns 5..7 on Layer 0:
            near_valid = fobs24.bev[:, 0, fm.BEV_CH_FACE_VALID, 1:5, 5:8]
            near_rel_y_m = fobs24.bev[:, 0, 0, 1:5, 5:8] * 10.0
            self.assertGreater(float(near_valid.mean().item()), 0.8)
            valid_heights = near_rel_y_m[near_valid > 0.5]
            self.assertLess(
                float(valid_heights.max().item()), 3.5,
                f"Overpass bleed detected on mine_R01 sec 24! max rel_y={valid_heights.max().item():.2f}m",
            )
        finally:
            mine_sec24.close()

        # Part D: `factory_I07` Practice Start Near Moving Obstacle (sec 45) -> tick-0 `vel_known == 0`, then transitions to `1`
        fac_file, _ = base_train.prepare("factory_I07")
        fac_sec45 = WarpKartVecEnv(
            str(base_train.CLIENT / fac_file),
            2,
            seed=19,
            mode="train",
            repeat=2,
            official_prob=0.0,
            start_section=45,
            foundation_obs=True,
            parity="strict",
            device="cuda:0",
        )
        try:
            obs_t0 = torch.from_numpy(fac_sec45.reset(force_mode=3))
            fobs_t0 = fm.unpack_native_foundation_obs(obs_t0)
            self.assertTrue(bool(fobs_t0.obstacles_valid.any().item()), "Expected nearby moving obstacle at factory_I07 sec 45")
            # At practice reset tick 0 (`obs_has_prev == 0`), velocity channels 3..5 must be marked UNKNOWN (`False`)
            self.assertFalse(bool(fobs_t0.obstacles_known[:, :, 3:6].any().item()))
            # Advance 25 decisions (> 333ms so even throttled animators complete >= 2 updates) -> `vel_known` becomes True!
            for _ in range(25):
                obs_tk_np, _, _ = fac_sec45.step(np.array([1, 1], dtype=np.uint8))
            fobs_tk = fm.unpack_native_foundation_obs(torch.from_numpy(obs_tk_np))
            if bool(fobs_tk.obstacles_valid.any().item()):
                v_slots = fobs_tk.obstacles_valid
                self.assertTrue(bool(fobs_tk.obstacles_known[:, :, 3][v_slots].any().item()))
        finally:
            fac_sec45.close()

    def test_8_native_foundation_end_to_end_unified_train_and_node_ksv_eval(self):
        import subprocess

        with tempfile.TemporaryDirectory(prefix="kart-fnd-native-e2e-") as td:
            tdir = Path(td)
            models_dir = tdir / "models"
            ksv_out = tdir / "native_eval.ksv"
            traj_out = tdir / "native_fingering.json"
            backend = "warp" if torch.cuda.is_available() else "node"

            train_cmd = [
                sys.executable,
                str(HERE / "train_unified.py"),
                "--train-mode", "base",
                "--arch", "foundation_base",
                "--obs-mode", "native",
                "--name", "fnd-native-smoke",
                "--tracks", "village_R01",
                "--karts", "0,1442",
                "--pets", "0,1",
                "--max-active-slots", "2",
                "--workers", "1",
                "--envs", "4",
                "--rollout", "8",
                "--epochs", "1",
                "--minibatch", "16",
                "--max-rounds", "1",
                "--eval-every", "100",
                "--env-backend", backend,
                "--models-dir", str(models_dir),
            ]
            res_train = subprocess.run(train_cmd, cwd=HERE, capture_output=True, text=True)
            self.assertEqual(
                res_train.returncode, 0,
                f"Native foundation train_unified failed:\nSTDOUT:\n{res_train.stdout}\nSTDERR:\n{res_train.stderr}",
            )
            self.assertIn("obsDim=9464", res_train.stdout)

            ckpt_path = models_dir / "fnd-native-smoke" / "last.pt"
            self.assertTrue(ckpt_path.is_file())
            info = model_registry.inspect_checkpoint(ckpt_path)
            self.assertEqual(info["obsDim"], fm.FOUNDATION_NATIVE_OBS_DIM)
            self.assertEqual(info["obsSchema"], fm.OBS_SCHEMA_NATIVE)
            ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertTrue(bool(ckpt_raw["policy"]["veh_normalizer.fitted"].item()))

            race_cmd = [
                sys.executable,
                str(HERE / "train_unified.py"),
                "--race",
                "--init", str(ckpt_path),
                "--map", "village_R01",
                "--kart", "1442",
                "--flying-pet", "1",
                "--laps", "1",
                "--ksv", str(ksv_out),
                "--trajectory", str(traj_out),
                "--models-dir", str(models_dir),
            ]
            # Allow partial ksv/traj export if random 1-round weights truncate at 300s or wall-stall early
            race_env = {**dict(__import__("os").environ), "KART_KSV_PARTIAL": "1", "KART_TRAJECTORY_PARTIAL": "1"}
            res_race = subprocess.run(race_cmd, cwd=HERE, env=race_env, capture_output=True, text=True)
            self.assertEqual(
                res_race.returncode, 0,
                f"Native foundation --race failed:\nSTDOUT:\n{res_race.stdout}\nSTDERR:\n{res_race.stderr}",
            )
            self.assertIn("RESULT map=village_R01", res_race.stdout)
            self.assertTrue(ksv_out.is_file() and ksv_out.stat().st_size > 128)
            self.assertTrue(traj_out.is_file() and traj_out.stat().st_size > 128)
            audit = pro_model.verify_fingering_cooldown(traj_out, min_repress_ms=160)
            self.assertTrue(audit["ok"], f"Cooldown violations in native foundation --race: {audit['violations']}")


if __name__ == "__main__":
    unittest.main()
