import json
import tempfile
import unittest
from pathlib import Path

import torch

from action_space import HEADS
from pro_model import (
    DEFAULT_WINDOW,
    DYN_DIM,
    PRO_OBS_DIM,
    HistoryWindowBuffer,
    ProPolicy,
    build_valid_logit_mask,
    verify_fingering_cooldown,
)


class TestProModel(unittest.TestCase):
    def test_cooldown_action_mask_blocks_repress_only(self):
        obs = torch.zeros((2, PRO_OBS_DIM), dtype=torch.float32)
        # Env 0: UP (k=0) and BOOST (k=5) are released (held=0) and on cooldown (>0)
        obs[0, 89 + 0] = 0.5  # UP cooldown active
        obs[0, 89 + 5] = 0.2  # BOOST cooldown active
        # Env 1: UP is currently HELD (obs[82+0]=1 -> physical invariant repress_cd=0)
        obs[1, 82 + 0] = 1.0
        obs[1, 89 + 0] = 0.0

        mask = build_valid_logit_mask(obs, list(HEADS))
        self.assertEqual(mask.shape, (2, sum(HEADS)))
        # Env 0: accel head starts at offset 4 (steer=0..3, accel=4..6, drift=7..8, boost=9..10, exceed=11..12)
        self.assertTrue(bool(mask[0, 4]))       # accel=0 (coast) allowed
        self.assertFalse(bool(mask[0, 5]))      # accel=1 (UP) blocked by cooldown
        self.assertTrue(bool(mask[0, 6]))       # accel=2 (DOWN) allowed
        self.assertFalse(bool(mask[0, 10]))     # boost=1 blocked by cooldown
        # Env 1: UP already held -> accel=1 allowed
        self.assertTrue(bool(mask[1, 5]))

    def test_history_window_branchless_reset_and_policy_forward(self):
        B = 4
        hist = HistoryWindowBuffer(B, window=DEFAULT_WINDOW, device="cpu")
        obs0 = torch.randn((B, PRO_OBS_DIM))
        win0 = hist.reset_all(obs0)
        self.assertEqual(win0.shape, (B, DEFAULT_WINDOW, DYN_DIM))

        obs1 = torch.randn((B, PRO_OBS_DIM))
        done = torch.tensor([0, 1, 0, 2], dtype=torch.int32)
        win1 = hist.step(obs1, done)
        # Envs 1 & 3 reset: all 16 frames equal obs1's dynamic slice
        self.assertTrue(torch.allclose(win1[1, 0], win1[1, -1]))
        self.assertTrue(torch.allclose(win1[3, 0], win1[3, -1]))
        # Envs 0 & 2 rolled: frame 0 comes from obs0, frame -1 comes from obs1
        self.assertFalse(torch.allclose(win1[0, 0], win1[0, -1]))

        policy = ProPolicy(PRO_OBS_DIM, list(HEADS), window=DEFAULT_WINDOW, actor_dim=128, critic_dim=192)
        act, logp, val = policy.act(obs1, win1, deterministic=False)
        self.assertEqual(act.shape, (B, 5))
        self.assertEqual(logp.shape, (B,))
        self.assertEqual(val.shape, (B, 2))
        logp_e, ent_e, val_e = policy.evaluate(obs1, win1.half(), act)
        self.assertEqual(logp_e.shape, (B,))
        self.assertEqual(ent_e.shape, (B,))
        self.assertEqual(val_e.shape, (B, 2))

    def test_verify_fingering_cooldown_detects_violation(self):
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_bad = Path(td) / "bad.json"
            p_ok.write_text(json.dumps({
                "timing": {"tickMs": 16},
                "ticks": [
                    {"tick": 0, "timeMs": 0, "edges": [{"action": 0, "down": True}]},
                    {"tick": 5, "timeMs": 80, "edges": [{"action": 0, "down": False}]},
                    {"tick": 15, "timeMs": 240, "edges": [{"action": 0, "down": True}]},  # 10 ticks = 160ms >= 150ms
                ],
            }), "utf-8")
            p_bad.write_text(json.dumps({
                "timing": {"tickMs": 16},
                "ticks": [
                    {"tick": 0, "timeMs": 0, "edges": [{"action": 5, "down": True}]},
                    {"tick": 4, "timeMs": 64, "edges": [{"action": 5, "down": False}]},
                    {"tick": 10, "timeMs": 160, "edges": [{"action": 5, "down": True}]},  # 6 ticks = 96ms < 150ms
                ],
            }), "utf-8")
            r_ok = verify_fingering_cooldown(p_ok, min_repress_ms=150)
            r_bad = verify_fingering_cooldown(p_bad, min_repress_ms=150)
            self.assertTrue(r_ok["ok"])
            self.assertEqual(r_ok["minGapMsByAction"][0], 160)
            self.assertFalse(r_bad["ok"])
            self.assertEqual(len(r_bad["violations"]), 1)


if __name__ == "__main__":
    unittest.main()
