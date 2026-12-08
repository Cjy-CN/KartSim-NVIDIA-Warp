"""Tests for models/ + nested loras/ + output/ storage, multi-backbone LoRA, cohort builder, panel 3-mode APIs, and CLI."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
for _p in (HERE, WEBCLONE, WEBCLONE / "farm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cohort_builder
import farm
import kart_cli
import lora as lora_mod
import model_import
import model_registry
import model_store
import newmap
import panel


class ModelStoreAndLoraTests(unittest.TestCase):
    def test_models_directory_and_nested_lora_output_layout(self):
        with tempfile.TemporaryDirectory(prefix="kart-models-") as td:
            mroot = Path(td)
            # Single / Base model lives in models/<name>/ with outputs under models/<name>/output/
            bdir = model_store.resolve_model_dir("pro_base", {"train_mode": "base", "arch": "pro_137"}, models_dir=mroot, create=True)
            bout = model_store.output_dir("pro_base", {"train_mode": "base", "arch": "pro_137"}, models_dir=mroot, create=True)
            self.assertEqual(bdir, mroot / "pro_base")
            self.assertEqual(bout, mroot / "pro_base" / "output")

            model_store.store_upload("pro_base", {"train_mode": "base", "arch": "pro_137"}, "best.pt", b"BASE_PT", models_dir=mroot)
            model_store.store_upload("pro_base", {"train_mode": "base", "arch": "pro_137"}, "log.txt", b"RACE round=1", models_dir=mroot)
            self.assertTrue((mroot / "pro_base" / "best.pt").is_file())
            self.assertTrue((mroot / "pro_base" / "output" / "log.txt").is_file())
            self.assertTrue((mroot / "pro_base" / "manifest.json").is_file())

            # LoRA nests directly under models/<base>/loras/<lora>/ with outputs under output/
            lmeta = {"train_mode": "lora", "base_model": "pro_base", "arch": "pro_137", "lora_rank": 16}
            ldir = model_store.resolve_model_dir("r01_pet1", lmeta, models_dir=mroot, create=True)
            lout = model_store.output_dir("r01_pet1", lmeta, models_dir=mroot, create=True)
            self.assertEqual(ldir, mroot / "pro_base" / "loras" / "r01_pet1")
            self.assertEqual(lout, mroot / "pro_base" / "loras" / "r01_pet1" / "output")

            model_store.store_upload("r01_pet1", lmeta, "best_lora.pt", b"LORA_PT", models_dir=mroot)
            model_store.store_upload("r01_pet1", lmeta, "best.pt", b"MERGED_PT", models_dir=mroot)
            model_store.store_upload("r01_pet1", lmeta, "progress.csv", b"round,hours\n1,0.1\n", models_dir=mroot)

            # Resolving without job metadata finds nested LoRA automatically
            self.assertEqual(model_store.resolve_model_dir("r01_pet1", models_dir=mroot), ldir)
            self.assertEqual(model_store.weight_path("r01_pet1", "best_lora.pt", models_dir=mroot), ldir / "best_lora.pt")
            self.assertEqual(model_store.output_path("r01_pet1", "progress.csv", models_dir=mroot), lout / "progress.csv")

            bases = model_store.list_base_models(models_dir=mroot)
            self.assertEqual(len(bases), 1)
            self.assertEqual(bases[0]["name"], "pro_base")
            self.assertEqual(bases[0]["lorasCount"], 1)
            self.assertEqual(bases[0]["loras"][0]["name"], "r01_pet1")
            self.assertTrue(bases[0]["loras"][0]["hasBestLora"])
            self.assertTrue(bases[0]["loras"][0]["hasBest"])

    def test_lora_identity_freeze_and_merge_parity_across_multiple_backbones(self):
        torch.manual_seed(7)
        for arch in ("mlp_82_wide", "pro_137"):
            spec = model_registry.get_backbone(arch)
            base_model = model_registry.build_policy(arch)
            base_model.eval()
            base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

            lora_model = model_registry.build_policy(arch)
            lora_model.load_state_dict(base_sd, strict=True)
            cfg = lora_mod.LoRAConfig(rank=8, alpha=16.0, scope="all", train_norms=False, train_head_bias=False)
            info = lora_mod.inject_lora(lora_model, cfg)
            self.assertGreater(info["adapted_count"], 0)
            self.assertLess(info["trainable_params"], info["total_params"])

            obs = torch.randn(4, spec.obs_dim)
            win = torch.randn(4, 16, 53) if spec.uses_window else None

            # 1. Step-0 exact identity (B initialized to 0 -> LoRA matches base identically)
            lora_model.eval()
            with torch.no_grad():
                if spec.uses_window:
                    a0, lp0, v0 = base_model.act(obs, win, deterministic=True)
                    a1, lp1, v1 = lora_model.act(obs, win, deterministic=True)
                else:
                    a0, lp0, v0 = base_model.act(obs, deterministic=True)
                    a1, lp1, v1 = lora_model.act(obs, deterministic=True)
            self.assertTrue(torch.equal(a0, a1))
            self.assertLess((lp0 - lp1).abs().max().item(), 1e-6)
            self.assertLess((v0 - v1).abs().max().item(), 1e-6)

            # 2. Gradient step only updates LoRA A/B, keeping base weights frozen
            lora_model.train()
            act = torch.zeros((4, 5), dtype=torch.int64)
            if spec.uses_window:
                logp, ent, val = lora_model.evaluate(obs, win, act)
            else:
                logp, ent, val = lora_model.evaluate(obs, act)
            loss = -(logp.mean()) + 0.1 * val.pow(2).mean() - 0.01 * ent.mean()
            loss.backward()
            for pname, p in lora_model.named_parameters():
                if "lora_A" in pname or "lora_B" in pname:
                    self.assertTrue(p.requires_grad)
                else:
                    self.assertFalse(p.requires_grad)
                    self.assertIsNone(p.grad)
            with torch.no_grad():
                for p in lora_mod.trainable_parameters(lora_model):
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-0.05)

            # 3. Export merged state_dict -> plain un-injected backbone matches live LoRA numerically (< 1e-5)
            merged_sd = lora_mod.export_merged_state_dict(lora_model)
            plain_merged = model_registry.build_policy(arch)
            plain_merged.load_state_dict(merged_sd, strict=True)
            plain_merged.eval()
            lora_model.eval()
            with torch.no_grad():
                if spec.uses_window:
                    lp_l, ent_l, v_l = lora_model.evaluate(obs, win, act)
                    lp_m, ent_m, v_m = plain_merged.evaluate(obs, win, act)
                else:
                    lp_l, ent_l, v_l = lora_model.evaluate(obs, act)
                    lp_m, ent_m, v_m = plain_merged.evaluate(obs, act)
            self.assertLess((lp_l - lp_m).abs().max().item(), 1e-5, f"{arch} merged logp parity")
            self.assertLess((v_l - v_m).abs().max().item(), 1e-5, f"{arch} merged value parity")

            # 4. Pure LoRA adapter extract + reload round-trip matches live LoRA
            adapter = lora_mod.extract_lora_state(lora_model, cfg, base_meta={"arch": arch, "base_model": "demo"})
            reloaded = model_registry.build_policy(arch)
            reloaded.load_state_dict(base_sd, strict=True)
            lora_mod.inject_lora(reloaded, lora_mod.LoRAConfig.from_dict(adapter["config"]))
            lora_mod.load_lora_state(reloaded, adapter)
            reloaded.eval()
            with torch.no_grad():
                if spec.uses_window:
                    lp_r, _, v_r = reloaded.evaluate(obs, win, act)
                else:
                    lp_r, _, v_r = reloaded.evaluate(obs, act)
            self.assertLess((lp_l - lp_r).abs().max().item(), 1e-6)
            self.assertLess((v_l - v_r).abs().max().item(), 1e-6)

    def test_custom_registered_backbone_supports_lora_extensibility(self):
        class DummyNet(nn.Module):
            def __init__(self, heads=None):
                super().__init__()
                self.actor = nn.Sequential(nn.Linear(82, 32), nn.ReLU(), nn.Linear(32, 13))
                self.critic = nn.Linear(82, 1)

        custom_id = "_test_custom_backbone"
        try:
            model_registry.register_backbone(model_registry.BackboneSpec(
                id=custom_id, label="Test Custom", description="extensibility test",
                obs_dim=82, uses_window=False, pro_obs=False, twin_critic=False,
                min_repress_ticks=1, supports_live_driver=False, params_hint="~3K",
                recommended_for=("base",), builder=lambda heads=None, **_: DummyNet(heads=heads),
            ))
            net = model_registry.build_policy(custom_id)
            info = lora_mod.inject_lora(net, lora_mod.LoRAConfig(rank=4, alpha=8.0, scope="actor_and_heads"))
            self.assertEqual(info["adapted_count"], 2)
            sd = lora_mod.export_merged_state_dict(net)
            plain = model_registry.build_policy(custom_id)
            plain.load_state_dict(sd, strict=True)
        finally:
            model_registry.BACKBONES.pop(custom_id, None)

    def test_cohort_builder_presets_custom_loadouts_and_excludes(self):
        trainable = {row["track"]: row for row in newmap.maps() if row.get("trainable")}
        karts = {entry["id"]: entry for entry in panel.karts()}
        # Pick 2 tracks, stock kart + one buildable modern kart
        two_tracks = sorted(trainable)[:2]
        modern_kart = next((kid for kid, k in karts.items() if kid > 0 and k.get("build")), 0)
        cohort = cohort_builder.build_cohort(
            {
                "tracks": two_tracks,
                "karts": [0, modern_kart] if modern_kart else [0],
                "buildPresets": ["stock", "full_max"],
                "flyingPets": [0, 1],
                "customLoadouts": [{"track": two_tracks[0], "kart": 0, "pet": 2, "weight": 2.5}],
            },
            trainable,
            karts,
            newmap.CLIENT,
        )
        self.assertGreaterEqual(cohort["totalEntries"], 5)
        self.assertEqual(cohort["tracksCount"], 2)
        self.assertIn(1, cohort["pets"])
        self.assertIn(2, cohort["pets"])
        # Excluding one entry removes it cleanly
        drop_key = cohort["entries"][0]["key"]
        cohort2 = cohort_builder.build_cohort(
            {
                "tracks": two_tracks,
                "karts": [0, modern_kart] if modern_kart else [0],
                "buildPresets": ["stock", "full_max"],
                "flyingPets": [0, 1],
                "customLoadouts": [{"track": two_tracks[0], "kart": 0, "pet": 2, "weight": 2.5}],
                "excludedKeys": [drop_key],
            },
            trainable,
            karts,
            newmap.CLIENT,
        )
        self.assertEqual(cohort2["totalEntries"], cohort["totalEntries"] - 1)
        self.assertNotIn(drop_key, {e["key"] for e in cohort2["entries"]})

    def test_cli_subcommands_catalog_dry_run_merge_and_models(self):
        def run_cli(*argv):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = kart_cli.main(list(argv))
            return rc, buf.getvalue()

        rc, out = run_cli("catalog", "backbones", "--json")
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertGreaterEqual(data["count"], 4)

        rc, out = run_cli("catalog", "pets", "--json")
        self.assertEqual(rc, 0)
        pets_data = json.loads(out)
        self.assertEqual(pets_data["count"], 127)  # 0 + 126 real-physics flying pets

        # Verify CLI strategy guide & LoRA scope catalog
        rc, out = run_cli("guide", "all", "--json")
        self.assertEqual(rc, 0)
        guide_data = json.loads(out)
        self.assertEqual(set(guide_data["sections"]), {"modes", "base", "lora"})
        rc, out = run_cli("guide")
        self.assertEqual(rc, 0)
        self.assertIn("foundation_base", out)
        self.assertIn("foundation_track", out)
        self.assertIn("foundation_full_adapt", out)

        rc, out = run_cli("catalog", "lora-scopes", "--json")
        self.assertEqual(rc, 0)
        scopes_data = json.loads(out)
        self.assertGreaterEqual(scopes_data["count"], 5)

        with tempfile.TemporaryDirectory(prefix="kart-cli-") as td:
            mroot = Path(td)
            # 1. single --dry-run
            rc, out = run_cli("single", "--name", "s_test", "--track", "village_R01", "--kart", "0", "--pet", "1",
                              "--arch", "mlp_82_wide", "--models-dir", str(mroot), "--dry-run", "--json")
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            self.assertEqual(plan["arch"], "mlp_82_wide")
            self.assertEqual(plan["pet"], 1)
            self.assertTrue(plan["modelDir"].endswith("s_test"))
            self.assertTrue(plan["outputDir"].endswith("s_test/output"))

            # 2. base --dry-run
            rc, out = run_cli("base", "--name", "b_test", "--arch", "pro_137", "--tracks", "village_R01,forest_I02",
                              "--karts", "0", "--build-presets", "stock", "--pets", "0,1",
                              "--models-dir", str(mroot), "--dry-run", "--json")
            self.assertEqual(rc, 0)
            bplan = json.loads(out)
            self.assertEqual(bplan["cohortSummary"]["totalEntries"], 4)
            self.assertTrue(bplan["outputDir"].endswith("b_test/output"))

            # 3. Create synthetic base + LoRA adapter and test `lora --dry-run`, `merge-lora`, and `models list/info`
            base_dir = model_store.resolve_model_dir("b_test", {"train_mode": "base", "arch": "mlp_82_wide"}, models_dir=mroot, create=True)
            base_pol = model_registry.build_policy("mlp_82_wide")
            torch.save({"policy": base_pol.state_dict(), "arch": "mlp_82_wide", "heads": [4, 3, 2, 2, 2], "state": {"rounds": 5}}, base_dir / "best.pt")
            model_store.write_manifest(base_dir, {"name": "b_test", "kind": "base", "arch": "mlp_82_wide"})

            rc, out = run_cli("lora", "--base", "b_test", "--name", "l_test", "--track", "village_R01", "--kart", "0",
                              "--pet", "1", "--rank", "8", "--models-dir", str(mroot), "--dry-run", "--json")
            self.assertEqual(rc, 0)
            lplan = json.loads(out)
            self.assertEqual(lplan["arch"], "mlp_82_wide")
            self.assertIn("b_test/loras/l_test", lplan["modelDir"])
            self.assertIn("b_test/loras/l_test/output", lplan["outputDir"])

            # Save a real LoRA adapter under models/b_test/loras/l_test/best_lora.pt and run merge-lora
            lora_dir = model_store.resolve_model_dir("l_test", {"train_mode": "lora", "base_model": "b_test", "arch": "mlp_82_wide"}, models_dir=mroot, create=True)
            cfg = lora_mod.LoRAConfig(rank=8, alpha=16.0, scope="actor_only")
            lora_mod.inject_lora(base_pol, cfg)
            torch.save(lora_mod.extract_lora_state(base_pol, cfg, base_meta={"arch": "mlp_82_wide", "base_model": "b_test"}), lora_dir / "best_lora.pt")
            model_store.write_manifest(lora_dir, {"name": "l_test", "kind": "lora", "arch": "mlp_82_wide", "baseModel": "b_test", "loraRank": 8})

            merged_out = mroot / "merged_standalone.pt"
            rc, out = run_cli("merge-lora", "--base", "b_test", "--lora", "l_test", "--out", str(merged_out), "--models-dir", str(mroot), "--json")
            self.assertEqual(rc, 0)
            self.assertTrue(merged_out.is_file())
            merged_ckpt = torch.load(merged_out, map_location="cpu", weights_only=False)
            self.assertTrue(merged_ckpt.get("lora_merged"))
            self.assertEqual(merged_ckpt.get("arch"), "mlp_82_wide")

            # Verify models list & models info
            rc, out = run_cli("models", "list", "--models-dir", str(mroot), "--json")
            self.assertEqual(rc, 0)
            listing = json.loads(out)
            ids = {row["id"] for row in listing["models"]}
            self.assertIn("b_test", ids)
            self.assertIn("b_test/loras/l_test", ids)

            rc, out = run_cli("models", "info", "b_test", "--models-dir", str(mroot), "--json")
            self.assertEqual(rc, 0)
            info = json.loads(out)
            self.assertEqual(len(info["loras"]), 1)
            self.assertEqual(info["loras"][0]["name"], "l_test")

    def test_panel_3_mode_submit_import_and_lora_export(self):
        with tempfile.TemporaryDirectory(prefix="kart-panel-modes-") as td:
            root = Path(td)
            state_dir = root / "state"
            state_dir.mkdir()
            (state_dir / "farm.json").write_text(json.dumps({"workers": {}, "jobs": {}}), "utf-8")
            models_root = root / "models"
            runs_root = root / "runs"
            pack_root = root / "pack"
            runs_root.mkdir()

            # Create a dummy base checkpoint bytes
            pol = model_registry.build_policy("mlp_82_wide")
            bio = io.BytesIO()
            torch.save({"policy": pol.state_dict(), "arch": "mlp_82_wide", "heads": [4, 3, 2, 2, 2], "state": {"rounds": 3}}, bio)
            base_bytes = bio.getvalue()

            with mock.patch.object(panel.config, "MODELS", models_root), \
                 mock.patch.object(model_store.config, "MODELS", models_root), \
                 mock.patch.object(farm, "STATE", state_dir), \
                 mock.patch.object(farm, "RUNS", runs_root), \
                 mock.patch.object(farm, "PACK", pack_root), \
                 mock.patch.object(farm, "pack", return_value=[]), \
                 mock.patch.object(farm, "ask", return_value={"ok": True}) as ask_mock:
                imp = model_import.import_base_model("pro_imported.pt", base_bytes, state_dir, runs_root)
                self.assertTrue(imp["ok"])
                base_name = imp["name"]
                self.assertTrue((models_root / base_name / "best.pt").is_file())

                import socket
                local_name = socket.gethostname()
                hub_data = {
                    "workers": {local_name: {"approved": True, "retired": False, "address": "127.0.0.1", "local_worker": True}},
                    "jobs": model_import.imported_jobs(state_dir, runs_root),
                }
                res_base = panel.submit_base_job(
                    {"name": "panel_base", "arch": "pro_137", "machine": local_name, "hours": 2,
                     "tracks": ["village_R01"], "karts": [0], "buildPresets": ["stock"], "flyingPets": [0, 1]},
                    hub_data,
                )
                self.assertTrue(res_base["ok"], res_base.get("text"))
                self.assertTrue((models_root / "panel_base" / "output" / "cohort_spec.json").is_file())

                res_lora = panel.submit_lora_job(
                    {"baseModel": base_name, "name": "panel_lora", "machine": local_name, "hours": 1,
                     "track": "village_R01", "kart": 0, "pet": 1, "loraRank": 8},
                    hub_data,
                )
                self.assertTrue(res_lora["ok"], res_lora.get("text"))
                self.assertTrue((models_root / base_name / "loras" / "panel_lora" / "output" / "cohort_spec.json").is_file())
                self.assertGreaterEqual(ask_mock.call_count, 2)

                # Test exporting lightweight best_lora.pt via panel.model_export
                lora_dir = models_root / base_name / "loras" / "panel_lora"
                (lora_dir / "best_lora.pt").write_bytes(b"LIGHT_LORA_BYTES")
                lora_job_entry = {
                    "worker": "local-worker", "status": "done",
                    "args": ["--train-mode", "lora", "--base-model", base_name, "--arch", "mlp_82_wide",
                             "--map", "village_R01", "--kart", "0", "--lora-rank", "8"],
                }
                with mock.patch.object(panel, "hub_data", return_value={"workers": {}, "jobs": {"panel_lora": lora_job_entry}}):
                    raw_out, fname = panel.model_export("panel_lora", "best_lora")
                    self.assertEqual(raw_out, b"LIGHT_LORA_BYTES")
                    self.assertIn("best_lora", fname)

    def test_foundation_eval_restores_obs_schema_and_window(self):
        import argparse
        import train
        import train_unified
        import train_xun_speed_foundation

        # 1. train_xun_speed_foundation defaults --window to 32 (FOUNDATION_WINDOW)
        xun_args = train_xun_speed_foundation.parse_args([])
        self.assertEqual(xun_args.window, 32)

        def run_cli(*argv: str):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = kart_cli.main(list(argv))
            return rc, buf.getvalue()

        with tempfile.TemporaryDirectory(prefix="kart-foundation-eval-") as td:
            mroot = Path(td)
            pol = model_registry.build_policy("foundation_base")

            # 2. Legacy/existing Xun foundation checkpoint without "window" key in ckpt["args"]
            native_ckpt = mroot / "xun_native.pt"
            torch.save(
                {
                    "policy": pol.state_dict(),
                    "arch": "foundation_base",
                    "foundation_version": 1,
                    "obs_schema": "foundation_obs_v1",
                    "heads": [4, 3, 2, 2, 2],
                    "args": {"repeat": 2},
                    "state": {"rounds": 40},
                },
                native_ckpt,
            )

            # 3. Bridge-schema foundation checkpoint with custom window=24
            bridge_ckpt = mroot / "bridge_custom_win.pt"
            torch.save(
                {
                    "policy": pol.state_dict(),
                    "arch": "foundation_base",
                    "foundation_version": 1,
                    "obs_schema": "pro137_bridge_v1",
                    "heads": [4, 3, 2, 2, 2],
                    "args": {"repeat": 2, "window": 24},
                    "state": {"rounds": 12},
                },
                bridge_ckpt,
            )

            captured: list[tuple[str, int]] = []

            def fake_eval_one_target(policy_obj, spec_obj, entry_obj, dev_obj, eval_args_obj, **kwargs):
                captured.append((getattr(policy_obj, "obs_schema", ""), int(getattr(eval_args_obj, "window", -1))))
                return ("finished", 112.34, 6500.0, "fake_ok")

            with mock.patch.object(train, "prepare", return_value=(mroot / "dummy.track", {"laps": 2, "name": "Village"})), \
                 mock.patch.object(train_unified, "_eval_one_target", side_effect=fake_eval_one_target):
                rc, out = run_cli("eval", "--model", str(native_ckpt), "--track", "village_R01", "--kart", "0", "--device", "cpu", "--json")
                self.assertEqual(rc, 0, out)
                res_native = json.loads(out)
                self.assertEqual(res_native["window"], 32)
                self.assertEqual(res_native["obsSchema"], "foundation_obs_v1")
                self.assertEqual(captured[-1], ("foundation_obs_v1", 32))

                rc, out = run_cli("eval", "--model", str(bridge_ckpt), "--track", "village_R01", "--kart", "0", "--device", "cpu", "--json")
                self.assertEqual(rc, 0, out)
                res_bridge = json.loads(out)
                self.assertEqual(res_bridge["window"], 24)
                self.assertEqual(res_bridge["obsSchema"], "pro137_bridge_v1")
                self.assertEqual(captured[-1], ("pro137_bridge_v1", 24))

                # 4. train_unified --race also inherits custom window & obs_schema from checkpoint
                import race_options
                race_ns = argparse.Namespace(
                    train_mode="single",
                    arch="foundation_base",
                    name="race_probe",
                    models_dir=str(mroot),
                    map="village_R01",
                    kart=0,
                    kart_build="",
                    flying_pet=0,
                    mode=race_options.DEFAULT_MODE,
                    speed_version=race_options.DEFAULT_VERSION,
                    speed_tier=race_options.DEFAULT_TIER,
                    repeat=2,
                    race=True,
                    init=str(bridge_ckpt),
                    device="cpu",
                    ksv="",
                    trajectory="",
                    ksv_name="AI",
                )
                with redirect_stdout(io.StringIO()):
                    train_unified.main(race_ns)
                self.assertEqual(captured[-1], ("pro137_bridge_v1", 24))

            # 5. merge-lora on native foundation base preserves foundation_obs_v1 even if base_meta omits obs_schema
            bdir = model_store.resolve_model_dir("f_base", {"train_mode": "base", "arch": "foundation_base"}, models_dir=mroot, create=True)
            torch.save(torch.load(native_ckpt, map_location="cpu", weights_only=False), bdir / "best.pt")
            model_store.write_manifest(bdir, {"name": "f_base", "kind": "base", "arch": "foundation_base"})

            ldir = model_store.resolve_model_dir("f_lora", {"train_mode": "lora", "base_model": "f_base", "arch": "foundation_base"}, models_dir=mroot, create=True)
            f_pol = model_registry.build_policy("foundation_base")
            f_pol.obs_schema = "foundation_obs_v1"
            f_cfg = lora_mod.LoRAConfig(rank=4, alpha=8.0, scope="foundation_track")
            lora_mod.inject_lora(f_pol, f_cfg)
            torch.save(lora_mod.extract_lora_state(f_pol, f_cfg, base_meta={"arch": "foundation_base", "base_model": "f_base"}), ldir / "best_lora.pt")

            merged_f = mroot / "merged_foundation.pt"
            rc, out = run_cli("merge-lora", "--base", "f_base", "--lora", "f_lora", "--out", str(merged_f), "--models-dir", str(mroot), "--json")
            self.assertEqual(rc, 0, out)
            merged_payload = torch.load(merged_f, map_location="cpu", weights_only=False)
            self.assertEqual(merged_payload.get("obs_schema"), "foundation_obs_v1")

    def test_async_cpu_benchmark_runner_zero_gpu_and_snapshot_promotion(self):
        import argparse
        import train_unified
        import train_xun_speed_foundation

        with tempfile.TemporaryDirectory(prefix="kart-async-eval-") as td:
            root = Path(td)
            wdir = root / "xun_test"
            odir = wdir / "output"
            odir.mkdir(parents=True)
            metrics_path = odir / "metrics.jsonl"

            pol = model_registry.build_policy("foundation_base")
            pol.obs_schema = "foundation_obs_v1"
            # Tag r125 checkpoint with a distinct marker in state so we can verify best.pt came from r125 snapshot
            last_pt = wdir / "last.pt"
            torch.save(
                {
                    "policy": pol.state_dict(),
                    "arch": "foundation_base",
                    "foundation_version": 1,
                    "obs_schema": "foundation_obs_v1",
                    "heads": [4, 3, 2, 2, 2],
                    "args": {"repeat": 2, "window": 32},
                    "state": {"rounds": 125, "steps": 81590000, "snapshot_marker": "exact_r125"},
                },
                last_pt,
            )

            # Test shard worker directly with mocked _eval_one_target AND verify AsyncCpuBenchmarkRunner harvest
            val_suite = [
                {"quadrant": "Q00_stock_nopet", "track": "pirate_R01", "kart": 1587, "build": "", "pet": 0},
                {"quadrant": "Q11_tuned_pet", "track": "village_R01", "kart": 1574, "build": "e30", "pet": 66},
            ]
            job_f = odir / "test_job.json"
            out_f = odir / "test_out.json"
            job_f.write_text(
                json.dumps({
                    "ckpt_path": str(last_pt),
                    "out_path": str(out_f),
                    "arch": "foundation_base",
                    "heads": [4, 3, 2, 2, 2],
                    "window": 32,
                    "eval_args": {"repeat": 2, "window": 32, "obs_mode": "native"},
                    "indexed_targets": [
                        {"index": 1, "target": val_suite[1]},
                        {"index": 0, "target": val_suite[0]},
                    ],
                    "cpu_threads": 1,
                    "nice": 5,
                }),
                "utf-8",
            )

            seen_devices: list[str] = []

            def fake_eval(p_obj, s_obj, tgt_obj, dev_obj, ns_obj, **kw):
                seen_devices.append(str(dev_obj))
                if tgt_obj["track"] == "pirate_R01":
                    return ("finished", 188.5, 8071.0, "ok")
                return ("noProgress", 55.0, 2400.0, "ok")

            with mock.patch.object(train_unified, "_eval_one_target", side_effect=fake_eval):
                rc = train_xun_speed_foundation._run_async_eval_shard_worker(str(job_f))
            self.assertEqual(rc, 0)
            self.assertEqual(seen_devices, ["cpu", "cpu"])
            self.assertTrue(out_f.is_file())

            # Now simulate main trainer advancing to round 127 (overwriting last.pt) BEFORE harvesting round 125
            runner = train_xun_speed_foundation.AsyncCpuBenchmarkRunner(odir, shards=1, cpu_threads=1, nice_inc=5)
            snap_ckpt = odir / ".async_eval_r125.pt"
            train_xun_speed_foundation._hardlink_or_copy_atomic(last_pt, snap_ckpt)
            torch.save(
                {
                    "policy": pol.state_dict(),
                    "arch": "foundation_base",
                    "heads": [4, 3, 2, 2, 2],
                    "state": {"rounds": 127, "steps": 82960000, "snapshot_marker": "later_r127"},
                },
                last_pt,
            )

            class _DoneProc:
                returncode = 0
                def poll(self):
                    return 0

            runner._active = {
                "eval_round": 125,
                "eval_steps": 81590000,
                "eval_hours": 7.5,
                "quadrant_counts": {"Q00_stock_nopet": 10},
                "snap_ckpt": snap_ckpt,
                "out_files": [out_f],
                "temp_files": [snap_ckpt, job_f, out_f],
                "procs": [_DoneProc()],
                "t0": 0.0,
            }
            trainer_state = {"rounds": 127, "steps": 82960000, "best": None, "best_finish_rate": 0.0, "farthest_m": 0.0}
            block = runner.poll_and_harvest(
                state=trainer_state,
                weight_dir=wdir,
                metrics_path=metrics_path,
                manifest_base={"name": "xun_test", "arch": "foundation_base"},
            )
            self.assertIn("VAL_SUMMARY round=125", block)
            self.assertIn("finish_rate=1/2", block)
            self.assertEqual(trainer_state["best_finish_rate"], 0.5)
            self.assertEqual(trainer_state["best"], 188.5)
            # Verify best.pt was promoted from exact round 125 snapshot (NOT round 127 last.pt!) and temp files were cleaned
            best_loaded = torch.load(wdir / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best_loaded["state"]["snapshot_marker"], "exact_r125")
            self.assertFalse(snap_ckpt.exists())
            self.assertFalse(out_f.exists())
            rec = json.loads(metrics_path.read_text("utf-8").strip())
            self.assertEqual(rec["round"], 125)
            self.assertEqual([t["track"] for t in rec["targets"]], ["pirate_R01", "village_R01"])


if __name__ == "__main__":
    unittest.main()
