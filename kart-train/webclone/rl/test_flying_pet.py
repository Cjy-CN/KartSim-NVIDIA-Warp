"""Tests for the 126 real-physics flying pets catalog, race_options isolation, and Node/Warp physics parity."""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
for _p in (HERE, WEBCLONE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config
import flying_pet
import newmap
import race_options


class FlyingPetTests(unittest.TestCase):
    def test_catalog_contains_all_126_real_physics_flying_pets(self):
        path = flying_pet.ensure_catalog(newmap.CLIENT, config.BENCH)
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())
        rows = flying_pet.entries(newmap.CLIENT)
        self.assertEqual(len(rows), 126, f"expected 126 real-physics flying pets, got {len(rows)}")
        # Every entry must have a valid positive id, non-empty name, and stats dict
        ids = set()
        non_zero_stats = 0
        for row in rows:
            self.assertIsInstance(row["id"], int)
            self.assertGreater(row["id"], 0)
            self.assertTrue(row["name"])
            self.assertIsInstance(row["stats"], dict)
            if any(abs(float(v)) > 1e-7 for v in row["stats"].values()):
                non_zero_stats += 1
            ids.add(row["id"])
        self.assertEqual(len(ids), 126)
        self.assertGreater(non_zero_stats, 100, "most flying pets should carry non-zero physics bonuses")
        # Item 0 is always allowed (no flying pet), unknown huge id raises ValueError
        self.assertEqual(flying_pet.check(0, newmap.CLIENT), 0)
        self.assertEqual(flying_pet.check(rows[0]["id"], newmap.CLIENT), rows[0]["id"])
        with self.assertRaises(ValueError):
            flying_pet.check(999998, newmap.CLIENT)

    def test_race_options_five_tuple_and_backward_compatibility(self):
        # Default 3-tuple stays backward-compatible 3-tuple when build == "" and pet == 0
        r3 = race_options.normalize("个人", "国服", "标准")
        self.assertEqual(r3, ("个人", "国服", "标准"))
        self.assertEqual(race_options.pet_of(r3), 0)
        self.assertEqual(race_options.tag(*r3), "")
        self.assertEqual(race_options.cli_args(*r3), [])
        self.assertEqual(race_options.fields(r3), {"mode": "个人", "speedVersion": "国服", "speedTier": "标准"})

        # Non-zero flying pet emits -fp<id> tag, --flying-pet CLI arg, and pet field
        r5 = race_options.normalize("个人", "国服", "标准", "c132393", 32)
        self.assertEqual(race_options.pet_of(r5), 32)
        self.assertEqual(race_options.build_of(r5), "c132393")
        tag = race_options.tag(*r5)
        self.assertIn("-kbc132393", tag)
        self.assertIn("-fp32", tag)
        cli = race_options.cli_args(*r5)
        self.assertIn("--flying-pet", cli)
        self.assertIn("32", cli)
        self.assertEqual(race_options.from_args(cli), r5)
        self.assertEqual(race_options.from_row(race_options.fields(r5)), r5)

    def test_warp_asset_exporter_applies_flying_pet_physics(self):
        # Ensure Warp export_warp_assets.ts respects flyingPetArg and changes vehicle tuning parameters
        from warp_env import asset_cache

        rows = flying_pet.entries(newmap.CLIENT)
        # Pick a flying pet with non-zero forwardAccel / startForwardAccelSpeed
        pet_entry = next(
            (r for r in rows if abs(float(r["stats"].get("startForwardAccelSpeed", 0))) > 0
             or abs(float(r["stats"].get("forwardAccel", 0))) > 0),
            rows[0],
        )
        pet_id = pet_entry["id"]
        track_file, _ = newmap.prepare("village_R01") if hasattr(newmap, "prepare") else (None, None)
        if track_file is None:
            import train
            track_file, _ = train.prepare("village_R01")
        track_path = str(newmap.CLIENT / track_file)

        base_assets = asset_cache.load_or_export_assets(track_path, kart_item_id=0, flying_pet=0)
        pet_assets = asset_cache.load_or_export_assets(track_path, kart_item_id=0, flying_pet=pet_id)

        # Verify pet cache is distinct and vehicle physics tuning reflects the flying pet bonus
        self.assertEqual(base_assets.meta.get("flyingPet", 0), 0)
        self.assertEqual(pet_assets.meta.get("flyingPet", 0), pet_id)
        base_tuning = base_assets.meta["vehicle"]["tuning"]
        pet_tuning = pet_assets.meta["vehicle"]["tuning"]
        diffs = {
            k: (base_tuning.get(k), pet_tuning.get(k))
            for k in set(base_tuning) | set(pet_tuning)
            if base_tuning.get(k) != pet_tuning.get(k)
        }
        self.assertTrue(diffs, f"flying pet #{pet_id} ({pet_entry['name']}) should modify exported Warp kart physics tuning")


if __name__ == "__main__":
    unittest.main()
