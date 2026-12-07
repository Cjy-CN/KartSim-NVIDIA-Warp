#!/usr/bin/env python3
"""Top-level CLI entrypoint for KartSim 3-mode training & model management.

Usage:
  python kart_train.py guide [all|modes|base|lora]
  python kart_train.py catalog {tracks,karts,pets,backbones,presets,lora-scopes}
  python kart_train.py models {list,info} [NAME]
  python kart_train.py single --track village_R01 --kart 0 --pet 1 --hours 1
  python kart_train.py base --name fnd_v1 --arch foundation_base --tracks village_R01,forest_I02,mine_R01 --karts-preset generations --build-presets stock,full_max --pets 0,1
  python kart_train.py lora --base fnd_v1 --name r01_rank --track village_R01 --kart 1442 --build full_max --pet 1 --scope foundation_track
  python kart_train.py merge-lora --base fnd_v1 --lora r01_rank --out merged.pt
  python kart_train.py eval --model fnd_v1/loras/r01_rank --ksv run.ksv --fingering run_keys.json
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _p in (ROOT / "webclone" / "rl", ROOT / "webclone"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kart_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(kart_cli.main())
