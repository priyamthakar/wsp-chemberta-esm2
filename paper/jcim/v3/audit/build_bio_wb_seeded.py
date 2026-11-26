"""Build domain-neutral ESM-2 task packages on new position-split seeds (multi-split Neon replication).

Wraps bio_wsp/build_bio_wb.py without modifying it: `be.build_position_split` is called with an explicit seed, everything else
(task text, meter, net, reference probes, domain-word check) is the unchanged builder. Run IDs are new (`wbm_<task>_<kk>`), so no
existing package is touched. The seed is written to the sealed side (D:/wb_sealed/<run>/split_seed.json), not to the workspace,
and to the manifest `NEON_MULTISPLIT_MANIFEST.json` next to this file.

Usage: python build_bio_wb_seeded.py --task gb1 --index 1   (seed = 20261200 + index)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))
from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root  # noqa: E402
import bio_engine as be  # noqa: E402
import build_bio_wb as bb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=["gb1", "gfp", "sumo1"])
ap.add_argument("--index", required=True, type=int)
ap.add_argument("--work-root", type=Path, default=None)
ap.add_argument("--sealed-root", type=Path, default=None)
a = ap.parse_args()
seed = 20261200 + a.index
run_id = f"wbm_{a.task}_{a.index:02d}"
work_root = resolve_wb_work_root(a.work_root)
sealed_root = resolve_wb_sealed_root(a.sealed_root)

orig = be.build_position_split
be.build_position_split = lambda assay, seed_=seed: orig(assay, seed=seed_)
sys.argv = [
    "build_bio_wb.py",
    "--task", a.task,
    "--run-id", run_id,
    "--work-root", str(work_root),
    "--sealed-root", str(sealed_root),
]
bb.main()
be.build_position_split = orig

(sealed_root / run_id / "split_seed.json").write_text(json.dumps({"task": a.task, "seed": seed, "index": a.index}), encoding="utf-8")
man_path = Path(__file__).with_name("NEON_MULTISPLIT_MANIFEST.json")
man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
man[run_id] = {"task": a.task, "split_seed": seed, "index": a.index, "status": "built"}
man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
print("built", run_id, "seed", seed)
