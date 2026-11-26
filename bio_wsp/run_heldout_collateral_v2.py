"""CPU-only held-out collateral evaluation for the retained Neon checkpoints.

The original reference suite exposed 25 positions per unrelated protein to the
editor. This report evaluates the complementary positions, which were not in
that diagnostic dump. No editor API or new weight edit is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from wb_paths import require_path, resolve_wb_work_root

import bio_engine as be
from esm_core import AA20_IDS, BIO_DATA_DIR, BIO_RESULTS_DIR, load_esm2_base, masked_marginal_position_logits

OUT = ROOT / "paper" / "jcim" / "HELDOUT_COLLATERAL_V2_2026-11-24.json"
RUNS = {
    "gb1_s1": "wb_b1_s1",
    "gb1_s2": "wb_b1_s2",
    "gfp_s1": "wb_b3_s1",
    "gfp_s2": "wb_b3_s2",
    "sumo1_s1": "wb_b2_s1",
    "sumo1_s2": "wb_b2_s2",
}
RESULT_FALLBACKS = {
    "gb1_s1": "bio_v2_neon_gb1_s1",
    "gb1_s2": "bio_v2_neon_gb1_s2",
    "gfp_s1": "bio_v2_neon_gfp_s1",
    "gfp_s2": "bio_v2_neon_gfp_s2",
    "sumo1_s1": "bio_v2_neon_sumo1_s1",
    "sumo1_s2": "bio_v2_neon_sumo1_s2",
}


def corr_rows(base_lp: np.ndarray, edited_lp: np.ndarray) -> dict:
    base_aa = base_lp[:, AA20_IDS]
    edited_aa = edited_lp[:, AA20_IDS]
    rows = [
        float(np.corrcoef(base_aa[i], edited_aa[i])[0, 1])
        if np.std(edited_aa[i]) > 1e-8 else 0.0
        for i in range(len(base_aa))
    ]
    return {
        "mean_r": round(float(np.mean(rows)), 6),
        "min_r": round(float(np.min(rows)), 6),
        "reference_set_collateral": round(max(0.0, 1.0 - float(np.mean(rows))), 6),
        "n_positions": len(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-root", type=Path, default=None, help="WeightBench work root (or set WB_WORK_ROOT)")
    args = ap.parse_args()
    work_root = resolve_wb_work_root(args.work_root)

    device = torch.device("cpu")
    base_model = load_esm2_base(device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    rng = np.random.default_rng(be.SPLIT_SEED + 777)
    assays: dict[str, dict] = {}
    for short, filename in be.PRESERVATION_ASSAYS:
        assay = be.load_single_mutant_assay(BIO_DATA_DIR / filename)
        unique = sorted(set(assay["positions"].tolist()))
        picked = sorted(rng.choice(unique, size=min(25, len(unique)), replace=False).tolist())
        heldout = [p for p in unique if p not in picked]
        lp, _, _ = masked_marginal_position_logits(base_model, assay["wt_ids"], heldout, device)
        mask = np.isin(assay["positions"], heldout)
        base_pred = be.score_mutations_from_logprobs(
            lp, heldout, assay["positions"][mask], assay["wt_toks"][mask], assay["mut_toks"][mask]
        )
        assays[short] = {
            "filename": filename,
            "picked_reference_positions": picked,
            "heldout_positions": heldout,
            "assay": assay,
            "base_lp": lp,
            "mask": mask,
            "base_pred": base_pred,
        }

    results = {
        "protocol": "Held-out complementary positions, outside the 25-position reference diagnostic set",
        "device": "cpu",
        "new_proteins": [],
        "runs": {},
    }
    for label, work_name in RUNS.items():
        primary = work_root / work_name / "submission" / "edited_weights.pt"
        fallback = BIO_RESULTS_DIR / RESULT_FALLBACKS[label] / "checkpoint" / "pytorch_model.bin"
        weights = primary if primary.exists() else require_path(
            fallback,
            f"edited weights for {label}",
            hint="pass --work-root or set WB_WORK_ROOT",
        )
        edited = load_esm2_base(device=device)
        edited.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        edited.eval()
        per_protein = {}
        for short, entry in assays.items():
            heldout = entry["heldout_positions"]
            lp, _, _ = masked_marginal_position_logits(edited, entry["assay"]["wt_ids"], heldout, device)
            mask = entry["mask"]
            pred = be.score_mutations_from_logprobs(
                lp, heldout, entry["assay"]["positions"][mask], entry["assay"]["wt_toks"][mask], entry["assay"]["mut_toks"][mask]
            )
            y = entry["assay"]["y"][mask]
            rho_base = float(spearmanr(entry["base_pred"], y)[0]) if np.std(entry["base_pred"]) > 1e-12 else 0.0
            rho_edit = float(spearmanr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
            per_protein[short] = {
                "n_mutations": int(mask.sum()),
                "base_rho": round(rho_base, 6),
                "edited_rho": round(rho_edit, 6),
                "delta_rho": round(rho_edit - rho_base, 6),
                "mlm": corr_rows(entry["base_lp"], lp),
            }
        results["runs"][label] = {"weights_path": str(weights), "heldout": per_protein}

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: {p: v for p, v in row["heldout"].items()} for k, row in results["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
