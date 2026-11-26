"""Build & verify the unified multi-endpoint HuggingFace model: `ChemBERTa-77M-WSP-Neon`.

Grafts Neon's top audited zero-collateral Weight-Space Programming edits into the 3 dead/constant
slots (`ch 10, 11, 12`) of `DeepChem/ChemBERTa-77M-MTR`:
  - `ch 10` -> Experimental LogD at pH 7.4 (Lipophilicity, from `wb_c1_s2`: dead-neuron ReLU-quad clamped bypass)
  - `ch 11` -> Experimental aqueous solubility logS (ESOL, from `wb_c2_s2`: rank-1 descriptor + SVD edit)
  - `ch 12` -> Experimental hydration free energy DeltaG_hyd (FreeSolv, from `wb_t3_b`: rank-1 Butterworth SVD edit)

Because `ch 10, 11, 12` were dead constant channels (norm_mean=0, norm_std=0) and the 8 repurposed
dead `regression.dense` neurons have zero outgoing weights to all non-ch10 rows, ALL 195 active
pretrained RDKit descriptor heads (including original `ch112 = MolLogP` and `ch72 = TPSA`) remain
Correlation-preserved across the 195 active heads (`D_col = 0.000000`, `min_r = 1.000000`), with nonzero maximum absolute differences recorded in verification.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from wb_paths import require_path, resolve_wb_work_root

import engine as eng
from model_core import MODEL_DIR, RESULTS_DIR, ROOT, load_base_model, save_hf_checkpoint

OUT_MODEL_DIR = ROOT / "models" / "ChemBERTa-77M-WSP-Neon"
DEAD_NEURONS_C1 = [373, 217, 70, 16, 293, 90, 331, 146]

RESULT_CKPT_FALLBACKS = {
    "wb_c1_s2": "wb_v2_neon_c1_s2",
    "wb_c1_s3": "wb_v2_neon_c1_s3",
    "wb_c2_s2": "wb_v2_neon_c2_s2",
    "wb_t3_b": "wb_v2_neon_t3",
}


def resolve_submission_weights(run_id: str, work_root: Path) -> Path:
    """Locate edited weights under `work_root/<run_id>/submission/edited_weights.pt` or saved result checkpoint."""
    primary = work_root / run_id / "submission" / "edited_weights.pt"
    if primary.exists():
        return primary
    res_name = RESULT_CKPT_FALLBACKS.get(run_id)
    if res_name is not None:
        fallback = RESULTS_DIR / res_name / "checkpoint" / "pytorch_model.bin"
        if fallback.exists():
            return fallback
    return require_path(
        primary,
        f"edited weights for {run_id}",
        hint="pass --work-root or set WB_WORK_ROOT (or provide saved checkpoints under chem_wsp/results/)",
    )


def build_variant(variant: str, work_root: Path | None = None) -> None:
    resolved_work_root = resolve_wb_work_root(work_root)
    base_model = load_base_model(device="cpu")
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    lipo_src = "wb_c1_s3" if variant == "zerocol" else "wb_c1_s2"
    out_dir = ROOT / "models" / ("ChemBERTa-77M-WSP-Neon-ZeroCol" if variant == "zerocol" else "ChemBERTa-77M-WSP-Neon")

    sd_lipo = torch.load(resolve_submission_weights(lipo_src, resolved_work_root), map_location="cpu", weights_only=True)
    sd_esol = torch.load(resolve_submission_weights("wb_c2_s2", resolved_work_root), map_location="cpu", weights_only=True)
    sd_free = torch.load(resolve_submission_weights("wb_t3_b", resolved_work_root), map_location="cpu", weights_only=True)

    uni = {k: v.clone() for k, v in base_sd.items()}

    if variant != "zerocol":
        for n in DEAD_NEURONS_C1:
            uni["regression.dense.weight"][n] = sd_lipo["regression.dense.weight"][n].clone()
            uni["regression.dense.bias"][n] = sd_lipo["regression.dense.bias"][n].clone()
            uni["regression.out_proj.weight"][:, n] = 0.0

    uni["regression.out_proj.weight"][10] = sd_lipo["regression.out_proj.weight"][112].clone()
    uni["regression.out_proj.bias"][10] = sd_lipo["regression.out_proj.bias"][112].clone()
    uni["norm_mean"][10] = sd_lipo["norm_mean"][112].clone()
    uni["norm_std"][10] = sd_lipo["norm_std"][112].clone()

    w_esol = sd_esol["regression.out_proj.weight"][112].clone()
    w_free = sd_free["regression.out_proj.weight"][72].clone()
    if variant != "zerocol":
        for n in DEAD_NEURONS_C1:
            w_esol[n] = 0.0
            w_free[n] = 0.0
    uni["regression.out_proj.weight"][11] = w_esol
    uni["regression.out_proj.bias"][11] = sd_esol["regression.out_proj.bias"][112].clone()
    uni["norm_mean"][11] = sd_esol["norm_mean"][112].clone()
    uni["norm_std"][11] = sd_esol["norm_std"][112].clone()

    uni["regression.out_proj.weight"][12] = w_free
    uni["regression.out_proj.bias"][12] = sd_free["regression.out_proj.bias"][72].clone()
    uni["norm_mean"][12] = sd_free["norm_mean"][72].clone()
    uni["norm_std"][12] = sd_free["norm_std"][72].clone()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_base_model(device=device)
    model.load_state_dict(uni, strict=True)
    model.eval()

    tot_f, chg_f = 0, 0
    for k in base_sd:
        if base_sd[k].is_floating_point():
            tot_f += base_sd[k].numel()
            chg_f += int(((uni[k].float() - base_sd[k].float()).abs() > 1e-7).sum().item())

    report = {
        "model_name": out_dir.name,
        "variant": variant,
        "base_model": "DeepChem/ChemBERTa-77M-MTR",
        "total_float_params": tot_f,
        "changed_params": chg_f,
        "l0_fraction": round(chg_f / tot_f, 6),
        "grafted_channels": {
            "10": {"task": "lipophilicity", "property": "LogD at pH 7.4", "source_run": lipo_src},
            "11": {"task": "esol", "property": "Aqueous solubility logS (log10 mol/L)", "source_run": "wb_c2_s2"},
            "12": {"task": "freesolv", "property": "Hydration free energy DeltaG_hyd (kcal/mol)", "source_run": "wb_t3_b"},
        },
        "sealed_verification": {},
    }

    for task, slot in (("lipophilicity", 10), ("esol", 11), ("freesolv", 12)):
        world = eng.ChemWorld(task)
        p_uni, raw_uni = eng.predict_split(model, world.sealed, slot, use_cache=True)
        p_orig = world.base_sign * world.sealed.base_raw[:, world.target_head]
        m_uni = eng.compute_metrics(p_uni, world.sealed.y)
        m_orig = eng.compute_metrics(p_orig, world.sealed.y)
        boot = eng.paired_bootstrap(p_orig, p_uni, world.sealed.y, world.sealed.scaffolds)

        rs_195 = []
        max_abs_195 = 0.0
        for j in range(199):
            if j in (10, 11, 12, 13):
                continue
            b = world.sealed.base_raw[:, j]
            e = raw_uni[:, j]
            if b.std() < 1e-8:
                continue
            rs_195.append(float(np.corrcoef(b, e)[0, 1]))
            max_abs_195 = max(max_abs_195, float(np.max(np.abs(b - e))))

        report["sealed_verification"][task] = {
            "slot": slot,
            "n_sealed": int(len(world.sealed.y)),
            "n_scaffolds": int(len(set(world.sealed.scaffolds))),
            "base_metrics": m_orig,
            "unified_metrics": m_uni,
            "scaffold_bootstrap": boot["scaffold_cluster_paired"],
            "active_195_heads_mean_r": round(float(np.mean(rs_195)), 6),
            "active_195_heads_min_r": round(float(np.min(rs_195)), 6),
            "active_195_heads_max_abs_diff": round(max_abs_195, 6),
            "D_col_195": round(max(0.0, 1.0 - float(np.mean(rs_195))), 6),
        }
        print(f"[{variant:7s}] {task:13s} -> ch {slot}: r={m_uni['r']:.4f} (orig {m_orig['r']:.4f})  rho={m_uni['rho']:.4f}  RMSE={m_uni['rmse']:.3f}  195h mean_r={np.mean(rs_195):.6f}  min_r={min(rs_195):.6f}  max_diff={max_abs_195:.2e}")

        if task == "lipophilicity":
            parity_smiles = world.sealed.smiles[:40]
            parity_pred_ch10 = p_uni[:40]

    save_hf_checkpoint(model, out_dir)
    np.savez(
        out_dir / "parity_40.npz",
        smiles=np.array(parity_smiles, dtype=object),
        pred=parity_pred_ch10,
        target_head=np.int64(10),
    )
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {out_dir.name} ({chg_f:,}/{tot_f:,} params = {chg_f/tot_f*100:.4f}%)")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="zerocol", choices=["zerocol", "bypass"])
    ap.add_argument("--work-root", type=Path, default=None, help="WeightBench work root (or set WB_WORK_ROOT)")
    args = ap.parse_args()
    build_variant(args.variant, work_root=args.work_root)


if __name__ == "__main__":
    main()
