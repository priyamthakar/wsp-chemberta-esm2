"""Direct tensor-level mechanistic ablation of ChemBERTa Lipophilicity edits (`wb_c1_s3` and `wb_c1_s2`).

Quantifies the two mechanistic constructions analyzed in Section 3.2:
  - Decomposes the edited `regression.out_proj.weight[112]` vector relative to the base MolLogP anchor
    into (a) the 3D pretrained carboxylic-acid descriptor row subspace span(W_base[122], W_base[123], W_base[114])
    (fr_COO / fr_COO2 / fr_Al_COO) and (b) its orthogonal complement.
  - For `wb_c1_s2`, also isolates the 8-neuron dead-neuron ReLU-quad clamping bypass
    (`DEAD_NEURONS_C1 = [373, 217, 70, 16, 293, 90, 331, 146]`) from the row-112 edit.
  - Evaluates all ablated checkpoints on the 840 original sealed Lipophilicity compounds stratified into
    carboxylic acids (n=63), basic amines excluding acids (n=505), and neutrals (n=272), with 2,000-draw
    paired scaffold-cluster bootstrap 95% CIs on acid MAE and overall sealed Pearson r.

Writes:
  - paper/jcim/v3/audit/chem_acid_ablation.json
  - paper/jcim/v3/audit/chem_acid_ablation.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy.stats import pearsonr

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chem_wsp"))

from wb_paths import resolve_edited_weights  # noqa: E402
import engine as eng  # noqa: E402
from model_core import batched_predict, load_base_model  # noqa: E402

ACID_CHANNELS = [122, 123, 114]  # fr_COO, fr_COO2, fr_Al_COO
DEAD_NEURONS_C1 = [373, 217, 70, 16, 293, 90, 331, 146]
TARGET_CH = 112


def orthonormal_basis(vecs: np.ndarray) -> np.ndarray:
    """Return orthonormal rows Q (k, d) spanning the rows of `vecs`."""
    q, _ = np.linalg.qr(vecs.T)
    return q.T


def paired_scaf_boot(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, scafs: list[str], mask: np.ndarray | None = None, n_boot: int = 2000, seed: int = 20261126) -> dict:
    """Paired scaffold-cluster bootstrap of (b - a) for Pearson r and MAE."""
    if mask is not None:
        p_a, p_b, y = p_a[mask], p_b[mask], y[mask]
        scafs = [s for s, m in zip(scafs, mask) if m]
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scafs):
        groups.setdefault(s, []).append(i)
    clusters = list(groups.values())
    n_c = len(clusters)
    rng = np.random.default_rng(seed)

    pt_r = float(pearsonr(p_b, y)[0] - pearsonr(p_a, y)[0])
    pt_mae = float(np.mean(np.abs(p_b - y)) - np.mean(np.abs(p_a - y)))
    pt_mse_bias = float(np.mean(p_b - y) - np.mean(p_a - y))
    drs, dmaes = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_c, n_c)
        ii = np.array([row for c in pick for row in clusters[c]], dtype=int)
        if np.std(p_a[ii]) > 1e-12 and np.std(p_b[ii]) > 1e-12:
            drs.append(float(pearsonr(p_b[ii], y[ii])[0] - pearsonr(p_a[ii], y[ii])[0]))
        dmaes.append(float(np.mean(np.abs(p_b[ii] - y[ii])) - np.mean(np.abs(p_a[ii] - y[ii]))))
    return {
        "n": int(len(y)),
        "n_scaffolds": int(n_c),
        "delta_r": {"point": round(pt_r, 4), "ci95": [round(float(np.percentile(drs, 2.5)), 4), round(float(np.percentile(drs, 97.5)), 4)]},
        "delta_mae": {"point": round(pt_mae, 4), "ci95": [round(float(np.percentile(dmaes, 2.5)), 4), round(float(np.percentile(dmaes, 97.5)), 4)]},
        "delta_mean_signed_err": round(pt_mse_bias, 4),
    }


def eval_variant(sd: dict[str, torch.Tensor], world: eng.ChemWorld, masks: dict[str, np.ndarray], device: torch.device) -> tuple[np.ndarray, dict]:
    m = load_base_model(device=device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    raw, _, _, _ = batched_predict(m, world.sealed.input_ids, world.sealed.attention_mask, cached_cls=world.sealed.base_cls)
    pred = raw[:, TARGET_CH].astype(np.float64)
    y = world.sealed.y.astype(np.float64)
    out = {
        "overall_r": round(float(pearsonr(pred, y)[0]), 4),
        "overall_rmse": round(float(np.sqrt(np.mean((pred - y) ** 2))), 4),
        "overall_mae": round(float(np.mean(np.abs(pred - y))), 4),
        "classes": {},
    }
    for cname, mask in masks.items():
        err = pred[mask] - y[mask]
        out["classes"][cname] = {
            "n": int(mask.sum()),
            "mean_signed_error": round(float(err.mean()), 4),
            "mae": round(float(np.abs(err).mean()), 4),
            "r": round(float(pearsonr(pred[mask], y[mask])[0]), 4),
        }
    return pred, out


def main() -> None:
    device = torch.device("cpu")
    world = eng.ChemWorld("lipophilicity")
    base_model = load_base_model(device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # Stratify original sealed Lipophilicity compounds (identical SMARTS to Section 2.1 / Table 4)
    acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    base_pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]")
    mols = [Chem.MolFromSmiles(s) for s in world.sealed.smiles]
    is_acid = np.array([bool(m and m.HasSubstructMatch(acid_pat)) for m in mols], dtype=bool)
    is_base = np.array([bool(m and m.HasSubstructMatch(base_pat)) for m in mols], dtype=bool) & (~is_acid)
    is_neut = (~is_acid) & (~is_base)
    masks = {"acids": is_acid, "bases": is_base, "neutrals": is_neut}
    assert int(is_acid.sum()) == 63 and int(is_base.sum()) == 505 and int(is_neut.sum()) == 272

    W_base = base_sd["regression.out_proj.weight"].float().numpy().astype(np.float64)
    w112_base = W_base[TARGET_CH]
    W_acid_rows = W_base[ACID_CHANNELS]  # (3, 384)
    w_acid_mean = W_acid_rows.mean(axis=0)
    Q_acid = orthonormal_basis(W_acid_rows)  # (3, 384)

    # Also build combined 4D basis [w112_base, W_acid_rows] to isolate pure acid-channel component orthogonal to w112_base
    w112_unit = w112_base / np.linalg.norm(w112_base)
    W_acid_orth_to_base = W_acid_rows - np.outer(W_acid_rows @ w112_unit, w112_unit)
    Q_acid_orth = orthonormal_basis(W_acid_orth_to_base)  # (3, 384), orthogonal to w112_base!

    pred_base, res_base = eval_variant(base_sd, world, masks, device)
    results: dict = {
        "protocol": "Direct tensor-level ablation of ChemBERTa Lipophilicity edits on 840 original sealed scaffolds (2,000 paired scaffold-cluster bootstrap draws)",
        "acid_channels": ACID_CHANNELS,
        "dead_neurons_c1": DEAD_NEURONS_C1,
        "base": res_base,
        "runs": {},
    }

    for run_id in ("wb_c1_s3", "wb_c1_s2"):
        w_path = resolve_edited_weights(run_id)
        ed_sd = torch.load(w_path, map_location="cpu", weights_only=True)
        w112_ed = ed_sd["regression.out_proj.weight"][TARGET_CH].float().numpy().astype(np.float64)

        # For s2, hold the 8 dead-neuron bypass coordinates strictly fixed so the acid-subspace projection
        # acts purely inside the 376-d active coordinate subspace (375-d after anchor removal).
        active_mask = np.ones(384, dtype=bool)
        if run_id == "wb_c1_s2":
            active_mask[DEAD_NEURONS_C1] = False

        w112_act = w112_base[active_mask]
        u_act = w112_act / np.linalg.norm(w112_act)
        W_acid_act = W_acid_rows[:, active_mask]
        W_acid_act_orth = W_acid_act - np.outer(W_acid_act @ u_act, u_act)
        Q_acid_act = orthonormal_basis(W_acid_act_orth)  # (3, n_active), orthogonal to w112_act and zero on bypass coords

        # Compute optimal scalar anchor projection a0 along w112_base (on active coordinates)
        a0 = float(np.dot(w112_ed[active_mask], w112_act) / np.dot(w112_act, w112_act))
        dw_act = w112_ed[active_mask] - a0 * w112_act

        # Exact orthogonal decomposition of dw_act into acid-channel subspace (strictly inside active coords)
        delta_acid_act = (dw_act @ Q_acid_act.T) @ Q_acid_act
        frac_l2_sq_acid = float(np.dot(delta_acid_act, delta_acid_act) / max(1e-12, np.dot(dw_act, dw_act)))
        w_acid_mean_act = w_acid_mean[active_mask]
        cos_delta_acid_mean = float(np.dot(dw_act, w_acid_mean_act) / (np.linalg.norm(dw_act) * np.linalg.norm(w_acid_mean_act) + 1e-12))
        eff_dim = int(active_mask.sum()) - 1  # 383 for s3; 375 for s2 (8 bypass coords held fixed)

        # Construct ablated state dicts
        # (1) Full edited checkpoint
        pred_full, res_full = eval_variant(ed_sd, world, masks, device)

        # (2) Remove acid-channel subspace projection from row 112 (active coords only; bypass coords strictly fixed)
        sd_no_acid = {k: v.clone() for k, v in ed_sd.items()}
        w_no_acid = w112_ed.copy()
        w_no_acid[active_mask] -= delta_acid_act
        sd_no_acid["regression.out_proj.weight"][TARGET_CH] = torch.tensor(w_no_acid, dtype=base_sd["regression.out_proj.weight"].dtype)
        pred_no_acid, res_no_acid = eval_variant(sd_no_acid, world, masks, device)

        # (3) Anchor + acid-channel subspace ONLY (no other residual directions, no dead-neuron bypass)
        sd_acid_only = {k: v.clone() for k, v in base_sd.items()}
        w_acid_only = w112_base.copy()
        w_acid_only[active_mask] = a0 * w112_act + delta_acid_act
        sd_acid_only["regression.out_proj.weight"][TARGET_CH] = torch.tensor(w_acid_only, dtype=base_sd["regression.out_proj.weight"].dtype)
        sd_acid_only["regression.out_proj.bias"][TARGET_CH] = ed_sd["regression.out_proj.bias"][TARGET_CH].clone()
        pred_acid_only, res_acid_only = eval_variant(sd_acid_only, world, masks, device)

        # (4) Calibrated anchor ONLY (same a0 and bias, zero acid or other directional edits)
        sd_anchor_only = {k: v.clone() for k, v in base_sd.items()}
        w_anchor_only = w112_base.copy()
        w_anchor_only[active_mask] = a0 * w112_act
        sd_anchor_only["regression.out_proj.weight"][TARGET_CH] = torch.tensor(w_anchor_only, dtype=base_sd["regression.out_proj.weight"].dtype)
        sd_anchor_only["regression.out_proj.bias"][TARGET_CH] = ed_sd["regression.out_proj.bias"][TARGET_CH].clone()
        pred_anchor_only, res_anchor_only = eval_variant(sd_anchor_only, world, masks, device)

        run_rec = {
            "weights_path": str(w_path),
            "geometry": {
                "anchor_scale_a0": round(a0, 5),
                "delta_w_l2": round(float(np.linalg.norm(dw_act)), 5),
                "delta_acid_orth_l2": round(float(np.linalg.norm(delta_acid_act)), 5),
                "acid_subspace_energy_fraction": round(frac_l2_sq_acid, 5),
                "cos_delta_w_with_acid_mean_row": round(cos_delta_acid_mean, 5),
                "acid_subspace_dim": 3,
                "effective_residual_dim": eff_dim,
                "bypass_max_abs_shift": round(float(np.max(np.abs(w_no_acid[~active_mask] - w112_ed[~active_mask]))) if (~active_mask).any() else 0.0, 9),
                "random_3d_expected_fraction": round(3.0 / float(eff_dim), 5),
                "enrichment_over_random_3d": round(frac_l2_sq_acid / (3.0 / float(eff_dim)), 2),
            },
            "variants": {
                "full_edited": res_full,
                "minus_acid_subspace": res_no_acid,
                "anchor_plus_acid_only": res_acid_only,
                "anchor_only": res_anchor_only,
            },
            "paired_bootstrap": {
                "full_vs_minus_acid_overall": paired_scaf_boot(pred_no_acid, pred_full, world.sealed.y, world.sealed.scaffolds),
                "full_vs_minus_acid_on_acids": paired_scaf_boot(pred_no_acid, pred_full, world.sealed.y, world.sealed.scaffolds, mask=is_acid),
                "acid_only_vs_anchor_only_overall": paired_scaf_boot(pred_anchor_only, pred_acid_only, world.sealed.y, world.sealed.scaffolds),
                "acid_only_vs_anchor_only_on_acids": paired_scaf_boot(pred_anchor_only, pred_acid_only, world.sealed.y, world.sealed.scaffolds, mask=is_acid),
            },
        }

        # For wb_c1_s2, also isolate the 8-neuron dead-neuron clamping bypass vs row-112 linear edit
        if run_id == "wb_c1_s2":
            sd_no_bypass = {k: v.clone() for k, v in base_sd.items()}
            w_row_nobyp = ed_sd["regression.out_proj.weight"][TARGET_CH].clone()
            w_row_nobyp[DEAD_NEURONS_C1] = base_sd["regression.out_proj.weight"][TARGET_CH, DEAD_NEURONS_C1]
            sd_no_bypass["regression.out_proj.weight"][TARGET_CH] = w_row_nobyp
            sd_no_bypass["regression.out_proj.bias"][TARGET_CH] = ed_sd["regression.out_proj.bias"][TARGET_CH].clone()
            pred_no_byp, res_no_byp = eval_variant(sd_no_bypass, world, masks, device)
            run_rec["variants"]["row112_only_minus_bypass"] = res_no_byp
            run_rec["paired_bootstrap"]["full_vs_minus_bypass_overall"] = paired_scaf_boot(pred_no_byp, pred_full, world.sealed.y, world.sealed.scaffolds)
            run_rec["paired_bootstrap"]["full_vs_minus_bypass_on_acids"] = paired_scaf_boot(pred_no_byp, pred_full, world.sealed.y, world.sealed.scaffolds, mask=is_acid)

        results["runs"][run_id] = run_rec

    (HERE / "chem_acid_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = [
        "# ChemBERTa Lipophilicity Tensor-Level Acid-Channel & Bypass Ablation",
        "",
        "Direct tensor-level verification of the carboxylic-acid ionization subspace (`ch 122/123/114`: `fr_COO`, `fr_COO2`, `fr_Al_COO`) and the 8-neuron dead-neuron clamping bypass on the 840 original sealed Lipophilicity scaffolds (63 acids, 505 bases, 272 neutrals; 2,000-draw paired scaffold-cluster bootstrap).",
        "",
    ]
    for run_id, rec in results["runs"].items():
        g = rec["geometry"]
        pb = rec["paired_bootstrap"]
        md += [
            f"## `{run_id}`",
            "",
            f"- Anchor scale `a0`: `{g['anchor_scale_a0']}`; `cos(Δw_112, mean acid row)`: `{g['cos_delta_w_with_acid_mean_row']:+.4f}`",
            f"- Acid 3D subspace energy fraction of `||Δw_112||²`: **{g['acid_subspace_energy_fraction']*100:.2f}%** (`{g['enrichment_over_random_3d']:.1f}×` random 3D expectation of `{g['random_3d_expected_fraction']*100:.2f}%` in {g['effective_residual_dim']}D; bypass max shift `{g['bypass_max_abs_shift']:.1e}`)",
            f"- Adding acid subspace to calibrated anchor (`anchor_plus_acid_only` vs `anchor_only`): overall Δr = `{pb['acid_only_vs_anchor_only_overall']['delta_r']['point']:+.4f}` `{pb['acid_only_vs_anchor_only_overall']['delta_r']['ci95']}`; **acid MAE Δ = `{pb['acid_only_vs_anchor_only_on_acids']['delta_mae']['point']:+.4f}` `{pb['acid_only_vs_anchor_only_on_acids']['delta_mae']['ci95']}`**",
            f"- Removing acid subspace from full edit (`full` vs `minus_acid_subspace`): overall Δr = `{pb['full_vs_minus_acid_overall']['delta_r']['point']:+.4f}` `{pb['full_vs_minus_acid_overall']['delta_r']['ci95']}`; **acid MAE Δ = `{pb['full_vs_minus_acid_on_acids']['delta_mae']['point']:+.4f}` `{pb['full_vs_minus_acid_on_acids']['delta_mae']['ci95']}`**",
        ]
        if "full_vs_minus_bypass_overall" in pb:
            md.append(
                f"- Dead-neuron 8-unit clamping bypass (`full` vs `row112_only_minus_bypass`): overall Δr = `{pb['full_vs_minus_bypass_overall']['delta_r']['point']:+.4f}` `{pb['full_vs_minus_bypass_overall']['delta_r']['ci95']}`; acid MAE Δ = `{pb['full_vs_minus_bypass_on_acids']['delta_mae']['point']:+.4f}` `{pb['full_vs_minus_bypass_on_acids']['delta_mae']['ci95']}`"
            )
        md += [
            "",
            "| Variant | Overall r (RMSE) | Acids (n=63) MSErr / MAE | Bases (n=505) MSErr / MAE | Neutrals (n=272) MSErr / MAE |",
            "|---|---|---|---|---|",
        ]
        for vname, v in rec["variants"].items():
            ac, ba, ne = v["classes"]["acids"], v["classes"]["bases"], v["classes"]["neutrals"]
            md.append(
                f"| `{vname}` | {v['overall_r']:.4f} ({v['overall_rmse']:.3f}) | "
                f"{ac['mean_signed_error']:+.3f} / {ac['mae']:.3f} | "
                f"{ba['mean_signed_error']:+.3f} / {ba['mae']:.3f} | "
                f"{ne['mean_signed_error']:+.3f} / {ne['mae']:.3f} |"
            )
        md.append("")
    (HERE / "chem_acid_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
