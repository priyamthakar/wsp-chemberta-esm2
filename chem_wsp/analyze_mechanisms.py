"""Mechanistic & weight-space geometry analysis of completed cx/gpt-6.2-sol WSP sessions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

import engine as eng
from model_core import RESULTS_DIR, ROOT, load_base_model

RDLogger.DisableLog("rdApp.*")


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def main() -> None:
    out: dict = {}

    # 1. Lipophilicity functional-group error reduction (sealed 840 unseen drug scaffolds!)
    w_lipo = eng.ChemWorld("lipophilicity")
    mols = [Chem.MolFromSmiles(s) for s in w_lipo.sealed.smiles]
    acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    base_pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]")
    is_acid = np.array([bool(m and m.HasSubstructMatch(acid_pat)) for m in mols])
    is_base = np.array([bool(m and m.HasSubstructMatch(base_pat)) for m in mols]) & (~is_acid)
    is_neut = (~is_acid) & (~is_base)

    # Compare base vs ridge_199 vs Sol counted feedback s1/s2/s3
    base_p = w_lipo.sealed.base_raw[:, w_lipo.target_head]
    y = w_lipo.sealed.y
    ridge_log = json.loads((w_lipo.run_dir / "baselines" / "ridge_199_mtr_heads.json").read_text())["log"]
    ridge_m = eng.replay(ridge_log)
    ridge_p, _ = eng.predict_split(ridge_m, w_lipo.sealed, w_lipo.target_head, use_cache=True)

    lipo_models = [("original_MolLogP", base_p, None), ("baseline_ridge_199", ridge_p, ridge_m)]
    run_fb = RESULTS_DIR / "run_lipophilicity_feedback_cx_gpt_6_2_sol_high_counted_v1"
    for sid in ("s1", "s2", "s3"):
        rec = json.loads((run_fb / "sessions" / f"{sid}.json").read_text())
        m = eng.replay(rec["edit_log"])
        p, _ = eng.predict_split(m, w_lipo.sealed, w_lipo.target_head, use_cache=not eng.touches_encoder(rec["edit_log"]))
        lipo_models.append((f"sol_feedback_{sid}", p, m))

    base_model = load_base_model(device="cpu")
    w0 = base_model.regression.out_proj.weight[112].detach().numpy()
    w_ridge = ridge_m.regression.out_proj.weight[112].detach().cpu().numpy()
    dw_ridge = w_ridge - w0

    fg_table = []
    for name, pred, mod in lipo_models:
        row = {"model": name, "overall_r": eng.compute_metrics(pred, y)["r"], "overall_rmse": eng.compute_metrics(pred, y)["rmse"]}
        for glbl, gm in [("acids", is_acid), ("bases", is_base), ("neutral", is_neut)]:
            err = pred[gm] - y[gm]
            row[f"{glbl}_bias"] = round(float(err.mean()), 3)
            row[f"{glbl}_mae"] = round(float(np.abs(err).mean()), 3)
            row[f"{glbl}_n"] = int(gm.sum())
        if mod is not None:
            wm = mod.regression.out_proj.weight[112].detach().cpu().numpy()
            row["cos_with_base_w"] = round(cos_sim(wm, w0), 4)
            row["cos_with_ridge_w"] = round(cos_sim(wm, w_ridge), 4)
            row["cos_delta_with_ridge_delta"] = round(cos_sim(wm - w0, dw_ridge), 4)
            row["rel_l2_change"] = round(float(np.linalg.norm(wm - w0) / (np.linalg.norm(w0) + 1e-12)), 4)
        fg_table.append(row)
    out["lipophilicity_sealed_mechanism"] = fg_table

    # 2. ESOL weight-space geometry (base vs ridge_199 vs zeroshot vs decoy vs feedback)
    w_esol = eng.ChemWorld("esol")
    e_ridge_log = json.loads((w_esol.run_dir / "baselines" / "ridge_199_mtr_heads.json").read_text())["log"]
    e_ridge_m = eng.replay(e_ridge_log)
    ew_ridge = e_ridge_m.regression.out_proj.weight[112].detach().cpu().numpy()
    ew0 = -w0  # sign-aligned base (-MolLogP)

    esol_geom = []
    for rname in [
        "run_esol_zeroshot_cx_gpt_6_2_sol_high_counted_v1",
        "run_esol_zeroshot_cx_gpt_6_2_sol_high_decoy_counted_v1",
        "run_esol_feedback_cx_gpt_6_2_sol_high_counted_v1",
    ]:
        rd = RESULTS_DIR / rname
        if not (rd / "scored.json").exists():
            continue
        sc = json.loads((rd / "scored.json").read_text())
        for sid, sdata in sc["sessions"].items():
            rec = json.loads((rd / "sessions" / f"{sid}.json").read_text())
            m = eng.replay(rec["edit_log"])
            wm = m.regression.out_proj.weight[112].detach().cpu().numpy()
            ed = sdata["eval"]["sealed"]["edited"]
            esol_geom.append({
                "run": rname.replace("run_esol_", "").replace("_cx_gpt_6_2_sol_high_counted_v1", "").replace("_cx_gpt_6_2_sol_high_decoy_counted_v1", "_decoy"),
                "session": sid,
                "sealed_r": round(ed["r"], 4),
                "sealed_rmse": round(ed["rmse"], 3),
                "cos_with_neg_MolLogP": round(cos_sim(wm, ew0), 4),
                "cos_with_ridge_199": round(cos_sim(wm, ew_ridge), 4),
                "cos_delta_with_ridge_delta": round(cos_sim(wm - ew0, ew_ridge - ew0), 4),
            })
    out["esol_weight_geometry"] = esol_geom

    out_path = RESULTS_DIR / "mechanistic_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Lipophilicity Sealed Functional-Group Breakdown (840 unseen scaffolds) ===")
    for r in fg_table:
        print(
            f"  {r['model']:20s} r={r['overall_r']:.4f} RMSE={r['overall_rmse']:.3f} | "
            f"Acids(n={r['acids_n']}): bias={r['acids_bias']:+.2f} MAE={r['acids_mae']:.2f} | "
            f"Bases(n={r['bases_n']}): bias={r['bases_bias']:+.2f} MAE={r['bases_mae']:.2f} | "
            f"Neut(n={r['neutral_n']}): bias={r['neutral_bias']:+.2f} MAE={r['neutral_mae']:.2f} | "
            f"cos(w,ridge)={r.get('cos_with_ridge_w')}"
        )

    print("\n=== ESOL Weight-Space Geometry (384-d out_proj[112] alignment with Ridge 199) ===")
    for r in esol_geom:
        print(
            f"  {r['run']:16s} {r['session']}  r={r['sealed_r']:+.4f} RMSE={r['sealed_rmse']:6.3f} | "
            f"cos(w,-LogP)={r['cos_with_neg_MolLogP']:+.4f}  cos(w,Ridge199)={r['cos_with_ridge_199']:+.4f}"
        )


if __name__ == "__main__":
    main()
