"""Targeted baseline repair (zero LLM spend):
  1. Re-run Part 1 (GroupKFold CV Ridge across 24 ESM-2-8M splits + ESM-2-35M GB1)
     with widened alpha grid 1e-5..1e7 (eliminating lower-edge clipping on GB1 Ridge-320).
  2. Re-run ChemBERTa FT-L2SP across Lipophilicity, ESOL, and FreeSolv with
     check-MSE selection across 12 epochs and lr in {1e-4, 3e-4}, bs=32
     (eliminating the 1-epoch FreeSolv early-stop degeneracy).

Preserves the unchanged D-MPNN, Rich-Ridge, Rich-LGBM, FT-Head-Reg, and ESM Null-Space FT-Head
entries in paper/jcim/v3/audit/upgraded_comparators.json and regenerates upgraded_comparators.md.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "chem_wsp"))
sys.path.insert(0, str(ROOT / "bio_wsp"))

import engine as ceng  # noqa: E402
from model_core import load_base_model as load_chem_base  # noqa: E402
import upgraded_comparators as uc  # noqa: E402

DEVICE = uc.DEVICE


def rerun_ft_l2sp_all_tasks() -> dict[str, dict]:
    print("[repair] Re-running ChemBERTa FT-L2SP (12 epochs, bs=32, lr in {1e-4, 3e-4}, check-MSE selection)...", flush=True)
    out: dict[str, dict] = {}
    base_params = {k: v.detach().clone().to(DEVICE) for k, v in load_chem_base(device=DEVICE).named_parameters()}
    for task in ("lipophilicity", "esol", "freesolv"):
        world = ceng.ChemWorld(task)
        y_tr, y_ch, y_se = world.tune.y, world.check.y, world.sealed.y
        th, sgn = world.target_head, world.base_sign
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
        l2sp_curve = {}
        n = len(y_tr)
        for lam in (0.1, 1.0):
            best_mse, best_st, best_ep, best_lr = float("inf"), None, 0, None
            for lr in (1e-4, 3e-4):
                torch.manual_seed(20261125)
                m = load_chem_base(device=DEVICE)
                opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
                for ep in range(12):
                    m.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 32):
                        idx = perm[i : i + 32]
                        opt.zero_grad()
                        raw, _, _, _ = m(world.tune.input_ids[idx].to(DEVICE), world.tune.attention_mask[idx].to(DEVICE))
                        sp_pen = sum(((p - base_params[nm]) ** 2).sum() for nm, p in m.named_parameters())
                        loss = F.mse_loss(sgn * raw[:, th], y_tr_t[idx]) + lam * sp_pen / 1000.0
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                    m.eval()
                    raws = []
                    with torch.no_grad():
                        for i in range(0, len(y_ch), 128):
                            r_, _, _, _ = m(world.check.input_ids[i : i + 128].to(DEVICE), world.check.attention_mask[i : i + 128].to(DEVICE))
                            raws.append(r_.cpu().numpy())
                    pred_ch = sgn * np.vstack(raws)[:, th]
                    mse_ch = float(np.mean((pred_ch - y_ch) ** 2))
                    if mse_ch < best_mse:
                        best_mse, best_st, best_ep, best_lr = mse_ch, copy.deepcopy(m.state_dict()), ep + 1, lr
            m = load_chem_base(device=DEVICE)
            m.load_state_dict(best_st, strict=True)
            m.eval()
            raws = []
            with torch.no_grad():
                for i in range(0, len(y_se), 128):
                    r_, _, _, _ = m(world.sealed.input_ids[i : i + 128].to(DEVICE), world.sealed.attention_mask[i : i + 128].to(DEVICE))
                    raws.append(r_.cpu().numpy())
            raw_se = np.vstack(raws)
            p_sp = sgn * raw_se[:, th]
            pres_sp = ceng.preservation_score(raw_se, world.sealed.base_raw, th)
            l2sp_curve[str(lam)] = {
                "lr": best_lr,
                "ep": best_ep,
                "r": round(float(pearsonr(p_sp, y_se)[0]), 4),
                "rmse": round(float(np.sqrt(np.mean((p_sp - y_se) ** 2))), 4),
                "D_col": round(float(1.0 - pres_sp["mean_r_vs_base"]), 6),
                "min_r": round(float(pres_sp["min_r_vs_base"]), 4),
            }
        out[task] = l2sp_curve
        print(
            f"  {task:13s}: L2SP(0.1) r={l2sp_curve['0.1']['r']:.4f} RMSE={l2sp_curve['0.1']['rmse']:.3f} D_col={l2sp_curve['0.1']['D_col']:.4f} min_r={l2sp_curve['0.1']['min_r']:.3f} (ep={l2sp_curve['0.1']['ep']}, lr={l2sp_curve['0.1']['lr']}) | "
            f"L2SP(1.0) r={l2sp_curve['1.0']['r']:.4f} RMSE={l2sp_curve['1.0']['rmse']:.3f} D_col={l2sp_curve['1.0']['D_col']:.4f} min_r={l2sp_curve['1.0']['min_r']:.3f} (ep={l2sp_curve['1.0']['ep']}, lr={l2sp_curve['1.0']['lr']})",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.time()
    json_path = HERE / "upgraded_comparators.json"
    existing = json.loads(json_path.read_text(encoding="utf-8"))

    esm_ridge = uc.run_widened_esm_ridge()
    gb1_edge_hits = sum(
        1 for r in esm_ridge["runs"]
        if r["task"] == "gb1" and r["alpha_cv_320"] <= float(uc.WIDE_ALPHAS[0]) * 1.01
    )
    print(f"  GB1 GroupCV Ridge-320 lower-edge hits (alpha={uc.WIDE_ALPHAS[0]}): {gb1_edge_hits}/8", flush=True)

    l2sp_repaired = rerun_ft_l2sp_all_tasks()
    for task, curve in l2sp_repaired.items():
        existing["chem_rich_and_constrained_ft"][task]["chemberta_ft_l2sp"] = curve

    existing["widened_esm_ridge"] = esm_ridge
    existing["repair_wall_s"] = round(time.time() - t0, 1)
    existing["wide_alpha_grid"] = [float(uc.WIDE_ALPHAS[0]), float(uc.WIDE_ALPHAS[-1]), int(len(uc.WIDE_ALPHAS))]
    json_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    chem_rich = existing["chem_rich_and_constrained_ft"]
    esm_ns = existing["esm_nullspace_ft"]
    md = [
        "# Upgraded Non-Strawman Comparators (Zero LLM Spend)",
        "",
        "## 1. Widened-Grid 5-Fold GroupKFold CV Ridge on 24 ESM-2-8M Splits (α ∈ 10⁻⁵..10⁷, 25 log points)",
        "",
        "| Assay | Neon − GroupCV Ridge-Sub61 (95% CI; Holm p; wins) | Neon − GroupCV Ridge-320 (95% CI; Holm p; wins) |",
        "|---|---|---|",
    ]
    for t in ("gb1", "gfp", "sumo1"):
        s1 = esm_ridge["vs_cv_sub61"][t]
        s2 = esm_ridge["vs_cv_320"][t]
        md.append(
            f"| {t} | {s1['mean_d']:+.4f} [{s1['ci95'][0]:+.4f}, {s1['ci95'][1]:+.4f}]; p={s1['p_holm']:.4f} ({s1['wins']}/8) | "
            f"{s2['mean_d']:+.4f} [{s2['ci95'][0]:+.4f}, {s2['ci95'][1]:+.4f}]; p={s2['p_holm']:.4f} ({s2['wins']}/8) |"
        )
    md += [
        "",
        f"- GB1 GroupCV Ridge-320 lower-edge hits at α = 10⁻⁵: `{gb1_edge_hits}/8`.",
        f"- `wbm_gb1_02` Ridge-Sub61: original check-selected `{esm_ridge['wbm_gb1_02_check']['rho_orig_sub61']:.4f}` → GroupCV widened `{esm_ridge['wbm_gb1_02_check']['rho_cv_sub61']:.4f}` (α={esm_ridge['wbm_gb1_02_check']['alpha_cv_sub61']}).",
        f"- ESM-2-35M GB1 (`20261122`): GroupCV widened Ridge-Sub61 = `{esm_ridge['esm35m_gb1_s1']['rho_cv_sub61']:.4f}` (α={esm_ridge['esm35m_gb1_s1']['alpha_sub61']}), Ridge-480 = `{esm_ridge['esm35m_gb1_s1']['rho_cv_480']:.4f}` (α={esm_ridge['esm35m_gb1_s1']['alpha_480']}).",
        "",
        "## 2. Richer Cheminformatics (ECFP4-Count + 2D RDKit Desc, D-MPNN) & Constrained Fine-Tuning",
        "",
        "| Task | Rich-Ridge r (RMSE) | Rich-LGBM r (RMSE) | D-MPNN 3-seed r (RMSE) | FT-Head-Reg r (RMSE; D_col) | FT-L2SP λ=0.1 r (RMSE; D_col / min_r) | FT-L2SP λ=1.0 r (RMSE; D_col / min_r) |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in ("lipophilicity", "esol", "freesolv"):
        c = chem_rich[t]
        md.append(
            f"| {t} | {c['ecfp4_count_rdkit2d_ridge']['r']:.4f} ({c['ecfp4_count_rdkit2d_ridge']['rmse']:.3f}) | "
            f"{c['ecfp4_count_rdkit2d_lgbm']['r']:.4f} ({c['ecfp4_count_rdkit2d_lgbm']['rmse']:.3f}) | "
            f"{c['dmpnn_3seed']['r']:.4f} ({c['dmpnn_3seed']['rmse']:.3f}) | "
            f"{c['chemberta_ft_head_reg']['r']:.4f} ({c['chemberta_ft_head_reg']['rmse']:.3f}; {c['chemberta_ft_head_reg']['D_col']:.6f}) | "
            f"{c['chemberta_ft_l2sp']['0.1']['r']:.4f} ({c['chemberta_ft_l2sp']['0.1']['rmse']:.3f}; {c['chemberta_ft_l2sp']['0.1']['D_col']:.4f} / {c['chemberta_ft_l2sp']['0.1']['min_r']:.3f}) | "
            f"{c['chemberta_ft_l2sp']['1.0']['r']:.4f} ({c['chemberta_ft_l2sp']['1.0']['rmse']:.3f}; {c['chemberta_ft_l2sp']['1.0']['D_col']:.4f} / {c['chemberta_ft_l2sp']['1.0']['min_r']:.3f}) |"
        )
    md += [
        "",
        "## 3. ESM-2-8M Null-Space-Projected Gradient FT-Head (Original Splits)",
        "",
        "| Assay | NullSpace-FT-Head sealed ρ | Ref D_col | Held-out Comp D_col (mean / max) |",
        "|---|---:|---:|---|",
    ]
    for t in ("gb1", "gfp", "sumo1"):
        e = esm_ns[t]
        md.append(
            f"| {t} | {e['sealed_rho']:.4f} | {e['ref_collateral']['mean_D_col']:.6f} | "
            f"{e['comp_collateral']['mean_D_col']:.6f} / {e['comp_collateral']['max_D_col']:.6f} |"
        )
    (HERE / "upgraded_comparators.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Updated {json_path} and upgraded_comparators.md in {existing['repair_wall_s']}s")


if __name__ == "__main__":
    main()
