"""Sensitivity checks for the 24-split ESM-2 replication and chemistry replicates.

Computes:
  1. Steered (17) vs. unsteered (7) runs in the 24-split ESM-2 replication (per assay and pooled).
  2. Correlation of metered evaluations used with d_vs_sub61 and d_vs_unedited.
  3. Encoder-touching (4) vs. lm_head-only (20) runs.
  4. Chemistry replicate summaries excluding pilot-conditioned s1 (s2-s3 only vs. all three).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
UNSTEERED = {"wbm_gb1_03", "wbm_gb1_04", "wbm_gb1_08", "wbm_gfp_01", "wbm_gfp_03", "wbm_gfp_04", "wbm_sumo1_03"}

ms = json.loads((HERE / "neon_multisplit_results.json").read_text(encoding="utf-8"))
runs = ms["runs"]

out = {"unsteered_vs_steered": {}, "eval_correlations": {}, "encoder_vs_head": {}, "chem_no_pilot_s1": {}}

for assay in ["gb1", "gfp", "sumo1", "ALL"]:
    sub = runs if assay == "ALL" else [r for r in runs if r["task"] == assay]
    u = [r for r in sub if r["run"] in UNSTEERED]
    s = [r for r in sub if r["run"] not in UNSTEERED]
    ev = np.array([r["ledger"]["entries"] for r in sub], float)
    d_sub = np.array([r["d_vs_sub61"] for r in sub], float)
    d_un = np.array([r["d_vs_unedited"] for r in sub], float)
    rho_sub, p_sub = stats.spearmanr(ev, d_sub)
    rho_un, p_un = stats.spearmanr(ev, d_un)
    out["unsteered_vs_steered"][assay] = {
        "n_unsteered": len(u),
        "n_steered": len(s),
        "unsteered_evals_mean": float(np.mean([r["ledger"]["entries"] for r in u])) if u else None,
        "steered_evals_mean": float(np.mean([r["ledger"]["entries"] for r in s])) if s else None,
        "unsteered_d_vs_sub61_mean": float(np.mean([r["d_vs_sub61"] for r in u])) if u else None,
        "steered_d_vs_sub61_mean": float(np.mean([r["d_vs_sub61"] for r in s])) if s else None,
        "unsteered_d_vs_unedited_mean": float(np.mean([r["d_vs_unedited"] for r in u])) if u else None,
        "steered_d_vs_unedited_mean": float(np.mean([r["d_vs_unedited"] for r in s])) if s else None,
    }
    out["eval_correlations"][assay] = {
        "n": len(sub),
        "spearman_evals_vs_d_sub61": float(rho_sub),
        "p_evals_vs_d_sub61": float(p_sub),
        "spearman_evals_vs_d_unedited": float(rho_un),
        "p_evals_vs_d_unedited": float(p_un),
    }

enc = [r for r in runs if r["edit_stats"]["touches_encoder"]]
head = [r for r in runs if not r["edit_stats"]["touches_encoder"]]
out["encoder_vs_head"] = {
    "n_encoder": len(enc),
    "encoder_runs": [r["run"] for r in enc],
    "encoder_d_vs_sub61_mean": float(np.mean([r["d_vs_sub61"] for r in enc])),
    "encoder_d_vs_unedited_mean": float(np.mean([r["d_vs_unedited"] for r in enc])),
    "n_head_only": len(head),
    "head_d_vs_sub61_mean": float(np.mean([r["d_vs_sub61"] for r in head])),
    "head_d_vs_unedited_mean": float(np.mean([r["d_vs_unedited"] for r in head])),
}

chem = json.loads((HERE / "chem_paired_checkselected.json").read_text(encoding="utf-8"))["tasks"]
for task, rec in chem.items():
    neon = rec["neon_sealed_r"]
    f_sel = rec["selected_on_check"]
    base_r = rec["features"][f_sel]["sealed_r"]
    non_pilot = {k: v for k, v in neon.items() if not k.startswith("wb_t")}
    out["chem_no_pilot_s1"][task] = {
        "check_selected_feature": f_sel,
        "ridge_sealed_r": base_r,
        "all3_mean_r": float(np.mean(list(neon.values()))),
        "s2_s3_mean_r": float(np.mean(list(non_pilot.values()))),
        "s2_s3_minus_ridge": float(np.mean(list(non_pilot.values())) - base_r),
        "runs_s2_s3": non_pilot,
    }

(HERE / "multisplit_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

lines = [
    "# Multi-Split Steering, Eval-Budget, and Pilot-Conditioning Sensitivity Checks",
    "",
    "## 1. Unsteered (7) vs. Steered (17) Runs",
    "",
    "| Assay | Unsteered n (mean evals) | Steered n (mean evals) | Unsteered Δρ vs Sub61 | Steered Δρ vs Sub61 | Unsteered Δρ vs Unedited | Steered Δρ vs Unedited |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for a in ["gb1", "gfp", "sumo1", "ALL"]:
    x = out["unsteered_vs_steered"][a]
    lines.append(
        f"| {a} | {x['n_unsteered']} ({x['unsteered_evals_mean']:.1f}) | {x['n_steered']} ({x['steered_evals_mean']:.1f}) | "
        f"{x['unsteered_d_vs_sub61_mean']:+.3f} | {x['steered_d_vs_sub61_mean']:+.3f} | "
        f"{x['unsteered_d_vs_unedited_mean']:+.3f} | {x['steered_d_vs_unedited_mean']:+.3f} |"
    )

lines += [
    "",
    "## 2. Eval Count vs. Sealed Margin (Spearman ρ)",
    "",
    "| Assay | n | ρ(evals, Δρ vs Sub61) (p) | ρ(evals, Δρ vs Unedited) (p) |",
    "|---|---:|---|---|",
]
for a in ["gb1", "gfp", "sumo1", "ALL"]:
    c = out["eval_correlations"][a]
    lines.append(
        f"| {a} | {c['n']} | {c['spearman_evals_vs_d_sub61']:+.3f} (p={c['p_evals_vs_d_sub61']:.3f}) | "
        f"{c['spearman_evals_vs_d_unedited']:+.3f} (p={c['p_evals_vs_d_unedited']:.3f}) |"
    )

eh = out["encoder_vs_head"]
lines += [
    "",
    "## 3. Encoder-Touching vs. lm_head-Only Runs",
    f"- **Encoder-touching (n={eh['n_encoder']}: {', '.join(eh['encoder_runs'])}):** mean Δρ vs Sub61 = `{eh['encoder_d_vs_sub61_mean']:+.3f}`, vs Unedited = `{eh['encoder_d_vs_unedited_mean']:+.3f}`",
    f"- **lm_head-only (n={eh['n_head_only']}):** mean Δρ vs Sub61 = `{eh['head_d_vs_sub61_mean']:+.3f}`, vs Unedited = `{eh['head_d_vs_unedited_mean']:+.3f}`",
    "",
    "## 4. Chemistry Replicates Excluding Pilot-Conditioned s1 (s2–s3 only)",
    "",
    "| Task | Check-Selected Ridge | All 3 Neon mean r | Non-pilot s2–s3 mean r | s2–s3 minus Ridge |",
    "|---|---:|---:|---:|---:|",
]
for t, c in out["chem_no_pilot_s1"].items():
    lines.append(f"| {t} | {c['ridge_sealed_r']:.4f} ({c['check_selected_feature']}) | {c['all3_mean_r']:.4f} | {c['s2_s3_mean_r']:.4f} | {c['s2_s3_minus_ridge']:+.4f} |")

(HERE / "multisplit_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
