"""Draw the five v3 manuscript figures from raw audit records (no orange or red).

Figure 2: sealed Pearson r on ChemBERTa-77M-MTR (base, 30-eval search, best ECFP4, FT-L2SP,
          check-selected frozen Ridge, 3-seed D-MPNN, and the three Neon replicates).
Figure 3: change in sealed Spearman rho relative to unedited ESM-2-8M on the original splits
          (including third GB1 replicate wb_b1_s3), with 1,000-draw position-cluster 95% CIs.
Figure 4: 24-split ESM-2-8M replication (8 overlapping splits per assay): individual split
          margins, mean, and 95% t-interval vs Unedited, GroupCV Ridge-Sub61, and GroupCV Ridge-320.
Figure 5: masked-prediction collateral on the 75 visible reference positions vs unseen
          complementary positions for archived Neon edits alongside Null-Space-Projected Gradient FT-Head.
Figure 6: Phase-3 process-isolated validation — (a) multi-seed chemistry scaffold splits +
          shuffled-channel control; (b) 3 new ProteinGym families + shuffled-vocabulary GB1 control.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
AUDIT = ROOT / "paper" / "jcim" / "v3" / "audit"
OUT = ROOT / "paper" / "jcim" / "v3" / "figures"
OUT_CBC = ROOT / "paper" / "cbc" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
OUT_CBC.mkdir(parents=True, exist_ok=True)

nums = json.loads((AUDIT / "extracted_numbers.json").read_text(encoding="utf-8"))
mb = json.loads((ROOT / "chem_wsp/results/wb_matched_baselines.json").read_text(encoding="utf-8"))
std = json.loads((AUDIT / "standard_baselines_and_ft.json").read_text(encoding="utf-8"))
upg = json.loads((AUDIT / "upgraded_comparators.json").read_text(encoding="utf-8"))
chk = json.loads((AUDIT / "chem_paired_checkselected.json").read_text(encoding="utf-8"))
ms = json.loads((AUDIT / "neon_multisplit_results.json").read_text(encoding="utf-8"))
p3 = json.loads((AUDIT / "phase3_results.json").read_text(encoding="utf-8"))
b1_s3 = json.loads((ROOT / "bio_wsp/results/wb_b1_s3_neon_high_t3/scored.json").read_text(encoding="utf-8"))

GRAY, VIOLET, GREEN, BLUE, SLATE, CHARCOAL = "#6b7280", "#6f4e9c", "#009e73", "#0072b2", "#475569", "#1e293b"
TEAL = "#0f766e"
INK, MUTED, GRID = "#1f2328", "#59636e", "#e4e7eb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, stem):
    for out_dir in (OUT, OUT_CBC):
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2 (Chemistry)
tasks = [
    ("lipophilicity", "Lipophilicity", ["lipo_s1", "lipo_s2", "lipo_s3"], (0.46, 0.80)),
    ("esol", "ESOL", ["esol_s1", "esol_s2", "esol_s3"], (0.82, 0.97)),
    ("freesolv", "FreeSolv", ["free_s1", "free_s2", "free_s3"], (0.68, 0.96)),
]
rows = [
    "Unedited base",
    "Retro. best 30-eval search",
    "Retro. best binary ECFP4",
    "FT-L2SP (λ=1.0)",
    "Ridge (check-selected)",
    "D-MPNN (3-seed)",
    "Neon edits (zero col.)",
]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
for ax, (key, title, runs, xlim) in zip(axes, tasks):
    t = mb[key]
    comps = t["comparators"]
    best_search = max(
        (c["sealed"]["r"] if "sealed" in c else c["sealed_r_mean"])
        for k, c in comps.items()
        if k.startswith("bb_") and "backbone" not in k
    )
    base = t["r_base"]
    best_ecfp = max(
        std["chemistry"][key]["ecfp4_ridge"]["sealed"]["r"],
        std["chemistry"][key]["ecfp4_rf"]["sealed"]["r"],
        std["chemistry"][key]["ecfp4_xgb"]["sealed"]["r"],
    )
    ft_l2sp = upg["chem_rich_and_constrained_ft"][key]["chemberta_ft_l2sp"]["1.0"]["r"]
    dmpnn = upg["chem_rich_and_constrained_ft"][key]["dmpnn_3seed"]["r"]
    sel_feat = chk["tasks"][key]["selected_on_check"]
    ridge_sel = chk["tasks"][key]["features"][sel_feat]["sealed_r"]

    vals = [
        (base, GRAY, "o"),
        (best_search, VIOLET, "o"),
        (best_ecfp, SLATE, "s"),
        (ft_l2sp, CHARCOAL, "^"),
        (ridge_sel, GREEN, "D"),
        (dmpnn, TEAL, "P"),
    ]
    for i, (v, col, mk) in enumerate(vals):
        ax.plot(v, i, mk, ms=5.8, color=col, mec="white", mew=0.85, zorder=3)
        ax.annotate(f"{v:.3f}", (v, i), xytext=(0, 5.5), textcoords="offset points", ha="center", fontsize=6.1, color=MUTED)
    for j, run in enumerate(runs):
        ax.plot(nums["chem"][run]["r"], 6 + (j - 1) * 0.17, "o", ms=5.8, color=BLUE, mec="white", mew=0.85, zorder=3)
    mean_neon = np.mean([nums["chem"][r]["r"] for r in runs])
    ax.annotate(f"{mean_neon:.3f}", (mean_neon, 6), xytext=(0, 7.5), textcoords="offset points", ha="center", fontsize=6.1, color=BLUE)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, 6.7)
    ax.set_yticks(range(7))
    ax.set_yticklabels(rows)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("Sealed Pearson r")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)
fig.tight_layout(w_pad=0.9)
save(fig, "fig2_chemistry_sealed_r")


# ---------------------------------------------------------------- Figure 3 (ESM-2 Original Splits)
def ci(bdict):
    d = bdict.get("delta_rho", {})
    return d.get("point"), d.get("ci95")


panels = [
    ("gb1", "GB1", ["gb1_s1", "gb1_s2", "gb1_s3"]),
    ("gfp", "avGFP", ["gfp_s1", "gfp_s2", None]),
    ("sumo1", "SUMO1", ["sumo1_s1", "sumo1_s2", None]),
]
labels = ["Neon edit s1", "Neon edit s2", "Neon edit s3", "Ridge-320", "Ridge-Sub61", "30-eval search"]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), sharey=True)
for ax, (task, title, runs) in zip(axes, panels):
    b = json.loads((ROOT / f"bio_wsp/results/bio_wsp_{task}_v1/baselines_scored.json").read_text(encoding="utf-8"))
    entries = []
    for run in runs:
        if run is None:
            entries.append((None, None, BLUE))
        elif run == "gb1_s3":
            d = b1_s3["eval"]["sealed_bootstrap"]["delta_rho"]
            entries.append((d["point"], d["ci95"], BLUE))
        else:
            r = nums["bio"][run]
            entries.append((r["delta_rho"], r["delta_rho_ci"], BLUE))
    p, c = ci(b["ridge_ceiling"]["bootstrap"]); entries.append((p, c, GREEN))
    p, c = ci(b["ridge_sub61_ceiling"]["bootstrap"]) if "ridge_sub61_ceiling" in b else (None, None); entries.append((p, c, GREEN))
    p, c = ci(b["bb_random_bias_30"]["bootstrap"]); entries.append((p, c, VIOLET))
    for i, (pt, interval, col) in enumerate(entries):
        if pt is None:
            continue
        if interval:
            ax.plot(interval, [i, i], "-", color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(pt, i, "o", ms=6.2, color=col, mec="white", mew=0.9, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(6)); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel(r"$\Delta\rho$ from unedited base")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=2)
fig.tight_layout(w_pad=0.9)
save(fig, "fig3_esm2_delta_rho")


# ---------------------------------------------------------------- Figure 4 (24-split ESM-2 Replication)
ms_panels = [("gb1", "GB1 (8 splits)"), ("gfp", "avGFP (8 splits)"), ("sumo1", "SUMO1 (8 splits)")]
upg_runs = upg["widened_esm_ridge"]["runs"]
rng = np.random.default_rng(20261125)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
row_labels = ["Neon − Unedited", "Neon − Ridge-Sub61 (orig)", "Neon − GroupCV Sub61", "Neon − GroupCV 320"]
for ax, (task, title) in zip(axes, ms_panels):
    t_orig = [r for r in ms["runs"] if r["task"] == task]
    t_upg = [r for r in upg_runs if r["task"] == task]
    rows_spec = [
        ([r["d_vs_unedited"] for r in t_orig], ms["secondary_vs_unedited"][task], BLUE),
        ([r["d_vs_sub61"] for r in t_orig], ms["primary_vs_ridge_sub61"][task], GREEN),
        ([r["d_vs_cv_sub61"] for r in t_upg], upg["widened_esm_ridge"]["vs_cv_sub61"][task], TEAL),
        ([r["d_vs_cv_320"] for r in t_upg], upg["widened_esm_ridge"]["vs_cv_320"][task], VIOLET),
    ]
    for row_i, (vals, summ, col) in enumerate(rows_spec):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(vals, row_i + jitter, s=16, color=col, alpha=0.42, edgecolors="none", zorder=2)
        mean_d = summ["mean_d"]
        lo, hi = summ["ci95"]
        ax.plot([lo, hi], [row_i, row_i], "-", color=col, lw=2.0, solid_capstyle="round", zorder=3)
        ax.plot(mean_d, row_i, "D", ms=5.5, color=col, mec="white", mew=0.85, zorder=4)
        ax.annotate(f"{mean_d:+.3f}", (mean_d, row_i), xytext=(0, 7.5), textcoords="offset points", ha="center", fontsize=6.1, color=col, fontweight="bold")
    ax.axvline(0, color=MUTED, lw=0.85, ls="--")
    ax.set_yticks(range(4))
    ax.set_yticklabels(row_labels)
    ax.invert_yaxis()
    ax.set_ylim(3.65, -0.65)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel(r"Paired $\Delta\rho$ on sealed positions")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)
fig.tight_layout(w_pad=0.9)
save(fig, "fig4_esm2_multisplit")


# ---------------------------------------------------------------- Figure 5 (ESM-2 Collateral + Null-Space FT)
order = [
    ("gb1_s1", "GB1 edit 1", "gb1"),
    ("gb1_s2", "GB1 edit 2", "gb1"),
    ("gfp_s1", "avGFP edit 1", "gfp"),
    ("gfp_s2", "avGFP edit 2", "gfp"),
    ("sumo1_s1", "SUMO1 edit 1", "sumo1"),
    ("sumo1_s2", "SUMO1 edit 2", "sumo1"),
]
fig, ax = plt.subplots(figsize=(5.1, 2.95))
for i, (run, label, task_key) in enumerate(order):
    h = nums["heldout"][run]
    ref = nums["bio"][run]["D_col_reference_set"]
    ns_ft = upg["esm_nullspace_ft"][task_key]["comp_collateral"]["mean_D_col"]
    ax.plot(ref, i, "o", ms=6.2, color=GRAY, mec="white", mew=0.9, zorder=3, label="Reference set (75 visible positions)" if i == 0 else None)
    ax.plot(h["mean"], i, "s", ms=6.2, color=BLUE, mec="white", mew=0.9, zorder=3, label="Neon complementary positions (3-protein mean)" if i == 0 else None)
    ax.plot(h["max"], i, "D", ms=5.8, color=VIOLET, mec="white", mew=0.9, zorder=3, label="Neon complementary positions (worst protein)" if i == 0 else None)
    ax.plot(ns_ft, i, "^", ms=6.2, color=CHARCOAL, mec="white", mew=0.9, zorder=3, label="Null-Space FT-Head complementary (3-protein mean)" if i == 0 else None)
ax.set_yticks(range(len(order))); ax.set_yticklabels([x[1] for x in order]); ax.invert_yaxis()
ax.set_xlim(-0.002, 0.062)
ax.set_xlabel("Masked-prediction collateral (1 minus mean Pearson r)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=2)
ax.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.45, -0.21))
fig.tight_layout()
save(fig, "fig5_esm2_collateral")


# ---------------------------------------------------------------- Figure 6 (Phase-3 Multi-Seed, New Proteins & Controls)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))

# Panel (a): Chemistry multi-seed + shuffled-channel control
chem_order = [
    ("wbc_lipo_s201", "Lipo s201"),
    ("wbc_lipo_s202", "Lipo s202"),
    ("wbc_shuf_lipo", "Lipo ShufCh"),
    ("wbc_esol_s201", "ESOL s201"),
    ("wbc_esol_s202", "ESOL s202"),
    ("wbc_free_s201", "FreeSolv s201"),
    ("wbc_free_s202", "FreeSolv s202"),
]
c_map = {r["run_id"]: r for r in p3["chem"]}
for i, (rid, lbl) in enumerate(chem_order):
    r = c_map[rid]
    ax1.plot(r["r_unedited"], i, "o", ms=5.5, color=GRAY, mec="white", mew=0.8, zorder=2, label="Unedited" if i == 0 else None)
    ax1.plot(r["r_ecfp4_best"], i - 0.14, "s", ms=5.2, color=SLATE, mec="white", mew=0.8, zorder=3, label="Retro. best ECFP4" if i == 0 else None)
    ax1.plot(r["r_ridge_checksel"], i, "D", ms=5.5, color=GREEN, mec="white", mew=0.8, zorder=3, label="Check-sel Ridge" if i == 0 else None)
    ax1.plot(r["r_edited"], i + 0.08, "o", ms=6.0, color=BLUE, mec="white", mew=0.9, zorder=4, label="Neon WSP" if i == 0 else None)
ax1.set_yticks(range(len(chem_order))); ax1.set_yticklabels([x[1] for x in chem_order]); ax1.invert_yaxis()
ax1.set_xlabel("Sealed Pearson r")
ax1.set_title("(a) Multi-seed chemistry & shuffled channels", fontsize=8.3, color=INK, loc="left")
ax1.grid(axis="x", color=GRID, lw=0.6); ax1.set_axisbelow(True); ax1.tick_params(length=2)
ax1.legend(frameon=False, fontsize=6.4, loc="lower left")

# Panel (b): New ProteinGym families + shuffled-vocab GB1 control
bio_order = [
    ("wbm_shuf_gb1", "GB1 ShufVocab"),
    ("wbm_ccdb_01", "CCDB (Activity)"),
    ("wbm_nud15_01", "NUD15 (Expr.)"),
    ("wbm_esta_01", "ESTA (Stab.)"),
]
b_map = {r["run_id"]: r for r in p3["bio"]}
for i, (rid, lbl) in enumerate(bio_order):
    r = b_map[rid]
    ax2.plot(r["rho_unedited"], i - 0.18, "o", ms=5.4, color=GRAY, mec="white", mew=0.8, zorder=2, label="Unedited" if i == 0 else None)
    ax2.plot(r["rho_mean_sub_ctrl"], i - 0.09, "s", ms=5.0, color=SLATE, mec="white", mew=0.8, zorder=2, label="Mean-sub ctrl" if i == 0 else None)
    ax2.plot(r["rho_cv_sub61"], i, "D", ms=5.3, color=GREEN, mec="white", mew=0.8, zorder=3, label="GroupCV Sub61" if i == 0 else None)
    ax2.plot(r["rho_cv_320"], i + 0.09, "^", ms=5.4, color=VIOLET, mec="white", mew=0.8, zorder=3, label="GroupCV 320" if i == 0 else None)
    ax2.plot(r["rho_edited"], i + 0.18, "o", ms=6.0, color=BLUE, mec="white", mew=0.9, zorder=4, label="Neon WSP" if i == 0 else None)
ax2.axvline(0, color=MUTED, lw=0.8, ls="--")
ax2.set_yticks(range(len(bio_order))); ax2.set_yticklabels([x[1] for x in bio_order]); ax2.invert_yaxis()
ax2.set_xlabel(r"Sealed Spearman $\rho$")
ax2.set_title("(b) New protein families & shuffled vocab", fontsize=8.3, color=INK, loc="left")
ax2.grid(axis="x", color=GRID, lw=0.6); ax2.set_axisbelow(True); ax2.tick_params(length=2)
ax2.legend(frameon=False, fontsize=6.4, loc="lower right")

fig.tight_layout(w_pad=1.2)
save(fig, "fig6_phase3_generalization")

print("figures written to", OUT)
