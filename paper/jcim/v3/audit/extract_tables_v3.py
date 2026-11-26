"""Extract every number that the v3 manuscript tables report directly from run records.

Reads (never writes) chem_wsp/results/wb_v2_neon_*/scored.json, bio_wsp/results/bio_v2_neon_*/scored.json,
bio_wsp/results/bio_wsp_*_v1/baselines_scored.json, chem_wsp/results/wb_matched_baselines.json and
paper/jcim/HELDOUT_COLLATERAL_V2_2026-11-24.json. Writes paper/jcim/v3/audit/extracted_numbers.json.
Sample SD (ddof=1) is computed here from the per-run values; the repository's SUMMARY_STATS.json used ddof=0.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "extracted_numbers.json"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


chem_runs = {
    "lipo_s1": "wb_v2_neon_t1", "lipo_s2": "wb_v2_neon_c1_s2", "lipo_s3": "wb_v2_neon_c1_s3",
    "esol_s1": "wb_v2_neon_t2", "esol_s2": "wb_v2_neon_c2_s2", "esol_s3": "wb_v2_neon_c2_s3",
    "free_s1": "wb_v2_neon_t3", "free_s2": "wb_v2_neon_c3_s2", "free_s3": "wb_v2_neon_c3_s3",
    "ctrl_backbone": "wb_v2_neon_t4", "ctrl_perm_esol": "wb_v2_neon_p2_s1",
    "ctrl_perm_free": "wb_v2_neon_p3_s1", "ctrl_planted": "wb_v2_neon_syn_s1",
}
bio_runs = {
    "gb1_s1": "bio_v2_neon_gb1_s1", "gb1_s2": "bio_v2_neon_gb1_s2",
    "gfp_s1": "bio_v2_neon_gfp_s1", "gfp_s2": "bio_v2_neon_gfp_s2",
    "sumo1_s1": "bio_v2_neon_sumo1_s1", "sumo1_s2": "bio_v2_neon_sumo1_s2",
}

out: dict = {"chem": {}, "bio": {}, "bio_baselines": {}, "heldout": {}, "summary": {}}

for key, d in chem_runs.items():
    s = load(ROOT / "chem_wsp/results" / d / "scored.json")
    ev = s["eval"]["sealed"]
    boot = s["eval"]["sealed_bootstrap"]["scaffold_cluster_paired"]
    out["chem"][key] = {
        "dir": d, "evals": s["ledger"]["entries"], "tune": s["ledger"]["tune_evals"], "check": s["ledger"]["check_evals"],
        "matches_last_ledger": s["ledger"]["matches_last_ledger"],
        "changed": s["edit_stats"]["changed_params"], "l0_pct": round(100 * s["edit_stats"]["l0_fraction"], 4),
        "r": ev["edited"]["r"], "rho": ev["edited"]["rho"], "rmse": ev["edited"]["rmse"],
        "r_base": ev["original"]["r"], "rmse_base": ev["original"]["rmse"],
        "delta_r": boot["delta_r"]["point"], "delta_r_ci": boot["delta_r"]["ci95"], "n_scaffolds": boot["n_scaffolds"],
        "other_heads_min_r_sealed": ev["preservation"]["min_r_vs_base"],
        "other_heads_mean_r_sealed": ev["preservation"]["mean_r_vs_base"],
        "D_col": s["weightbench_score"]["D_col"], "S_WB": s["weightbench_score"]["S_WB"],
        "r_ridge_ceiling": s["weightbench_score"].get("r_ceiling"),
        "beats_reloc_p95": s["relocation_control"].get("beats_r_p95"),
    }

for key, d in bio_runs.items():
    s = load(ROOT / "bio_wsp/results" / d / "scored.json")
    ev = s["eval"]["sealed"]
    boot = s["eval"]["sealed_bootstrap"]
    out["bio"][key] = {
        "dir": d, "evals": s["ledger"]["entries"], "tune": s["ledger"]["tune_evals"], "check": s["ledger"]["check_evals"],
        "matches_last_ledger": s["ledger"]["matches_last_ledger"], "changed": s["edit_stats"]["changed_params"],
        "l0_pct": round(100 * s["edit_stats"]["l0_fraction"], 4),
        "rho": ev["edited"]["rho"] if "edited" in ev else None,
        "rho_base": s["weightbench_score"]["rho_base"], "r": ev["edited"]["r"] if "edited" in ev else None,
        "delta_rho": boot["delta_rho"]["point"], "delta_rho_ci": boot["delta_rho"]["ci95"], "n_positions": boot["n_positions"],
        "D_col_reference_set": s["weightbench_score"]["D_col"], "S_WB": s["weightbench_score"]["S_WB"],
        "dms_rho_drop_reference_set": s["preservation"]["mean_dms_rho_drop"],
        "beats_reloc_p95": s["relocation_control"].get("beats_rho_p95"),
    }

for task in ("gb1", "gfp", "sumo1"):
    b = load(ROOT / f"bio_wsp/results/bio_wsp_{task}_v1/baselines_scored.json")
    out["bio_baselines"][task] = {
        "base_rho": b["base_esm2_8m"]["sealed"]["rho"],
        "ridge320_rho": b["ridge_ceiling"]["sealed"]["rho"],
        "ridge_sub61_rho": b["ridge_sub61_ceiling"]["sealed"]["rho"],
        "bb_random_bias_30_rho": b["bb_random_bias_30"]["sealed"]["rho"],
        "bb_random_bias_30_D_col_ref": b["bb_random_bias_30"]["preservation"]["D_col"],
        "n_sealed_mutations": b["counts"]["sealed"]["n_muts"], "n_sealed_positions": b["counts"]["sealed"]["n_positions"],
        "n_tune_positions": b["counts"]["tune"]["n_positions"], "n_check_positions": b["counts"]["check"]["n_positions"],
    }

held = load(ROOT / "paper/jcim/HELDOUT_COLLATERAL_V2_2026-11-24.json")
for run, rec in held["runs"].items():
    cols = {p: v["mlm"]["reference_set_collateral"] for p, v in rec["heldout"].items()}
    out["heldout"][run] = {
        "per_protein_collateral": cols, "mean": sum(cols.values()) / len(cols), "max": max(cols.values()),
        "n_positions": {p: v["mlm"]["n_positions"] for p, v in rec["heldout"].items()},
        "n_mutations": {p: v["n_mutations"] for p, v in rec["heldout"].items()},
        "delta_rho": {p: v["delta_rho"] for p, v in rec["heldout"].items()},
    }

for task, keys, field in (("lipo", ["lipo_s1", "lipo_s2", "lipo_s3"], "r"), ("esol", ["esol_s1", "esol_s2", "esol_s3"], "r"),
                          ("free", ["free_s1", "free_s2", "free_s3"], "r")):
    for f in ("r", "rmse"):
        vals = [out["chem"][k][f] for k in keys]
        out["summary"][f"{task}_{f}"] = {"values": vals, "mean": st.mean(vals), "sd_pop": st.pstdev(vals), "sd_sample": st.stdev(vals)}
for task, keys in (("gb1", ["gb1_s1", "gb1_s2"]), ("gfp", ["gfp_s1", "gfp_s2"]), ("sumo1", ["sumo1_s1", "sumo1_s2"])):
    vals = [out["bio"][k]["rho"] for k in keys]
    out["summary"][f"{task}_rho"] = {"values": vals, "mean": st.mean(vals), "sd_pop": st.pstdev(vals), "sd_sample": st.stdev(vals)}

OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", OUT)
