"""Frozen Bioinformatics Weight-Space Programming (ESM-2-8M on ProteinGym v1.3) engine.

Benchmarks (100% benign open-access ProteinGym v1.3 single-substitution DMS assays):
  - pin1  : PIN1_HUMAN_Tsuboyama_2023_1I6C.csv (WW domain thermodynamic stability ddG, L=39)
  - calm1 : CALM1_HUMAN_Weile_2017.csv         (Calmodulin fitness, L=149)
  - gfp   : GFP_AEQVI_Sarkisyan_2016.csv       (avGFP fluorescence, L=238, single mutants)

Collateral preservation suite (unrelated benign proteins never seen during editing):
  - SUMO1_HUMAN_Weile_2017.csv (L=101)
  - UBC9_HUMAN_Weile_2017.csv  (L=159)
  - SPG1_STRSG_Olson_2014.csv  (GB1 single mutants)

Strict zero-overlap residue-position splits (60% tune / 20% check / 20% sealed) +
position-cluster paired bootstrap + matched 30-eval black-box baselines + supervised Ridge ceiling.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from esm_core import (
    AA20_IDS,
    BIO_DATA_DIR,
    BIO_RESULTS_DIR,
    VOCAB,
    Esm2MLM,
    encode_sequence,
    load_esm2_base,
    masked_marginal_position_logits,
)

SPLIT_SEED = 20261122
BOOTSTRAPS = 1000
ALPHA = -math.log(0.8) / 0.1
KAPPA = 0.1
BETA = 0.1
E_BUDGET = 30

BIO_TASKS = {
    "gb1": {
        "csv": "SPG1_STRSG_Olson_2014.csv",
        "dms_id": "SPG1_STRSG_Olson_2014",
        "property": "Protein G domain B1 IgG-binding stability",
    },
    "sumo1": {
        "csv": "SUMO1_HUMAN_Weile_2017.csv",
        "dms_id": "SUMO1_HUMAN_Weile_2017",
        "property": "SUMO1 organismal fitness",
    },
    "gfp": {
        "csv": "GFP_AEQVI_Sarkisyan_2016.csv",
        "dms_id": "GFP_AEQVI_Sarkisyan_2016",
        "property": "avGFP fluorescence activity",
    },
}

PRESERVATION_ASSAYS = [
    ("pin1", "PIN1_HUMAN_Tsuboyama_2023_1I6C.csv"),
    ("calm1", "CALM1_HUMAN_Weile_2017.csv"),
    ("ubc9", "UBC9_HUMAN_Weile_2017.csv"),
]

MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def load_single_mutant_assay(csv_path: Path, ref_csv: Path = BIO_DATA_DIR / "DMS_substitutions.csv") -> dict:
    """Parse single-point substitutions and exact wild-type sequence from a ProteinGym v1.3 CSV."""
    dms_id = csv_path.stem
    wt_seq = None
    if ref_csv.exists():
        with ref_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("DMS_id") == dms_id or row.get("DMS_filename") == csv_path.name:
                    wt_seq = row["target_seq"].strip()
                    break

    positions, wt_toks, mut_toks, scores, mut_names = [], [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        for row in reader:
            if "sequences" in cols and "labels" in cols:
                seq_mut = row["sequences"].strip()
                assert wt_seq is not None and len(seq_mut) == len(wt_seq), f"Length mismatch in {csv_path.name}"
                diffs = [(i + 1, wt_seq[i], seq_mut[i]) for i in range(len(wt_seq)) if seq_mut[i] != wt_seq[i]]
                if len(diffs) != 1:
                    continue
                pos, aa_wt, aa_mut = diffs[0]
                if aa_wt not in VOCAB or aa_mut not in VOCAB:
                    continue
                positions.append(pos)
                wt_toks.append(VOCAB[aa_wt])
                mut_toks.append(VOCAB[aa_mut])
                scores.append(float(row["labels"]))
                mut_names.append(f"{aa_wt}{pos}{aa_mut}")
            else:
                mut = row["mutant"].strip()
                if ":" in mut or ";" in mut:
                    continue  # single substitutions only
                m = MUT_RE.match(mut)
                if not m:
                    continue
                aa_wt, pos_s, aa_mut = m.group(1), m.group(2), m.group(3)
                pos = int(pos_s)
                seq_mut = row["mutated_sequence"].strip()
                if wt_seq is None:
                    wt_seq = seq_mut[: pos - 1] + aa_wt + seq_mut[pos:]
                if pos < 1 or pos > len(wt_seq) or wt_seq[pos - 1] != aa_wt:
                    continue
                positions.append(pos)
                wt_toks.append(VOCAB[aa_wt])
                mut_toks.append(VOCAB[aa_mut])
                scores.append(float(row["DMS_score"]))
                mut_names.append(mut)

    assert wt_seq is not None and len(positions) >= 100, f"Failed loading {csv_path}: n={len(positions)}"
    return {
        "dms_id": dms_id,
        "wt_seq": wt_seq,
        "wt_ids": encode_sequence(wt_seq),
        "positions": np.array(positions, dtype=np.int64),
        "wt_toks": np.array(wt_toks, dtype=np.int64),
        "mut_toks": np.array(mut_toks, dtype=np.int64),
        "y": np.array(scores, dtype=np.float64),
        "mutants": mut_names,
    }


def build_position_split(assay: dict, seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    """Strict zero-overlap residue-position split: 60% tune / 20% check / 20% sealed (100% deterministic)."""
    import zlib
    uniq_pos = np.array(sorted(set(assay["positions"].tolist())), dtype=np.int64)
    offset = zlib.crc32(assay["dms_id"].encode("utf-8")) % 10000
    rng = np.random.default_rng(seed + offset)
    perm = rng.permutation(uniq_pos)
    n_p = len(perm)
    n_tune = int(round(0.60 * n_p))
    n_check = int(round(0.20 * n_p))
    tune_p = set(perm[:n_tune].tolist())
    check_p = set(perm[n_tune : n_tune + n_check].tolist())
    sealed_p = set(perm[n_tune + n_check :].tolist())
    assert not (tune_p & check_p) and not (tune_p & sealed_p) and not (check_p & sealed_p)

    pos = assay["positions"]
    return {
        "tune": np.where(np.isin(pos, list(tune_p)))[0],
        "check": np.where(np.isin(pos, list(check_p)))[0],
        "sealed": np.where(np.isin(pos, list(sealed_p)))[0],
    }


def score_mutations_from_logprobs(
    log_probs: np.ndarray,
    uniq_positions: list[int],
    positions: np.ndarray,
    wt_toks: np.ndarray,
    mut_toks: np.ndarray,
) -> np.ndarray:
    pos_to_row = {p: i for i, p in enumerate(uniq_positions)}
    rows = np.array([pos_to_row[int(p)] for p in positions], dtype=np.int64)
    return (log_probs[rows, mut_toks] - log_probs[rows, wt_toks]).astype(np.float64)


def compute_bio_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    r = float(pearsonr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
    rho = float(spearmanr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
    # Scale-invariant calibrated RMSE (linear map from pred to y is NOT used for rho/r; raw RMSE also logged)
    mse = float(np.mean((pred - y) ** 2))
    return {
        "n": int(len(y)),
        "rho": round(rho, 5),
        "r": round(r, 5),
        "rmse_raw": round(float(np.sqrt(mse)), 5),
    }


def position_cluster_bootstrap(
    p0: np.ndarray,
    p1: np.ndarray,
    y: np.ndarray,
    positions: np.ndarray,
    n_boot: int = BOOTSTRAPS,
    seed: int = SPLIT_SEED,
) -> dict:
    """Paired cluster bootstrap resampling whole residue positions (zero-overlap generalization CI)."""
    rng = np.random.default_rng(seed)
    uniq_p = sorted(set(positions.tolist()))
    groups = [np.where(positions == p)[0] for p in uniq_p]
    G = len(groups)

    rho0 = float(spearmanr(p0, y)[0]) if np.std(p0) > 1e-12 else 0.0
    rho1 = float(spearmanr(p1, y)[0]) if np.std(p1) > 1e-12 else 0.0
    r0 = float(pearsonr(p0, y)[0]) if np.std(p0) > 1e-12 else 0.0
    r1 = float(pearsonr(p1, y)[0]) if np.std(p1) > 1e-12 else 0.0

    drhos, drs = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, G, size=G)
        idx = np.concatenate([groups[g] for g in pick])
        b_rho0 = float(spearmanr(p0[idx], y[idx])[0]) if np.std(p0[idx]) > 1e-12 else 0.0
        b_rho1 = float(spearmanr(p1[idx], y[idx])[0]) if np.std(p1[idx]) > 1e-12 else 0.0
        b_r0 = float(pearsonr(p0[idx], y[idx])[0]) if np.std(p0[idx]) > 1e-12 else 0.0
        b_r1 = float(pearsonr(p1[idx], y[idx])[0]) if np.std(p1[idx]) > 1e-12 else 0.0
        drhos.append(b_rho1 - b_rho0)
        drs.append(b_r1 - b_r0)
    return {
        "n_positions": G,
        "delta_rho": {
            "point": round(rho1 - rho0, 5),
            "ci95": [round(float(np.percentile(drhos, 2.5)), 5), round(float(np.percentile(drhos, 97.5)), 5)],
        },
        "delta_r": {
            "point": round(r1 - r0, 5),
            "ci95": [round(float(np.percentile(drs, 2.5)), 5), round(float(np.percentile(drs, 97.5)), 5)],
        },
    }


def build_preservation_suite(device: torch.device, max_pos_per_protein: int = 25) -> list[dict]:
    """Fixed unrelated-protein probe positions + DMS assays for collateral damage D_col."""
    base = load_esm2_base(device=device)
    rng = np.random.default_rng(SPLIT_SEED + 777)
    suite = []
    for short, fn in PRESERVATION_ASSAYS:
        p = BIO_DATA_DIR / fn
        if not p.exists():
            continue
        assay = load_single_mutant_assay(p)
        uniq = sorted(set(assay["positions"].tolist()))
        if len(uniq) > max_pos_per_protein:
            picked = sorted(rng.choice(uniq, size=max_pos_per_protein, replace=False).tolist())
        else:
            picked = uniq
        mask = np.isin(assay["positions"], picked)
        lp, _, _ = masked_marginal_position_logits(base, assay["wt_ids"], picked, device)
        base_pred = score_mutations_from_logprobs(
            lp, picked, assay["positions"][mask], assay["wt_toks"][mask], assay["mut_toks"][mask]
        )
        suite.append({
            "name": short,
            "wt_ids": assay["wt_ids"],
            "positions_uniq": picked,
            "mut_pos": assay["positions"][mask],
            "wt_toks": assay["wt_toks"][mask],
            "mut_toks": assay["mut_toks"][mask],
            "y": assay["y"][mask],
            "base_log_probs": lp.astype(np.float32),
            "base_dms_rho": round(float(spearmanr(base_pred, assay["y"][mask])[0]), 5),
        })
    return suite


def eval_preservation(model: Esm2MLM, suite: list[dict], device: torch.device) -> dict:
    """Measure collateral damage D_col across unrelated held-out proteins (MLM logp corr + DMS rho)."""
    mlm_rs = []
    dms_rhos = {}
    dms_drops = []
    for item in suite:
        lp, _, _ = masked_marginal_position_logits(model, item["wt_ids"], item["positions_uniq"], device)
        b_aa = item["base_log_probs"][:, AA20_IDS]
        e_aa = lp[:, AA20_IDS]
        for i in range(len(item["positions_uniq"])):
            r_i = float(np.corrcoef(b_aa[i], e_aa[i])[0, 1]) if np.std(e_aa[i]) > 1e-8 else 0.0
            mlm_rs.append(r_i)
        pred = score_mutations_from_logprobs(
            lp, item["positions_uniq"], item["mut_pos"], item["wt_toks"], item["mut_toks"]
        )
        rho_ed = float(spearmanr(pred, item["y"])[0]) if np.std(pred) > 1e-12 else 0.0
        dms_rhos[item["name"]] = {"base_rho": item["base_dms_rho"], "edited_rho": round(rho_ed, 5)}
        dms_drops.append(max(0.0, item["base_dms_rho"] - rho_ed))
    mean_mlm_r = float(np.mean(mlm_rs))
    return {
        "unrelated_mlm_mean_r": round(mean_mlm_r, 6),
        "unrelated_mlm_min_r": round(float(np.min(mlm_rs)), 6),
        "D_col": round(max(0.0, 1.0 - mean_mlm_r), 6),
        "unrelated_dms_rhos": dms_rhos,
        "mean_dms_rho_drop": round(float(np.mean(dms_drops)), 5),
    }


def fit_bio_baselines(task: str, device: torch.device) -> dict:
    """Freeze split, compute base ESM-2-8M, supervised Ridge ceiling, and 30-eval black-box search baselines."""
    spec = BIO_TASKS[task]
    assay = load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    splits = build_position_split(assay)
    base = load_esm2_base(device=device)
    pres_suite = build_preservation_suite(device=device)

    all_uniq = sorted(set(assay["positions"].tolist()))
    lp_all, hlm_all, hlast_all = masked_marginal_position_logits(base, assay["wt_ids"], all_uniq, device)
    pos_to_row = {p: i for i, p in enumerate(all_uniq)}

    # Base predictions per split
    split_data = {}
    for sname, idx in splits.items():
        p_s = assay["positions"][idx]
        wt_s = assay["wt_toks"][idx]
        mt_s = assay["mut_toks"][idx]
        y_s = assay["y"][idx]
        pred0 = score_mutations_from_logprobs(lp_all, all_uniq, p_s, wt_s, mt_s)
        rows_s = np.array([pos_to_row[int(p)] for p in p_s], dtype=np.int64)
        # Supervised feature matrix: [h_last(320), logp_20(20), onehot_wt(20), onehot_mut(20), base_ll_diff(1)]
        aa_map = {tok: j for j, tok in enumerate(AA20_IDS)}
        oh_wt = np.zeros((len(idx), 20), dtype=np.float32)
        oh_mt = np.zeros((len(idx), 20), dtype=np.float32)
        for ii, (w, m) in enumerate(zip(wt_s, mt_s)):
            oh_wt[ii, aa_map[int(w)]] = 1.0
            oh_mt[ii, aa_map[int(m)]] = 1.0
        X_s = np.hstack([hlast_all[rows_s], lp_all[rows_s][:, AA20_IDS], oh_wt, oh_mt, pred0[:, None]])
        X_sub = np.hstack([pred0[:, None], lp_all[rows_s][:, AA20_IDS], oh_wt, oh_mt])
        split_data[sname] = {"idx": idx, "pos": p_s, "wt": wt_s, "mt": mt_s, "y": y_s, "pred0": pred0, "X": X_s, "X_sub": X_sub}

    # 1a. Supervised Ridge-320 ceiling (standardized features, CV alpha on check)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best_ridge = None
    for alpha in (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(split_data["tune"]["X"], split_data["tune"]["y"])
        rho_chk = float(spearmanr(reg.predict(split_data["check"]["X"]), split_data["check"]["y"])[0])
        if best_ridge is None or rho_chk > best_ridge[0]:
            best_ridge = (rho_chk, alpha, reg)
    _, best_alpha, best_reg = best_ridge
    pred_ridge_sealed = best_reg.predict(split_data["sealed"]["X"])
    m_base_sealed = compute_bio_metrics(split_data["sealed"]["pred0"], split_data["sealed"]["y"])
    m_ridge_sealed = compute_bio_metrics(pred_ridge_sealed, split_data["sealed"]["y"])
    boot_ridge = position_cluster_bootstrap(
        split_data["sealed"]["pred0"], pred_ridge_sealed, split_data["sealed"]["y"], split_data["sealed"]["pos"]
    )

    # 1b. Supervised AA-Substitution + LogP Ridge-61 ceiling (position-invariant, avoids h_last position overfitting!)
    best_sub = None
    for alpha in (1.0, 10.0, 50.0, 200.0, 1000.0):
        reg_s = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(split_data["tune"]["X_sub"], split_data["tune"]["y"])
        rho_chk = float(spearmanr(reg_s.predict(split_data["check"]["X_sub"]), split_data["check"]["y"])[0])
        if best_sub is None or rho_chk > best_sub[0]:
            best_sub = (rho_chk, alpha, reg_s)
    _, best_sub_alpha, best_sub_reg = best_sub
    pred_sub_sealed = best_sub_reg.predict(split_data["sealed"]["X_sub"])
    m_sub_sealed = compute_bio_metrics(pred_sub_sealed, split_data["sealed"]["y"])
    boot_sub = position_cluster_bootstrap(
        split_data["sealed"]["pred0"], pred_sub_sealed, split_data["sealed"]["y"], split_data["sealed"]["pos"]
    )

    # 2. Few-shot Ridge curve (k=25, 50, 100, 250 mutations from tune)
    few_shot = {}
    rng_fs = np.random.default_rng(SPLIT_SEED)
    n_tune = len(split_data["tune"]["y"])
    for k in (25, 50, 100, 250):
        if k > n_tune:
            continue
        rhos_k = []
        for _ in range(10):
            sub = rng_fs.choice(n_tune, size=k, replace=False)
            reg_k = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)).fit(split_data["tune"]["X"][sub], split_data["tune"]["y"][sub])
            rhos_k.append(float(spearmanr(reg_k.predict(split_data["sealed"]["X"]), split_data["sealed"]["y"])[0]))
        few_shot[str(k)] = {"sealed_rho_mean": round(float(np.mean(rhos_k)), 4), "sealed_rho_sd": round(float(np.std(rhos_k)), 4)}

    # 3. 30-eval budget-matched black-box search on `lm_head.bias` (25 tune + 5 check)
    # Note: shifting lm_head.bias[a] shifts log_p(a_mut) - log_p(a_wt) by (db[a_mut] - db[a_wt])!
    # Also check D_col on unrelated proteins (bias shift doesn't change per-position correlation much if small).
    base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    rng_bb = np.random.default_rng(SPLIT_SEED + 30)
    tune_uniq = sorted(set(split_data["tune"]["pos"].tolist()))
    check_uniq = sorted(set(split_data["check"]["pos"].tolist()))
    sealed_uniq = sorted(set(split_data["sealed"]["pos"].tolist()))

    cands = []
    for _ in range(25):
        db = np.zeros(33, dtype=np.float32)
        db[AA20_IDS] = rng_bb.normal(0.0, 0.35, size=20).astype(np.float32)
        ed_sd = {k: v.clone() for k, v in base_sd.items()}
        ed_sd["lm_head.bias"] = base_sd["lm_head.bias"] + torch.from_numpy(db)
        base.load_state_dict(ed_sd, strict=True)
        lp_t, _, _ = masked_marginal_position_logits(base, assay["wt_ids"], tune_uniq, device)
        p_t = score_mutations_from_logprobs(lp_t, tune_uniq, split_data["tune"]["pos"], split_data["tune"]["wt"], split_data["tune"]["mt"])
        rho_t = float(spearmanr(p_t, split_data["tune"]["y"])[0])
        cands.append((rho_t, ed_sd))
    cands.sort(key=lambda x: x[0], reverse=True)
    best_bb = None
    for _, ed_sd in cands[:5]:
        base.load_state_dict(ed_sd, strict=True)
        lp_c, _, _ = masked_marginal_position_logits(base, assay["wt_ids"], check_uniq, device)
        p_c = score_mutations_from_logprobs(lp_c, check_uniq, split_data["check"]["pos"], split_data["check"]["wt"], split_data["check"]["mt"])
        rho_c = float(spearmanr(p_c, split_data["check"]["y"])[0])
        if best_bb is None or rho_c > best_bb[0]:
            best_bb = (rho_c, ed_sd)
    base.load_state_dict(best_bb[1], strict=True)
    lp_s, _, _ = masked_marginal_position_logits(base, assay["wt_ids"], sealed_uniq, device)
    p_bb_s = score_mutations_from_logprobs(lp_s, sealed_uniq, split_data["sealed"]["pos"], split_data["sealed"]["wt"], split_data["sealed"]["mt"])
    m_bb_s = compute_bio_metrics(p_bb_s, split_data["sealed"]["y"])
    pres_bb = eval_preservation(base, pres_suite, device)
    boot_bb = position_cluster_bootstrap(split_data["sealed"]["pred0"], p_bb_s, split_data["sealed"]["y"], split_data["sealed"]["pos"])

    rho_base = m_base_sealed["rho"]
    rho_ceil = max(m_ridge_sealed["rho"], m_sub_sealed["rho"], rho_base + 0.10)
    s_plus_bb = float(np.clip((m_bb_s["rho"] - rho_base) / max(1e-8, rho_ceil - rho_base), 0.0, 1.0))
    u_bb = 20.0 / sum(v.numel() for v in base_sd.values() if v.is_floating_point())
    swb_bb = float(s_plus_bb * math.exp(-ALPHA * pres_bb["D_col"]) * (1.0 - KAPPA * u_bb) * (1.0 - BETA * 1.0))

    run_dir = BIO_RESULTS_DIR / f"bio_wsp_{task}_v1"
    run_dir.mkdir(parents=True, exist_ok=True)
    split_json = {k: v.tolist() for k, v in splits.items()}
    (run_dir / "split.json").write_text(json.dumps(split_json, indent=2), encoding="utf-8")

    summary = {
        "task": task,
        "dms_id": spec["dms_id"],
        "property": spec["property"],
        "seq_len": len(assay["wt_seq"]),
        "counts": {
            s: {"n_muts": len(splits[s]), "n_positions": len(set(assay["positions"][splits[s]].tolist()))}
            for s in ("tune", "check", "sealed")
        },
        "base_esm2_8m": {
            "tune": compute_bio_metrics(split_data["tune"]["pred0"], split_data["tune"]["y"]),
            "check": compute_bio_metrics(split_data["check"]["pred0"], split_data["check"]["y"]),
            "sealed": m_base_sealed,
        },
        "ridge_ceiling": {
            "alpha": best_alpha,
            "sealed": m_ridge_sealed,
            "bootstrap": boot_ridge,
        },
        "ridge_sub61_ceiling": {
            "alpha": best_sub_alpha,
            "sealed": m_sub_sealed,
            "bootstrap": boot_sub,
        },
        "effective_rho_ceiling": round(rho_ceil, 5),
        "few_shot_ridge": few_shot,
        "bb_random_bias_30": {
            "evals": 30,
            "sealed": m_bb_s,
            "preservation": pres_bb,
            "bootstrap": boot_bb,
            "S_WB": round(swb_bb, 4),
            "S_plus": round(s_plus_bb, 4),
        },
        "preservation_base_rhos": {item["name"]: item["base_dms_rho"] for item in pres_suite},
    }
    (run_dir / "baselines_scored.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"=== Bio-WSP [{task}] ({spec['dms_id']}, L={len(assay['wt_seq'])}) ===")
    print(f"  Splits (muts/pos): tune={summary['counts']['tune']['n_muts']}/{summary['counts']['tune']['n_positions']}  check={summary['counts']['check']['n_muts']}/{summary['counts']['check']['n_positions']}  sealed={summary['counts']['sealed']['n_muts']}/{summary['counts']['sealed']['n_positions']}")
    print(f"  Base ESM2-8M sealed : rho={m_base_sealed['rho']:.4f}  r={m_base_sealed['r']:.4f}")
    print(f"  Ridge-320 sealed    : rho={m_ridge_sealed['rho']:.4f}  (drho={boot_ridge['delta_rho']['point']:+.4f} {boot_ridge['delta_rho']['ci95']})")
    print(f"  Ridge-Sub61 sealed  : rho={m_sub_sealed['rho']:.4f}  (drho={boot_sub['delta_rho']['point']:+.4f} {boot_sub['delta_rho']['ci95']})")
    print(f"  Effective rho_ceil  : {rho_ceil:.4f}  |  BB-Random-30 sealed: rho={m_bb_s['rho']:.4f}  D_col={pres_bb['D_col']:.5f}  S_WB={swb_bb:.4f}")
    return summary


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for t in ("gb1", "sumo1", "gfp"):
        fit_bio_baselines(t, dev)
