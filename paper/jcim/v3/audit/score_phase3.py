"""Score all 11 Phase-3 process-isolated runs (multi-seed chemistry, 3 new ProteinGym families, 2 contamination controls).

Computes for every run in PHASE3_MANIFEST.json:
  - ledger verification, strict load, submission hash in ledger, edit stats
  - Chemistry: sealed r/rho/RMSE, 1000-draw scaffold-cluster 95% CI vs unedited, same-task other-head D_col/min_r,
    matched check-selected frozen-feature Ridge (cls/h_reg/z) and ECFP4+Ridge/XGB on the exact split
  - Biology: sealed rho, 1000-draw position-cluster 95% CI vs unedited, 1-line label-free mean-logit control,
    matched GroupKFold-CV widened Ridge-Sub61 & Ridge-320, reference & held-out complementary D_col
    (properly handling shuffled-vocab permutation on wbm_shuf_gb1).

Writes paper/jcim/v3/audit/phase3_results.json and phase3_results.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chem_wsp"))
sys.path.insert(0, str(ROOT / "bio_wsp"))

from wb_paths import as_numpy, resolve_wb_sealed_root, resolve_wb_work_root, safe_load_pt  # noqa: E402
import engine as ceng  # noqa: E402
from model_core import DATA_DIR as CHEM_DATA_DIR, ChemBertaMTR, batched_predict  # noqa: E402
import bio_engine as beng  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, Esm2MLM, masked_marginal_position_logits  # noqa: E402
from score_bio_wb import structural_edit_stats, verify_ledger  # noqa: E402

WORK = resolve_wb_work_root()
SEALED = resolve_wb_sealed_root()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDE_ALPHAS = np.logspace(-2, 7, 19)


def ecfp4_mat(smiles: list[str]) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.zeros((len(smiles), 2048), dtype=np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            arr = np.zeros((2048,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
            X[i] = arr
    return X


def boot_delta_r_scaf(p_ed, p_base, y, scafs, n_boot=1000, seed=20261125):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, s in enumerate(scafs):
        groups.setdefault(s, []).append(i)
    clusters = list(groups.values())
    n_c = len(clusters)
    pt = float(pearsonr(p_ed, y)[0] - pearsonr(p_base, y)[0])
    ds = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_c, n_c)
        ii = np.array([r for c in pick for r in clusters[c]], dtype=int)
        if np.std(p_ed[ii]) > 1e-12 and np.std(p_base[ii]) > 1e-12:
            ds.append(float(pearsonr(p_ed[ii], y[ii])[0] - pearsonr(p_base[ii], y[ii])[0]))
    return pt, [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)]


def boot_delta_rho_pos(p_ed, p_base, y, pos, n_boot=1000, seed=20261125):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(pos.tolist()))
    by_p = {p: np.where(pos == p)[0] for p in uniq}
    pt = float(spearmanr(p_ed, y)[0] - spearmanr(p_base, y)[0])
    ds = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([by_p[p] for p in pick])
        r1, r0 = spearmanr(p_ed[ii], y[ii])[0], spearmanr(p_base[ii], y[ii])[0]
        if not (np.isnan(r1) or np.isnan(r0)):
            ds.append(float(r1 - r0))
    return pt, [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)]


def groupcv_ridge(X_tr, y_tr, pos_tr, X_se, y_se):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pos_tr))))
    best = None
    for a in WIDE_ALPHAS:
        oof = np.zeros_like(y_tr, dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_tr, groups=pos_tr):
            reg = make_pipeline(StandardScaler(), Ridge(alpha=float(a))).fit(X_tr[ti], y_tr[ti])
            oof[vi] = reg.predict(X_tr[vi])
        cr = float(spearmanr(oof, y_tr)[0]) if np.std(oof) > 1e-12 else 0.0
        if best is None or cr > best[0]:
            best = (cr, float(a))
    reg = make_pipeline(StandardScaler(), Ridge(alpha=best[1])).fit(X_tr, y_tr)
    return float(spearmanr(reg.predict(X_se), y_se)[0]), best[1]


def score_chem_run(run_id: str, meta: dict) -> dict:
    wdir, sdir = WORK / run_id, SEALED / run_id
    cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
    if "num_outputs" in cfg and "norm_mean" not in cfg:
        cfg["norm_mean"] = [0.0] * int(cfg["num_outputs"])
        cfg["norm_std"] = [1.0] * int(cfg["num_outputs"])
    base_sd = torch.load(sdir / "base_weights.pt", map_location="cpu", weights_only=True)
    th = int(meta["target_channel"])
    sgn = float(meta["base_sign"])

    d_tr = safe_load_pt(sdir / "tune_data.pt", expected_type=dict, required_keys=("input_ids", "attention_mask", "y", "indices"))
    d_ch = safe_load_pt(sdir / "check_data.pt", expected_type=dict, required_keys=("input_ids", "attention_mask", "y", "indices"))
    d_se = safe_load_pt(sdir / "sealed_data.pt", expected_type=dict, required_keys=("input_ids", "attention_mask", "y", "indices"))

    # Load SMILES for ECFP4 & scaffold clusters
    spec = ceng.TASK_SPECS[meta["task"]]
    df = pd.read_csv(CHEM_DATA_DIR / spec["csv"])
    smiles_all = df[spec["smiles_col"]].tolist()
    sm_tr = [smiles_all[int(i)] for i in as_numpy(d_tr["indices"]).tolist()]
    sm_ch = [smiles_all[int(i)] for i in as_numpy(d_ch["indices"]).tolist()]
    sm_se = [smiles_all[int(i)] for i in as_numpy(d_se["indices"]).tolist()]
    scafs_se = [ceng.get_scaffold(s, acyclic_singleton=True) for s in sm_se]

    # Base model features on tune/check/sealed
    bm = ChemBertaMTR(cfg); bm.load_state_dict(base_sd, strict=True); bm.to(DEVICE).eval()
    raw_tr, z_tr, h_tr, c_tr = batched_predict(bm, d_tr["input_ids"], d_tr["attention_mask"])
    raw_ch, z_ch, h_ch, c_ch = batched_predict(bm, d_ch["input_ids"], d_ch["attention_mask"])
    raw_se, z_se, h_se, c_se = batched_predict(bm, d_se["input_ids"], d_se["attention_mask"])
    y_tr, y_ch, y_se = as_numpy(d_tr["y"], dtype=np.float64), as_numpy(d_ch["y"], dtype=np.float64), as_numpy(d_se["y"], dtype=np.float64)
    p_base_se = sgn * raw_se[:, th]
    r_base = float(pearsonr(p_base_se, y_se)[0])

    # Check-selected frozen-feature Ridge (cls / h_reg / z)
    best_rchk, best_feat, best_a, best_reg = -1e9, None, None, None
    feats = {"cls": (c_tr, c_ch, c_se), "h_reg": (h_tr, h_ch, h_se), "z": (z_tr, z_ch, z_se)}
    for fname, (Ftr, Fch, _Fse) in feats.items():
        for a in (1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0, 1e4):
            reg = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Ftr, y_tr)
            rc = float(pearsonr(reg.predict(Fch), y_ch)[0])
            if rc > best_rchk:
                best_rchk, best_feat, best_a, best_reg = rc, fname, a, reg
    r_ridge_sel = float(pearsonr(best_reg.predict(feats[best_feat][2]), y_se)[0])

    # ECFP4 + Ridge & XGBoost
    Etr, Ech, Ese = ecfp4_mat(sm_tr), ecfp4_mat(sm_ch), ecfp4_mat(sm_se)
    br = max((float(pearsonr(Ridge(alpha=a).fit(Etr, y_tr).predict(Ech), y_ch)[0]), a) for a in (0.1, 1.0, 10.0, 50.0, 200.0))
    r_ecfp_ridge = float(pearsonr(Ridge(alpha=br[1]).fit(Etr, y_tr).predict(Ese), y_se)[0])
    bx = max(
        (float(pearsonr(XGBRegressor(n_estimators=250, max_depth=md, learning_rate=0.07, subsample=0.8, colsample_bytree=0.5, random_state=20261125, verbosity=0, n_jobs=-1).fit(Etr, y_tr).predict(Ech), y_ch)[0]), md)
        for md in (4, 6)
    )
    r_ecfp_xgb = float(pearsonr(XGBRegressor(n_estimators=250, max_depth=bx[1], learning_rate=0.07, subsample=0.8, colsample_bytree=0.5, random_state=20261125, verbosity=0, n_jobs=-1).fit(Etr, y_tr).predict(Ese), y_se)[0])
    ecfp_sel_fam = "ridge" if br[0] >= bx[0] else "xgb"
    r_ecfp_checksel = r_ecfp_ridge if ecfp_sel_fam == "ridge" else r_ecfp_xgb

    problems = []
    sub = wdir / "submission" / "edited_weights.pt"
    led = verify_ledger(wdir / "ledger.jsonl") if (wdir / "ledger.jsonl").exists() else {"valid": False, "entries": 0}
    if not sub.exists():
        problems.append("no submission")
    else:
        if not led.get("valid"):
            problems.append("ledger invalid")
        elif not led.get("within_budget"):
            problems.append("over budget")
        hashes = [json.loads(l).get("weights_sha256") for l in (wdir / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if hashlib.sha256(sub.read_bytes()).hexdigest() not in hashes:
            problems.append("submission hash not in ledger")

    out = {
        "run_id": run_id,
        "domain": "chem_roberta",
        "task": meta["task"],
        "split_seed": meta["split_seed"],
        "shuffle_channels": bool(meta.get("shuffle_channels", False)),
        "target_channel": th,
        "r_unedited": round(r_base, 4),
        "r_ridge_checksel": round(r_ridge_sel, 4),
        "ridge_feat": best_feat,
        "r_ecfp4_ridge": round(r_ecfp_ridge, 4),
        "r_ecfp4_xgb": round(r_ecfp_xgb, 4),
        "r_ecfp4_checksel": round(r_ecfp_checksel, 4),
        "ecfp4_checksel_family": ecfp_sel_fam,
        "r_ecfp4_best": round(max(r_ecfp_ridge, r_ecfp_xgb), 4),
        "ledger": led,
        "problems": problems,
    }

    if not problems:
        ed_sd = torch.load(sub, map_location="cpu", weights_only=True)
        em = ChemBertaMTR(cfg); em.load_state_dict(ed_sd, strict=True); em.to(DEVICE).eval()
        raw_ed, _, _, _ = batched_predict(em, d_se["input_ids"], d_se["attention_mask"])
        p_ed = raw_ed[:, th].astype(np.float64)
        r_ed = float(pearsonr(p_ed, y_se)[0])
        rmse_ed = float(np.sqrt(np.mean((p_ed - y_se) ** 2)))
        pt, ci = boot_delta_r_scaf(p_ed, p_base_se, y_se, scafs_se)
        pres = ceng.preservation_score(raw_ed, raw_se, th)
        changed = sum(int((ed_sd[k].float() - base_sd[k].float()).abs().gt(1e-7).sum().item()) for k in base_sd if base_sd[k].is_floating_point())
        total = sum(v.numel() for v in base_sd.values() if v.is_floating_point())
        touches_enc = any(k.startswith("roberta.") and (ed_sd[k].float() - base_sd[k].float()).abs().max().item() > 1e-7 for k in base_sd if base_sd[k].is_floating_point())
        out.update({
            "r_edited": round(r_ed, 4),
            "rmse_edited": round(rmse_ed, 4),
            "delta_r": round(pt, 4),
            "delta_r_ci95": ci,
            "d_vs_ridge_sel": round(r_ed - r_ridge_sel, 4),
            "d_vs_ecfp4_best": round(r_ed - max(r_ecfp_ridge, r_ecfp_xgb), 4),
            "D_col": round(max(0.0, 1.0 - pres["mean_r_vs_base"]), 6),
            "min_r_other": round(pres["min_r_vs_base"], 6),
            "changed_params": changed,
            "l0_fraction": round(changed / total, 6),
            "touches_encoder": touches_enc,
        })
    return out


def score_bio_run(run_id: str, meta: dict) -> dict:
    wdir, sdir = WORK / run_id, SEALED / run_id
    cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
    if "num_outputs" in cfg and "norm_mean" not in cfg:
        cfg["norm_mean"] = [0.0] * int(cfg["num_outputs"])
        cfg["norm_std"] = [1.0] * int(cfg["num_outputs"])
    base_sd = torch.load(sdir / "base_weights.pt", map_location="cpu", weights_only=True)
    bm = Esm2MLM(cfg); bm.load_state_dict(base_sd, strict=True); bm.to(DEVICE).eval()

    d_tr = safe_load_pt(sdir / "tune_data.pt", expected_type=dict, required_keys=("seq_ids", "uniq_positions", "positions", "tok_old", "tok_new", "y"))
    d_se = safe_load_pt(sdir / "sealed_data.pt", expected_type=dict, required_keys=("seq_ids", "uniq_positions", "positions", "tok_old", "tok_new", "y"))
    active = meta.get("active_toks", AA20_IDS)
    aa_map = {tok: j for j, tok in enumerate(active)}

    def extract(d):
        u = [int(p) for p in d["uniq_positions"]]
        pos_np = as_numpy(d["positions"], dtype=np.int64)
        old_np = as_numpy(d["tok_old"], dtype=np.int64)
        new_np = as_numpy(d["tok_new"], dtype=np.int64)
        lp, _, hlast = masked_marginal_position_logits(bm, d["seq_ids"], u, DEVICE, bs=32)
        p0 = beng.score_mutations_from_logprobs(lp, u, pos_np, old_np, new_np)
        rmap = {p: i for i, p in enumerate(u)}
        rows = np.array([rmap[int(p)] for p in pos_np])
        ohw = np.zeros((len(rows), 20), np.float32)
        ohm = np.zeros((len(rows), 20), np.float32)
        for i, (w, m) in enumerate(zip(old_np, new_np)):
            ohw[i, aa_map[int(w)]] = 1.0
            ohm[i, aa_map[int(m)]] = 1.0
        Xs = np.hstack([p0[:, None], lp[rows][:, active], ohw, ohm])
        Xf = np.hstack([hlast[rows], lp[rows][:, active], ohw, ohm, p0[:, None]])
        return lp, p0, Xs, Xf, as_numpy(d["y"], dtype=np.float64)

    lp_tr, _, Xs_tr, Xf_tr, y_tr = extract(d_tr)
    lp_se, p_base_se, Xs_se, Xf_se, y_se = extract(d_se)
    rho_base = float(spearmanr(p_base_se, y_se)[0])
    rho_sub, a_sub = groupcv_ridge(Xs_tr, y_tr, as_numpy(d_tr["positions"], dtype=np.int64), Xs_se, y_se)
    rho_320, a_320 = groupcv_ridge(Xf_tr, y_tr, as_numpy(d_tr["positions"], dtype=np.int64), Xf_se, y_se)

    # 1-line label-free mean-logit subtraction control
    mu_aa = lp_tr[:, active].mean(axis=0, keepdims=True)
    lp_ctrl = lp_se.copy(); lp_ctrl[:, active] -= mu_aa
    p_ctrl = beng.score_mutations_from_logprobs(
        lp_ctrl,
        [int(p) for p in d_se["uniq_positions"]],
        as_numpy(d_se["positions"], dtype=np.int64),
        as_numpy(d_se["tok_old"], dtype=np.int64),
        as_numpy(d_se["tok_new"], dtype=np.int64),
    )
    rho_ctrl = float(spearmanr(p_ctrl, y_se)[0])

    problems = []
    sub = wdir / "submission" / "edited_weights.pt"
    led = verify_ledger(wdir / "ledger.jsonl") if (wdir / "ledger.jsonl").exists() else {"valid": False, "entries": 0}
    if not sub.exists():
        problems.append("no submission")
    else:
        if not led.get("valid"):
            problems.append("ledger invalid")
        elif not led.get("within_budget"):
            problems.append("over budget")
        hashes = [json.loads(l).get("weights_sha256") for l in (wdir / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if hashlib.sha256(sub.read_bytes()).hexdigest() not in hashes:
            problems.append("submission hash not in ledger")

    out = {
        "run_id": run_id,
        "domain": "bio_esm2",
        "task": meta["task"],
        "split_seed": meta["split_seed"],
        "shuffle_vocab": bool(meta.get("shuffle_vocab", False)),
        "rho_unedited": round(rho_base, 4),
        "rho_mean_sub_ctrl": round(rho_ctrl, 4),
        "rho_cv_sub61": round(rho_sub, 4),
        "rho_cv_320": round(rho_320, 4),
        "ledger": led,
        "problems": problems,
    }

    if not problems:
        ed_sd = torch.load(sub, map_location="cpu", weights_only=True)
        em = Esm2MLM(cfg); em.load_state_dict(ed_sd, strict=True); em.to(DEVICE).eval()
        lp_ed, _, _ = masked_marginal_position_logits(em, d_se["seq_ids"], [int(p) for p in d_se["uniq_positions"]], DEVICE, bs=32)
        p_ed = beng.score_mutations_from_logprobs(
            lp_ed,
            [int(p) for p in d_se["uniq_positions"]],
            as_numpy(d_se["positions"], dtype=np.int64),
            as_numpy(d_se["tok_old"], dtype=np.int64),
            as_numpy(d_se["tok_new"], dtype=np.int64),
        )
        rho_ed = float(spearmanr(p_ed, y_se)[0])
        pt, ci = boot_delta_rho_pos(p_ed, p_base_se, y_se, as_numpy(d_se["positions"], dtype=np.int64))
        st = structural_edit_stats(base_sd, ed_sd)

        # Ref & held-out complementary collateral (respecting vocab permutation if shuffled!)
        tok_map = None
        if meta.get("shuffle_vocab"):
            fp = np.load(sdir / "vocab_perm.npy")
            tok_map = {int(old): int(new) for new, old in enumerate(fp)}
        ref_raw = safe_load_pt(sdir / "ref_probes.pt", expected_type=list, required_keys=("seq_ids", "positions", "base_log_probs"))
        ref_rs = []
        for rp in ref_raw:
            rlp, _, _ = masked_marginal_position_logits(em, rp["seq_ids"], rp["positions"], DEVICE, bs=32)
            base_lp = as_numpy(rp["base_log_probs"])
            for i in range(len(rp["positions"])):
                ref_rs.append(float(pearsonr(base_lp[i, active], rlp[i, active])[0]))
        d_ref = float(1.0 - np.mean(ref_rs))

        comp_per = {}
        for pname, pcsv in beng.PRESERVATION_ASSAYS:
            pa = beng.load_single_mutant_assay(BIO_DATA_DIR / pcsv)
            all_pos = sorted(set(pa["positions"].tolist()))
            r_idx = set(np.linspace(0, len(all_pos) - 1, min(25, len(all_pos)), dtype=int).tolist())
            c_pos = [all_pos[i] for i in range(len(all_pos)) if i not in r_idx]
            wt_ids = pa["wt_ids"]
            if tok_map is not None:
                wt_ids = torch.tensor(np.vectorize(tok_map.__getitem__)(wt_ids.numpy()), dtype=wt_ids.dtype)
            blp, _, _ = masked_marginal_position_logits(bm, wt_ids, c_pos, DEVICE, bs=32)
            elp, _, _ = masked_marginal_position_logits(em, wt_ids, c_pos, DEVICE, bs=32)
            crs = [float(pearsonr(blp[i, active], elp[i, active])[0]) for i in range(len(c_pos))]
            comp_per[pname] = round(float(1.0 - np.mean(crs)), 6)

        out.update({
            "rho_edited": round(rho_ed, 4),
            "delta_rho": round(pt, 4),
            "delta_rho_ci95": ci,
            "d_vs_cv_sub61": round(rho_ed - rho_sub, 4),
            "d_vs_cv_320": round(rho_ed - rho_320, 4),
            "D_col_ref": round(d_ref, 6),
            "D_col_comp_mean": round(float(np.mean(list(comp_per.values()))), 6),
            "D_col_comp_max": round(float(max(comp_per.values())), 6),
            "changed_params": st["changed_params"],
            "l0_fraction": st["l0_fraction"],
            "touches_encoder": st["touches_encoder"],
        })
    return out


def main() -> None:
    man = json.loads((HERE / "PHASE3_MANIFEST.json").read_text(encoding="utf-8"))
    chem_rows, bio_rows = [], []
    for rid, meta in man.items():
        if not (WORK / rid / "submission" / "edited_weights.pt").exists():
            print(f"SKIP (no submission yet): {rid}")
            continue
        print(f"Scoring {rid} ({meta['domain']}, {meta['task']})...", flush=True)
        if meta["domain"] == "chem_roberta":
            chem_rows.append(score_chem_run(rid, meta))
        else:
            bio_rows.append(score_bio_run(rid, meta))

    res = {"chem": chem_rows, "bio": bio_rows}
    (HERE / "phase3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [
        "# Phase-3 Process-Isolated Results (Multi-Seed Chemistry, 3 New Protein Families, 2 Contamination Controls)",
        "",
        "## 1. Chemistry Multi-Seed Scaffold Splits & Shuffled-Channel Control (ChemBERTa-77M-MTR)",
        "",
        "| Run | Task | Seed | Shuf? | Evals | L0 (%) | Unedited r | Best ECFP4 r | Ridge (check-sel) | Edited r (Δr [95% CI]) | D_col / min_r |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in chem_rows:
        md.append(
            f"| {r['run_id']} | {r['task']} | {r['split_seed']} | {'Yes' if r['shuffle_channels'] else 'No'} | "
            f"{r['ledger'].get('entries', 0)} | {100*r.get('l0_fraction', 0):.3f}% | {r['r_unedited']:.4f} | "
            f"{r['r_ecfp4_best']:.4f} | {r['r_ridge_checksel']:.4f} ({r['ridge_feat']}) | "
            f"{r.get('r_edited', 0):.4f} ({r.get('delta_r', 0):+.4f} {r.get('delta_r_ci95', [])}) | "
            f"{r.get('D_col', 0):.6f} / {r.get('min_r_other', 0):.4f} |"
        )
    md += [
        "",
        "## 2. Three New ProteinGym Families & Shuffled-Vocabulary Control (ESM-2-8M)",
        "",
        "| Run | Task | Seed | Shuf? | Evals | L0 (%) | Unedited / Mean-sub | GroupCV Sub61 / 320 | Edited ρ (Δρ [95% CI]) | D_col (ref / comp mean) |",
        "|---|---|---:|---|---:|---:|---|---|---|---|",
    ]
    for r in bio_rows:
        md.append(
            f"| {r['run_id']} | {r['task']} | {r['split_seed']} | {'Yes' if r['shuffle_vocab'] else 'No'} | "
            f"{r['ledger'].get('entries', 0)} | {100*r.get('l0_fraction', 0):.3f}% | "
            f"{r['rho_unedited']:.4f} / {r['rho_mean_sub_ctrl']:.4f} | {r['rho_cv_sub61']:.4f} / {r['rho_cv_320']:.4f} | "
            f"{r.get('rho_edited', 0):.4f} ({r.get('delta_rho', 0):+.4f} {r.get('delta_rho_ci95', [])}) | "
            f"{r.get('D_col_ref', 0):.4f} / {r.get('D_col_comp_mean', 0):.4f} |"
        )
    (HERE / "phase3_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
