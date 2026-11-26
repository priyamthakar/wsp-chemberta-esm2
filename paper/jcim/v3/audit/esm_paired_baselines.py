"""Paired sealed comparison of the six Neon ESM-2 edits with same-information ridge baselines.

Baselines follow `bio_wsp/bio_engine.fit_bio_baselines` exactly (features, alpha grids, alpha chosen on the check split by
Spearman rho, fitted on all tune records, scored once on the sealed positions). Neon predictions are recomputed from the
archived edited weights. The paired interval is the repository's position-cluster bootstrap (`position_cluster_bootstrap`),
5,000 draws, on Neon minus baseline. New output file only: esm_paired_baselines.json. No editor run, no new edit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))
from wb_paths import resolve_edited_weights, resolve_wb_work_root  # noqa: E402
import bio_engine as be  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, load_esm2_base, masked_marginal_position_logits  # noqa: E402

WORK = resolve_wb_work_root()
RUNS = {"gb1": ["wb_b1_s1", "wb_b1_s2"], "gfp": ["wb_b3_s1", "wb_b3_s2"], "sumo1": ["wb_b2_s1", "wb_b2_s2"]}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out: dict = {"device": str(device), "n_boot": 5000, "tasks": {}}


def build(task: str):
    spec = be.BIO_TASKS[task]
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    splits = be.build_position_split(assay)
    base = load_esm2_base(device=device)
    uniq = sorted(set(assay["positions"].tolist()))
    lp, _, hlast = masked_marginal_position_logits(base, assay["wt_ids"], uniq, device)
    row = {p: i for i, p in enumerate(uniq)}
    aa = {tok: j for j, tok in enumerate(AA20_IDS)}
    data = {}
    for name, idx in splits.items():
        pos, wt, mt, y = assay["positions"][idx], assay["wt_toks"][idx], assay["mut_toks"][idx], assay["y"][idx]
        p0 = be.score_mutations_from_logprobs(lp, uniq, pos, wt, mt)
        rows = np.array([row[int(p)] for p in pos])
        ohw = np.zeros((len(idx), 20), np.float32)
        ohm = np.zeros((len(idx), 20), np.float32)
        for i, (w, m) in enumerate(zip(wt, mt)):
            ohw[i, aa[int(w)]] = 1.0
            ohm[i, aa[int(m)]] = 1.0
        X = np.hstack([hlast[rows], lp[rows][:, AA20_IDS], ohw, ohm, p0[:, None]])
        Xs = np.hstack([p0[:, None], lp[rows][:, AA20_IDS], ohw, ohm])
        data[name] = dict(pos=pos, wt=wt, mt=mt, y=y, p0=p0, X=X, Xs=Xs)
    return assay, base, data


def fit_ridge(d, key, grid):
    best = None
    for a in grid:
        reg = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(d["tune"][key], d["tune"]["y"])
        rho = float(spearmanr(reg.predict(d["check"][key]), d["check"]["y"])[0])
        if best is None or rho > best[0]:
            best = (rho, a, reg)
    return best


for task, runs in RUNS.items():
    assay, base, d = build(task)
    y, pos = d["sealed"]["y"], d["sealed"]["pos"]
    base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    baselines = {}
    for label, key, grid in (("Ridge-320", "X", (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)),
                             ("Ridge-Sub61", "Xs", (1.0, 10.0, 50.0, 200.0, 1000.0))):
        rho_chk, alpha, reg = fit_ridge(d, key, grid)
        pred = reg.predict(d["sealed"][key])
        baselines[label] = {"alpha": alpha, "sealed_rho": float(spearmanr(pred, y)[0]), "pred": pred}
    res = {"n_sealed_positions": int(len(set(pos.tolist()))), "unedited_rho": float(spearmanr(d["sealed"]["p0"], y)[0]),
           "baselines": {k: {"alpha": v["alpha"], "sealed_rho": round(v["sealed_rho"], 4)} for k, v in baselines.items()}, "neon": {}}
    sealed_uniq = sorted(set(pos.tolist()))
    for run in runs:
        edited = load_esm2_base(device=device)
        edited.load_state_dict(torch.load(resolve_edited_weights(run, WORK), map_location="cpu", weights_only=True), strict=True)
        edited.eval()
        lp, _, _ = masked_marginal_position_logits(edited, assay["wt_ids"], sealed_uniq, device)
        pn = be.score_mutations_from_logprobs(lp, sealed_uniq, pos, d["sealed"]["wt"], d["sealed"]["mt"])
        rec = {"sealed_rho": round(float(spearmanr(pn, y)[0]), 4), "vs": {}}
        for label, v in baselines.items():
            bt = be.position_cluster_bootstrap(v["pred"], pn, y, pos, n_boot=5000)
            rec["vs"][label] = {"delta_rho_neon_minus_baseline": bt["delta_rho"]}
        res["neon"][run] = rec
    out["tasks"][task] = res
    print(task, json.dumps({k: (v if k != "neon" else {r: {"rho": x["sealed_rho"], **{b: y2["delta_rho_neon_minus_baseline"] for b, y2 in x["vs"].items()}} for r, x in v.items()}) for k, v in res.items()}, indent=1))

Path(__file__).with_name("esm_paired_baselines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
