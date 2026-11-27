"""Paired sealed comparison of the nine Neon ChemBERTa edits with ridge baselines, feature set chosen on check.

The earlier paired script (paper/jcim/run_paired_neon_baselines_v2.py) fixed the feature set per task as CLS, CLS and h_reg,
which are the sealed-best choices; only alpha was chosen on check. Here, for each task and for each of the three frozen feature
sets (z = 199 head outputs, h_reg = 384 post-ReLU units, cls = 384 pre-ReLU [CLS]), alpha is chosen on check MSE (same grid as
the earlier script), and the feature set is chosen on check Pearson r. All three feature sets are reported with paired scaffold
bootstrap intervals (5,000 draws, Neon minus baseline) so the choice can be audited. New output files only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chem_wsp"))
from wb_paths import resolve_edited_weights, resolve_wb_work_root  # noqa: E402
from engine import ChemWorld, batched_predict, load_base_model  # noqa: E402

WORK = resolve_wb_work_root()

RUNS = {
    "lipophilicity": ("wb_t1_b", "wb_c1_s2", "wb_c1_s3"),
    "esol": ("wb_t2_b", "wb_c2_s2", "wb_c2_s3"),
    "freesolv": ("wb_t3_b", "wb_c3_s2", "wb_c3_s3"),
}
FEATURES = ("z", "h_reg", "cls")
ALPHAS = (1e-6, 1e-4, 1e-2, 1.0, 100.0, 1e4, 1e6)


def paired_bootstrap(y, neon, base, groups, draws=5000):
    unique = np.array(sorted(set(groups)))
    gi = {g: np.where(np.array(groups) == g)[0] for g in unique}
    rng = np.random.default_rng(20261125)
    dr = []
    for _ in range(draws):
        idx = np.concatenate([gi[g] for g in rng.choice(unique, size=len(unique), replace=True)])
        dr.append(float(pearsonr(neon[idx], y[idx])[0] - pearsonr(base[idx], y[idx])[0]))
    return {"delta_r_point": round(float(pearsonr(neon, y)[0] - pearsonr(base, y)[0]), 4),
            "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)]}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = {"protocol": "feature set and alpha chosen on check; Neon and baselines scored once on sealed; paired scaffold bootstrap", "tasks": {}}
for task, run_ids in RUNS.items():
    world = ChemWorld(task)
    base_model = load_base_model(device=device)
    feat = {}
    for name, split in (("tune", world.tune), ("check", world.check), ("sealed", world.sealed)):
        _, z, h, cls = batched_predict(base_model, split.input_ids, split.attention_mask, cached_cls=split.base_cls)
        feat[name] = {"z": z, "h_reg": h, "cls": cls}
    y = world.sealed.y.astype(np.float64)
    neon = {}
    for run in run_ids:
        ed = load_base_model(device=device)
        w_path = resolve_edited_weights(run, WORK)
        ed.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True), strict=True)
        raw, _, _, _ = batched_predict(ed, world.sealed.input_ids, world.sealed.attention_mask, cached_cls=world.sealed.base_cls)
        neon[run] = np.asarray(raw[:, world.target_head], dtype=np.float64)
    res = {"neon_sealed_r": {r: round(float(pearsonr(p, y)[0]), 4) for r, p in neon.items()}, "features": {}}
    for f in FEATURES:
        Xt, Xc, Xs = (np.asarray(feat[s][f], dtype=np.float64) for s in ("tune", "check", "sealed"))
        cands = [(float(np.mean((Ridge(alpha=a).fit(Xt, world.tune.y).predict(Xc) - world.check.y) ** 2)), a) for a in ALPHAS]
        _, alpha = min(cands)
        reg = Ridge(alpha=alpha).fit(Xt, world.tune.y)
        pc, ps = reg.predict(Xc), reg.predict(Xs)
        res["features"][f] = {"alpha": alpha, "check_r": round(float(pearsonr(pc, world.check.y)[0]), 4), "sealed_r": round(float(pearsonr(ps, y)[0]), 4),
                              "sealed_rmse": round(float(np.sqrt(np.mean((ps - y) ** 2))), 4),
                              "paired": {r: paired_bootstrap(y, p, ps, world.sealed.scaffolds) for r, p in neon.items()}}
    res["selected_on_check"] = max(FEATURES, key=lambda f: res["features"][f]["check_r"])
    out["tasks"][task] = res
    print(task, "selected on check:", res["selected_on_check"], {f: (v["check_r"], v["sealed_r"]) for f, v in res["features"].items()}, "neon", res["neon_sealed_r"])

(HERE / "chem_paired_checkselected.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
lines = ["# Neon minus ridge on sealed chemistry, feature set chosen on check", "", "| Task | Check-selected feature set | Baseline sealed r | Neon sealed r | Paired Δr (Neon − baseline) [95% interval] |", "|---|---|---:|---|---|"]
for t, r in out["tasks"].items():
    f = r["selected_on_check"]
    for run, p in r["features"][f]["paired"].items():
        lines.append(f"| {t} {run} | {f} | {r['features'][f]['sealed_r']:.4f} | {r['neon_sealed_r'][run]:.4f} | {p['delta_r_point']:+.4f} [{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}] |")
(HERE / "chem_paired_checkselected.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
