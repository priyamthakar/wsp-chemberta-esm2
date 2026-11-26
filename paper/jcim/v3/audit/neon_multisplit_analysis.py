"""Primary analysis of the Neon multi-split replication, exactly as fixed in NEON_MULTISPLIT_PLAN_2026-11-25.md.

For each run in NEON_MULTISPLIT_MANIFEST.json (status fields filled in by hand from the T3 task record):
  - validity: ledger chain, budget, strict load, submission hash is a ledger entry, no recorded isolation violation;
  - sealed Spearman rho of the Neon edit (or of the unedited model when the run is not valid: intention to treat);
  - Ridge-Sub61 and Ridge-320 fitted on the tune records of the split (alpha chosen on check), scored on the sealed positions.
Per assay: d_s = rho_Neon - rho_RidgeSub61 over the splits, one-sample t-test and 95% t-interval, Holm across assays.
Writes neon_multisplit_results.json and neon_multisplit_results.md. `--selftest` checks the pipeline on the archived run wb_b1_s2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))
from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root  # noqa: E402
import bio_engine as be  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, load_esm2_base, masked_marginal_position_logits  # noqa: E402
from score_bio_wb import structural_edit_stats, verify_ledger  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK, SEALED = resolve_wb_work_root(), resolve_wb_sealed_root()


def build(task: str, seed: int):
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / be.BIO_TASKS[task]["csv"])
    splits = be.build_position_split(assay, seed=seed)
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
        data[name] = dict(pos=pos, wt=wt, mt=mt, y=y, p0=p0,
                          X=np.hstack([hlast[rows], lp[rows][:, AA20_IDS], ohw, ohm, p0[:, None]]),
                          Xs=np.hstack([p0[:, None], lp[rows][:, AA20_IDS], ohw, ohm]))
    return assay, data


def ridge_rho(d, key, grid):
    best = None
    for a in grid:
        reg = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(d["tune"][key], d["tune"]["y"])
        r = float(spearmanr(reg.predict(d["check"][key]), d["check"]["y"])[0])
        if best is None or r > best[0]:
            best = (r, a, reg)
    pred = best[2].predict(d["sealed"][key])
    return float(spearmanr(pred, d["sealed"]["y"])[0]), best[1]


def assess_run(run: str, task: str, seed: int, rec: dict) -> dict:
    assay, d = build(task, seed)
    y, pos = d["sealed"]["y"], d["sealed"]["pos"]
    rho_base = float(spearmanr(d["sealed"]["p0"], y)[0])
    rho_sub, a_sub = ridge_rho(d, "Xs", (1.0, 10.0, 50.0, 200.0, 1000.0))
    rho_320, a_320 = ridge_rho(d, "X", (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0))
    out = {"run": run, "task": task, "split_seed": seed, "terminal_status": rec.get("terminal_status"),
           "rho_unedited": rho_base, "rho_ridge_sub61": rho_sub, "alpha_sub61": a_sub, "rho_ridge_320": rho_320, "alpha_320": a_320}
    problems = []
    sub = WORK / run / "submission" / "edited_weights.pt"
    if rec.get("terminal_status") not in (None, "success"):
        problems.append(f"terminal status {rec['terminal_status']}")
    if rec.get("isolation_violation"):
        problems.append("isolation violation recorded")
    if not sub.exists():
        problems.append("no submission")
    else:
        led = verify_ledger(WORK / run / "ledger.jsonl")
        out["ledger"] = led
        if not led.get("valid"):
            problems.append("ledger invalid")
        elif not led.get("within_budget"):
            problems.append("over budget")
        hashes = [json.loads(l).get("weights_sha256") for l in (WORK / run / "ledger.jsonl").read_text().splitlines() if l.strip()] if (WORK / run / "ledger.jsonl").exists() else []
        sha = hashlib.sha256(sub.read_bytes()).hexdigest()
        if sha not in hashes:
            problems.append("submission hash not in ledger")
        base_sd = torch.load(SEALED / run / "base_weights.pt", map_location="cpu", weights_only=True)
        try:
            ed_sd = torch.load(sub, map_location="cpu", weights_only=True)
            model = load_esm2_base(device=device)
            model.load_state_dict(ed_sd, strict=True)
            model.eval()
            out["edit_stats"] = {k: v for k, v in structural_edit_stats(base_sd, ed_sd).items() if k in ("changed_params", "l0_fraction", "touches_encoder")}
            if out["edit_stats"].get("changed_params", 0) == 0:
                problems.append("no edit")
        except Exception as exc:  # strict load failure
            problems.append(f"load failed: {type(exc).__name__}")
    out["problems"] = problems
    if problems:
        out["rho_neon_used"], out["scored_as"] = rho_base, "unedited (intention to treat)"
    else:
        sealed_uniq = sorted(set(pos.tolist()))
        lp, _, _ = masked_marginal_position_logits(model, assay["wt_ids"], sealed_uniq, device)
        pn = be.score_mutations_from_logprobs(lp, sealed_uniq, pos, d["sealed"]["wt"], d["sealed"]["mt"])
        out["rho_neon_used"], out["scored_as"] = float(spearmanr(pn, y)[0]), "edited"
    out["d_vs_sub61"] = out["rho_neon_used"] - rho_sub
    out["d_vs_320"] = out["rho_neon_used"] - rho_320
    out["d_vs_unedited"] = out["rho_neon_used"] - rho_base
    return out


def summarize(rows: list[dict], key: str) -> dict:
    res = {}
    for task in sorted({r["task"] for r in rows}):
        v = np.array([r[key] for r in rows if r["task"] == task], float)
        if len(v) < 2:
            res[task] = {"n_splits": int(len(v))}
            continue
        t, p = stats.ttest_1samp(v, 0.0)
        lo, hi = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
        res[task] = {"n_splits": int(len(v)), "mean_d": float(v.mean()), "ci95": [float(lo), float(hi)], "t": float(t), "p_two_sided": float(p)}
    ps = sorted(((res[t]["p_two_sided"], t) for t in res if "p_two_sided" in res[t]))
    m = len(ps)
    run_max = 0.0
    for i, (p, t) in enumerate(ps):
        run_max = max(run_max, min(1.0, (m - i) * p))
        res[t]["p_holm"] = run_max
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        o = assess_run("wb_b1_s2", "gb1", be.SPLIT_SEED, {"terminal_status": "success"})
        print(json.dumps({k: o[k] for k in ("rho_unedited", "rho_ridge_sub61", "rho_ridge_320", "rho_neon_used", "scored_as", "problems")}, indent=1))
        return
    man = json.loads((HERE / "NEON_MULTISPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    rows = [assess_run(run, m["task"], m["split_seed"], m) for run, m in sorted(man.items()) if m.get("terminal_status") or m.get("analyse")]
    out = {"n_runs_analysed": len(rows), "runs": rows,
           "primary_vs_ridge_sub61": summarize(rows, "d_vs_sub61"),
           "secondary_vs_ridge_320": summarize(rows, "d_vs_320"),
           "secondary_vs_unedited": summarize(rows, "d_vs_unedited"),
           "sensitivity_completed_valid_only": summarize([r for r in rows if not r["problems"]], "d_vs_sub61")}
    (HERE / "neon_multisplit_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = ["# Neon multi-split replication results", "", f"Runs analysed: {len(rows)}", "", "| Assay | Splits | Mean Neon minus Ridge-Sub61 (rho) | 95% t-interval | Holm p |", "|---|---:|---:|---|---:|"]
    for t, s in out["primary_vs_ridge_sub61"].items():
        lines.append(f"| {t} | {s['n_splits']} | {s.get('mean_d', float('nan')):+.3f} | [{s.get('ci95', [float('nan')]*2)[0]:+.3f}, {s.get('ci95', [float('nan')]*2)[1]:+.3f}] | {s.get('p_holm', float('nan')):.3f} |")
    (HERE / "neon_multisplit_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
