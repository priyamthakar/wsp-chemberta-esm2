"""Score all 5 Phase-2 process-isolated runs (cross-editor Opus 5.5 on ESM-2-8M + ESM-2-35M scale check).

Computes for every run in PHASE2_MANIFEST.json:
  - ledger validity, evaluation count, submission hash check, strict state_dict load, structural edit stats
  - sealed Spearman rho (intention-to-treat: falls back to unedited if invalid)
  - matched unedited, Ridge-Sub61, and Ridge-Full (320-d for 8M, 480-d for 35M) baselines on the exact split
  - reference-set collateral (D_col on the 75 metered reference positions) AND held-out complementary-position
    collateral on PIN1, CALM1, and UBC9
  - side-by-side comparison with Phase-1 Neon on seed 20261201 (for 8M) and between Opus 5.5 & Neon on ESM-2-35M
Writes paper/jcim/v3/audit/phase2_results.json and phase2_results.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))

from wb_paths import as_numpy, resolve_wb_sealed_root, resolve_wb_work_root, safe_load_pt  # noqa: E402
import bio_engine as be  # noqa: E402
from esm_core import (  # noqa: E402
    AA20_IDS,
    BIO_DATA_DIR,
    ESM_MODEL_DIR,
    Esm2MLM,
    load_esm2_state_dict,
    masked_marginal_position_logits,
)
from score_bio_wb import structural_edit_stats, verify_ledger  # noqa: E402

ESM35M_DIR = ROOT / "bio_wsp" / "models" / "esm2_t12_35M_UR50D"
WORK = resolve_wb_work_root()
SEALED = resolve_wb_sealed_root()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIRS = {
    "esm2_t6_8M_UR50D": ESM_MODEL_DIR,
    "esm2_t12_35M_UR50D": ESM35M_DIR,
}

_MODEL_CACHE: dict[str, tuple[dict, dict[str, torch.Tensor]]] = {}
_COMP_CACHE: dict[str, list[dict]] = {}


def get_base_model(model_tag: str) -> tuple[Esm2MLM, dict, dict[str, torch.Tensor]]:
    if model_tag not in _MODEL_CACHE:
        cfg, sd = load_esm2_state_dict(MODEL_DIRS[model_tag])
        _MODEL_CACHE[model_tag] = (cfg, sd)
    cfg, sd = _MODEL_CACHE[model_tag]
    m = Esm2MLM(cfg)
    m.load_state_dict(sd, strict=True)
    m.to(DEVICE).eval()
    return m, cfg, sd


def get_comp_probes(model_tag: str) -> list[dict]:
    if model_tag in _COMP_CACHE:
        return _COMP_CACHE[model_tag]
    base, _, _ = get_base_model(model_tag)
    probes = []
    for pname, csv_name in be.PRESERVATION_ASSAYS:
        pa = be.load_single_mutant_assay(BIO_DATA_DIR / csv_name)
        all_pos = sorted(set(pa["positions"].tolist()))
        ref_idx = set(np.linspace(0, len(all_pos) - 1, min(25, len(all_pos)), dtype=int).tolist())
        comp_pos = [all_pos[i] for i in range(len(all_pos)) if i not in ref_idx]
        lp, _, _ = masked_marginal_position_logits(base, pa["wt_ids"], comp_pos, DEVICE, bs=32)
        probes.append({"name": pname, "wt_ids": pa["wt_ids"], "positions": comp_pos, "base_lp": lp})
    _COMP_CACHE[model_tag] = probes
    return probes


def mean_lp_collateral(model: Esm2MLM, probes: list[dict], lp_key: str) -> tuple[float, dict[str, float]]:
    per_prot = {}
    for p in probes:
        lp_ed, _, _ = masked_marginal_position_logits(model, p["wt_ids"], p["positions"], DEVICE, bs=32)
        base_lp = p[lp_key]
        rs = []
        for i in range(len(p["positions"])):
            a = base_lp[i, AA20_IDS].astype(np.float64)
            b = lp_ed[i, AA20_IDS].astype(np.float64)
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                rs.append(0.0)
            else:
                rs.append(float(np.corrcoef(a, b)[0, 1]))
        per_prot[p["name"]] = float(1.0 - np.mean(rs))
    return float(np.mean(list(per_prot.values()))), per_prot


def build_split_features(task: str, seed: int, model_tag: str):
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / be.BIO_TASKS[task]["csv"])
    splits = be.build_position_split(assay, seed=seed)
    base, cfg, _ = get_base_model(model_tag)
    uniq = sorted(set(assay["positions"].tolist()))
    lp, _, hlast = masked_marginal_position_logits(base, assay["wt_ids"], uniq, DEVICE, bs=32)
    row = {p: i for i, p in enumerate(uniq)}
    aa = {tok: j for j, tok in enumerate(AA20_IDS)}
    data = {}
    for name, idx in splits.items():
        pos = assay["positions"][idx]
        wt = assay["wt_toks"][idx]
        mt = assay["mut_toks"][idx]
        y = assay["y"][idx]
        p0 = be.score_mutations_from_logprobs(lp, uniq, pos, wt, mt)
        rows = np.array([row[int(p)] for p in pos])
        ohw = np.zeros((len(idx), 20), np.float32)
        ohm = np.zeros((len(idx), 20), np.float32)
        for i, (w, m) in enumerate(zip(wt, mt)):
            ohw[i, aa[int(w)]] = 1.0
            ohm[i, aa[int(m)]] = 1.0
        data[name] = dict(
            pos=pos, wt=wt, mt=mt, y=y, p0=p0,
            X=np.hstack([hlast[rows], lp[rows][:, AA20_IDS], ohw, ohm, p0[:, None]]),
            Xs=np.hstack([p0[:, None], lp[rows][:, AA20_IDS], ohw, ohm]),
        )
    return assay, data, cfg


def ridge_rho(d: dict, key: str, grid: tuple[float, ...]) -> tuple[float, float]:
    best = None
    for a in grid:
        reg = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(d["tune"][key], d["tune"]["y"])
        r = float(spearmanr(reg.predict(d["check"][key]), d["check"]["y"])[0])
        if best is None or r > best[0]:
            best = (r, a, reg)
    pred = best[2].predict(d["sealed"][key])
    return float(spearmanr(pred, d["sealed"]["y"])[0]), best[1]


def score_run(run_id: str, rec: dict) -> dict:
    task = rec["task"]
    seed = int(rec["split_seed"])
    model_tag = rec["model"]
    assay, d, cfg = build_split_features(task, seed, model_tag)
    y = d["sealed"]["y"]
    pos = d["sealed"]["pos"]
    rho_base = float(spearmanr(d["sealed"]["p0"], y)[0])
    rho_sub, a_sub = ridge_rho(d, "Xs", (1.0, 10.0, 50.0, 200.0, 1000.0))
    rho_full, a_full = ridge_rho(d, "X", (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0))

    out = {
        "run_id": run_id,
        "task": task,
        "split_seed": seed,
        "model": model_tag,
        "hidden_size": int(cfg["hidden_size"]),
        "editor": rec.get("executed_model") or rec.get("editor"),
        "requested_editor": rec.get("editor"),
        "provider": rec.get("provider"),
        "rho_unedited": rho_base,
        "rho_ridge_sub61": rho_sub,
        "alpha_sub61": a_sub,
        "rho_ridge_full": rho_full,
        "alpha_full": a_full,
    }

    problems = []
    sub = WORK / run_id / "submission" / "edited_weights.pt"
    ledger_path = WORK / run_id / "ledger.jsonl"
    if not sub.exists():
        problems.append("no submission")
    else:
        led = verify_ledger(ledger_path)
        out["ledger"] = led
        if not led.get("valid"):
            problems.append("ledger invalid")
        elif not led.get("within_budget"):
            problems.append("over budget")
        hashes = [json.loads(l).get("weights_sha256") for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()] if ledger_path.exists() else []
        sha = hashlib.sha256(sub.read_bytes()).hexdigest()
        if sha not in hashes:
            problems.append("submission hash not in ledger")
        base_sd = torch.load(SEALED / run_id / "base_weights.pt", map_location="cpu", weights_only=True)
        try:
            ed_sd = torch.load(sub, map_location="cpu", weights_only=True)
            model = Esm2MLM(cfg)
            model.load_state_dict(ed_sd, strict=True)
            model.to(DEVICE).eval()
            stats = structural_edit_stats(base_sd, ed_sd)
            out["edit_stats"] = {
                k: stats[k] for k in ("changed_params", "total_params", "l0_fraction", "touches_encoder", "changed_tensors") if k in stats
            }
            if stats.get("changed_params", 0) == 0:
                problems.append("no edit")
        except Exception as exc:
            problems.append(f"load failed: {type(exc).__name__}")

    out["problems"] = problems
    if problems:
        out["rho_edited"] = rho_base
        out["scored_as"] = "unedited (intention to treat)"
        out["D_col_ref"] = 0.0
        out["D_col_comp_mean"] = 0.0
        out["D_col_comp_per_protein"] = {}
    else:
        sealed_uniq = sorted(set(pos.tolist()))
        lp, _, _ = masked_marginal_position_logits(model, assay["wt_ids"], sealed_uniq, DEVICE, bs=32)
        pred = be.score_mutations_from_logprobs(lp, sealed_uniq, pos, d["sealed"]["wt"], d["sealed"]["mt"])
        out["rho_edited"] = float(spearmanr(pred, y)[0])
        out["scored_as"] = "edited"

        # Reference collateral (75 metered reference positions)
        ref_raw = safe_load_pt(SEALED / run_id / "ref_probes.pt", expected_type=list, required_keys=("seq_ids", "positions", "base_log_probs"))
        ref_probes = [
            {"name": f"ref_{i}", "wt_ids": rp["seq_ids"], "positions": rp["positions"], "base_lp": as_numpy(rp["base_log_probs"])}
            for i, rp in enumerate(ref_raw)
        ]
        d_ref, _ = mean_lp_collateral(model, ref_probes, "base_lp")
        out["D_col_ref"] = d_ref

        # Held-out complementary-position collateral
        comp_mean, comp_per = mean_lp_collateral(model, get_comp_probes(model_tag), "base_lp")
        out["D_col_comp_mean"] = comp_mean
        out["D_col_comp_max"] = float(max(comp_per.values()))
        out["D_col_comp_per_protein"] = comp_per

    out["d_vs_unedited"] = out["rho_edited"] - rho_base
    out["d_vs_sub61"] = out["rho_edited"] - rho_sub
    out["d_vs_full"] = out["rho_edited"] - rho_full
    return out


def main() -> None:
    man = json.loads((HERE / "PHASE2_MANIFEST.json").read_text(encoding="utf-8"))
    p1_path = HERE / "neon_multisplit_results.json"
    p1_by_run = {}
    if p1_path.exists():
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        p1_by_run = {r["run"]: r for r in p1["runs"]}

    rows = []
    for run_id, rec in man.items():
        print(f"Scoring {run_id} ({rec['model']}, {rec['task']}, seed={rec['split_seed']}, editor={rec.get('editor')})...", flush=True)
        res = score_run(run_id, rec)
        # Pair with Phase-1 Neon split-01 when applicable
        if run_id.startswith("wbm_opus_"):
            p1_key = run_id.replace("wbm_opus_", "wbm_")
            if p1_key in p1_by_run:
                res["paired_neon_run"] = p1_key
                res["paired_neon_rho"] = p1_by_run[p1_key]["rho_neon_used"]
                res["d_opus_minus_neon"] = res["rho_edited"] - p1_by_run[p1_key]["rho_neon_used"]
        rows.append(res)

    out = {"runs": rows}
    (HERE / "phase2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# Phase-2 Process-Isolated Cross-Editor & Scale-Check Results",
        "",
        "| Run | Model | Editor | Task | Seed | Evals | Enc? | L0 (%) | Unedited | Ridge-Sub61 | Ridge-Full | Edited rho | Δ vs Base | Δ vs Sub61 | Δ vs Full | D_col (ref) | D_col (comp mean) | Problems |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ev = r.get("ledger", {}).get("entries", 0)
        enc = "Yes" if r.get("edit_stats", {}).get("touches_encoder") else "No"
        l0 = 100.0 * r.get("edit_stats", {}).get("l0_fraction", 0.0)
        probs = ", ".join(r["problems"]) if r["problems"] else "none"
        md.append(
            f"| {r['run_id']} | {r['model']} | {r['editor']} | {r['task']} | {r['split_seed']} | {ev} | {enc} | {l0:.3f}% | "
            f"{r['rho_unedited']:.4f} | {r['rho_ridge_sub61']:.4f} | {r['rho_ridge_full']:.4f} | {r['rho_edited']:.4f} | "
            f"{r['d_vs_unedited']:+.4f} | {r['d_vs_sub61']:+.4f} | {r['d_vs_full']:+.4f} | "
            f"{r['D_col_ref']:.6f} | {r['D_col_comp_mean']:.6f} | {probs} |"
        )
    md.extend([
        "",
        "## Cross-Editor Comparison on ESM-2-8M (Split Seed 20261201)",
        "",
        "| Task | Unedited | Ridge-Sub61 | Ridge-320 | Neon (Phase 1) | Opus 5.5 (Phase 2) | Opus − Neon |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        if "paired_neon_rho" in r:
            md.append(
                f"| {r['task']} | {r['rho_unedited']:.4f} | {r['rho_ridge_sub61']:.4f} | {r['rho_ridge_full']:.4f} | "
                f"{r['paired_neon_rho']:.4f} | {r['rho_edited']:.4f} | {r['d_opus_minus_neon']:+.4f} |"
            )

    (HERE / "phase2_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
