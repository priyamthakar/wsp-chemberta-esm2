"""Transparent backbone-only script baselines (locked regression.out_proj / norm_*) for lipophilicity.

Provides exact non-LLM comparators for `run_wsp_backbone.py` (which forbids editing out_proj/norm_*):
  1. greedy_reg_dense_row_ablation : zero up to 20 rows of regression.dense.weight/bias on tune
  2. greedy_smiles_token_scale     : grid-search scale of key SMILES token embeddings (O, =, N, (, ), F, S) on tune
"""
from __future__ import annotations

import json
import numpy as np

import engine as eng
from model_core import RESULTS_DIR, load_base_model


def main() -> None:
    world = eng.ChemWorld("lipophilicity")
    th = world.target_head
    base = load_base_model()
    raw_t, _, h_t, _ = eng.batched_predict(base, world.tune.input_ids, world.tune.attention_mask, cached_cls=world.tune.base_cls)
    yt = world.tune.y
    W0 = base.regression.out_proj.weight[th].detach().cpu().numpy().astype(np.float64)
    ns = float(base.norm_std[th].item())

    # 1. Greedy row ablation of regression.dense (up to 20 rows) — mathematically equivalent to zeroing h_reg[:, j]
    contrib = h_t * (W0 * ns)
    current = raw_t[:, th].copy()
    yt_c = yt - yt.mean()
    yt_n = float(np.sqrt(np.sum(yt_c * yt_c))) + 1e-12
    def fast_r(v: np.ndarray) -> float:
        vc = v - v.mean()
        d = float(np.sqrt(np.sum(vc * vc)))
        return float(np.dot(vc, yt_c) / (d * yt_n)) if d > 1e-12 else 0.0
    r_now = fast_r(current)
    chosen = []
    for _ in range(20):
        cand = current[:, None] - contrib
        cand_c = cand - cand.mean(axis=0, keepdims=True)
        norms = np.sqrt(np.sum(cand_c * cand_c, axis=0))
        rs = np.where(norms > 1e-12, (cand_c.T @ yt_c) / (np.where(norms > 1e-12, norms, 1.0) * yt_n), -2.0)
        for j in chosen:
            rs[j] = -2.0
        bj = int(np.argmax(rs))
        br = float(rs[bj])
        if br - r_now < 1e-4:
            break
        chosen.append(bj)
        current = current - contrib[:, bj]
        r_now = br

    log_dense = []
    for j in chosen:
        log_dense.append({"name": "regression.dense.weight", "mode": "zero", "rows": [j, j + 1], "cols": [0, 384]})
        log_dense.append({"name": "regression.dense.bias", "mode": "zero", "rows": [j, j + 1], "cols": [0, 1]})

    ev_dense = eng.evaluate_log(world, log_dense, with_bootstrap=True)

    # 2. Best single SMILES token embedding scale (O=19, N=23, ==22, F=27, S=34, c=15, C=16) chosen on tune -> check
    tok_candidates = [("O", 19), ("N", 23), ("=", 22), ("F", 27), ("S", 34), ("c", 15), ("C", 16)]
    best_tok = None
    for tname, tid in tok_candidates:
        for sc in [0.5, 0.75, 0.9, 1.1, 1.25, 1.5]:
            lg = [{"name": "roberta.embeddings.word_embeddings.weight", "mode": "scale", "rows": [tid, tid + 1], "cols": [0, 384], "value": sc}]
            m = eng.replay(lg)
            pt, _ = eng.predict_split(m, world.tune, th, use_cache=False)
            rt = eng.compute_metrics(pt, yt)["r"]
            if best_tok is None or rt > best_tok[0]:
                best_tok = (rt, tname, tid, sc, lg)
    ev_tok = eng.evaluate_log(world, best_tok[4], with_bootstrap=True)

    out = {
        "greedy_reg_dense_row_ablation": {"rows_zeroed": chosen, "eval": ev_dense},
        "best_smiles_token_scale": {"token": best_tok[1], "tid": best_tok[2], "scale": best_tok[3], "eval": ev_tok},
    }
    out_path = world.run_dir / "backbone_baselines_scored.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")

    for name, ev in [("greedy_reg_dense_row_ablation", ev_dense), (f"smiles_token_scale({best_tok[1]}*{best_tok[3]})", ev_tok)]:
        ed = ev["sealed"]["edited"]
        b = ev["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
        pres = ev["sealed"]["preservation"]["mean_r_vs_base"]
        print(
            f"  {name:32s} sealed r={ed['r']:.4f} (dr={b['delta_r']['point']:+.4f} {[round(x,4) for x in b['delta_r']['ci95']]}) "
            f"rho={ed['rho']:.4f} RMSE={ed['rmse']:.3f} pres={pres:.4f}"
        )


if __name__ == "__main__":
    main()
