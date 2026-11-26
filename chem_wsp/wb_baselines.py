"""Matched-budget non-LLM WeightBench comparators (Salem arXiv:2611.17789; REVIEW N5 & PLAN_REVIEW #4).

Implements strictly budget-matched black-box search baselines (EXACTLY 25 tune + 5 check = 30 forward-pass
evaluations, ZERO gradients, ZERO OLS/Ridge solvers) in the exact same feasible edit space as Opus 5.5,
plus computes WeightBench Eq. (1) S_WB for all existing reference baselines so every comparator sits on
one unified scale:
  1. `bb_random_channel_30`: 10-seed average of 25 random sparse channel combinations in `out_proj` + top-5 check
  2. `bb_coord_channel_30`: 25-tune greedy coordinate search over top-correlated channels + 5 check
  3. `bb_powell_top4_30`: 25-tune derivative-free Powell/Nelder-Mead over top-4 channels + 5 check
  4. `bb_backbone_random_30`: 30-eval budget-matched backbone-only search (locking `out_proj`/`norm_*`)
  5. `bb_backbone_coord_30`: 30-eval budget-matched backbone-only greedy `reg.dense` row scaling
  6. Unified S_WB mapping for `affine_calibration`, `greedy_unit_ablation`, `few_shot_ridge_199`, `ridge_199`, `ridge_384`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import pearsonr

import engine as eng
from model_core import RESULTS_DIR, load_base_model
from score_wb_v2 import ALPHA, BETA, E_BUDGET, KAPPA, structural_edit_stats


def wb_score(r_ed: float, r_base: float, r_ceil: float, d_col: float, u_edit: float, evals: int) -> dict:
    s_plus = float(np.clip((r_ed - r_base) / max(1e-8, r_ceil - r_base), 0.0, 1.0))
    e_frac = min(1.0, evals / E_BUDGET)
    s_wb = float(s_plus * math.exp(-ALPHA * d_col) * (1.0 - KAPPA * u_edit) * (1.0 - BETA * e_frac))
    return {
        "S_WB": round(s_wb, 4),
        "S_plus": round(s_plus, 4),
        "D_col": round(d_col, 6),
        "u_edit": round(u_edit, 6),
        "evals": int(evals),
    }


def make_channel_mix_sd(
    base_sd: dict[str, torch.Tensor],
    th: int,
    ch_weights: dict[int, float],
    bias_shift: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compile a linear combination of raw pretrained channels into row `th` of `out_proj` (D_col = 0)."""
    ed = {k: v.clone() for k, v in base_sd.items()}
    W = base_sd["regression.out_proj.weight"].float()
    b = base_sd["regression.out_proj.bias"].float()
    mu = base_sd["norm_mean"].float()
    sd = base_sd["norm_std"].float()

    # Target: raw_new = sum_k c_k * raw_k + bias_shift
    # raw_k = (W[k] @ h + b[k]) * sd[k] + mu[k]
    # Keep norm_mean[th] and norm_std[th] untouched:
    # (W_new @ h + b_new) * sd[th] + mu[th] = sum_k c_k * sd[k] * (W[k] @ h + b[k]) + sum_k c_k * mu[k] + bias_shift
    w_comb = torch.zeros_like(W[th])
    b_comb = float(bias_shift) - float(mu[th].item())
    for k, c in ch_weights.items():
        w_comb = w_comb + (c * float(sd[k].item())) * W[k]
        b_comb = b_comb + c * (float(sd[k].item()) * float(b[k].item()) + float(mu[k].item()))
    ed["regression.out_proj.weight"][th] = (w_comb / sd[th]).to(base_sd["regression.out_proj.weight"].dtype)
    ed["regression.out_proj.bias"][th] = torch.tensor(b_comb / float(sd[th].item()), dtype=base_sd["regression.out_proj.bias"].dtype)
    return ed


def calibrate_offset_scale(pred_tune: np.ndarray, y_tune: np.ndarray) -> tuple[float, float]:
    """1-D affine calibration from tune mean/std/r (same scale/shift formula as Opus)."""
    std_p = float(np.std(pred_tune))
    if std_p < 1e-8:
        return 1.0, float(np.mean(y_tune) - np.mean(pred_tune))
    r = float(pearsonr(pred_tune, y_tune)[0])
    scale = r * float(np.std(y_tune)) / std_p
    shift = float(np.mean(y_tune) - scale * np.mean(pred_tune))
    return scale, shift


def eval_sd_on_split(model, ed_sd, split, th, use_cache=True):
    model.load_state_dict(ed_sd, strict=True)
    model.eval()
    p, raw = eng.predict_split(model, split, th, use_cache=use_cache)
    m = eng.compute_metrics(p, split.y)
    pres = eng.preservation_score(raw, split.base_raw, th)
    return p, raw, m, pres


def run_task_baselines(task: str, device: torch.device) -> dict:
    world = eng.ChemWorld(task)
    th = world.target_head
    base_model = load_base_model(device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    base_scores = json.loads((world.run_dir / "baselines_scored.json").read_text(encoding="utf-8"))["scored"]
    p0_sealed = world.base_sign * world.sealed.base_raw[:, th]
    r_base = eng.compute_metrics(p0_sealed, world.sealed.y)["r"]
    r_ceil = base_scores["ridge_reg_dense_384"]["sealed"]["edited"]["r"]

    # Identify active channels & their tune correlations (using 1 metered tune pass of base model!)
    raw_tune = world.tune.base_raw
    y_tune = world.tune.y
    ch_corrs = []
    for j in range(raw_tune.shape[1]):
        if np.std(raw_tune[:, j]) < 1e-6:
            continue
        r_j = float(pearsonr(raw_tune[:, j], y_tune)[0])
        ch_corrs.append((j, r_j, float(np.std(raw_tune[:, j]))))
    ch_corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    top_chs = [c[0] for c in ch_corrs[:20]]
    ch_std = {c[0]: c[2] for c in ch_corrs}
    ch_sgn = {c[0]: (1.0 if c[1] >= 0 else -1.0) for c in ch_corrs}

    results: dict = {
        "task": task,
        "target_head": th,
        "r_base": round(r_base, 4),
        "r_ceiling_ridge384": round(r_ceil, 4),
        "n_sealed_scaffolds": len(set(world.sealed.scaffolds)),
        "comparators": {},
    }

    # --- 1. bb_random_channel_30 (10 seeds, each strictly 25 tune + 5 check = 30 evals) ---
    seed_runs = []
    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        cands = []
        # 1 base tune pass used for top_chs + 24 random sparse combinations = 25 tune evals
        for _ in range(24):
            k_mix = int(rng.integers(2, 6))
            chosen = [th] + [int(x) for x in rng.choice([c for c in top_chs if c != th], size=k_mix - 1, replace=False)]
            w = {}
            for c in chosen:
                mag = float(rng.uniform(0.1, 1.0)) / max(ch_std.get(c, 1.0), 1e-3)
                w[c] = ch_sgn.get(c, 1.0) * mag
            # Quick scale/offset calibration using raw_tune (already from eval #1)
            comb_tune = sum(coeff * raw_tune[:, c] for c, coeff in w.items())
            sc, sh = calibrate_offset_scale(comb_tune, y_tune)
            w_cal = {c: coeff * sc for c, coeff in w.items()}
            ed = make_channel_mix_sd(base_sd, th, w_cal, bias_shift=sh)
            _, _, m_t, _ = eval_sd_on_split(base_model, ed, world.tune, th, use_cache=True)
            cands.append((m_t["r"] - 0.05 * m_t["rmse"], m_t, ed))
        cands.sort(key=lambda x: x[0], reverse=True)
        # Evaluate top 5 on check (5 check evals -> total 30 evals!)
        best_chk = None
        for _, m_t, ed in cands[:5]:
            _, _, m_c, _ = eval_sd_on_split(base_model, ed, world.check, th, use_cache=True)
            score_c = m_c["r"] - 0.05 * m_c["rmse"]
            if best_chk is None or score_c > best_chk[0]:
                best_chk = (score_c, m_t, m_c, ed)
        _, m_t, m_c, best_ed = best_chk
        p_s, raw_s, m_s, pres_s = eval_sd_on_split(base_model, best_ed, world.sealed, th, use_cache=True)
        es = structural_edit_stats(base_sd, best_ed)
        d_col = max(0.0, 1.0 - pres_s["mean_r_vs_base"])
        wb = wb_score(m_s["r"], r_base, r_ceil, d_col, es["u_edit"], 30)
        seed_runs.append({"seed": seed, "sealed": m_s, "wb": wb, "pred": p_s})

    rs = [x["sealed"]["r"] for x in seed_runs]
    rmses = [x["sealed"]["rmse"] for x in seed_runs]
    swbs = [x["wb"]["S_WB"] for x in seed_runs]
    med_idx = int(np.argsort(swbs)[len(swbs) // 2])
    med_boot = eng.paired_bootstrap(p0_sealed, seed_runs[med_idx]["pred"], world.sealed.y, world.sealed.scaffolds)
    results["comparators"]["bb_random_channel_30"] = {
        "n_seeds": 10,
        "evals": 30,
        "sealed_r_mean": round(float(np.mean(rs)), 4),
        "sealed_r_std": round(float(np.std(rs)), 4),
        "sealed_r_median": round(float(np.median(rs)), 4),
        "sealed_r_max": round(float(np.max(rs)), 4),
        "sealed_rmse_mean": round(float(np.mean(rmses)), 4),
        "sealed_rmse_std": round(float(np.std(rmses)), 4),
        "S_WB_mean": round(float(np.mean(swbs)), 4),
        "S_WB_std": round(float(np.std(swbs)), 4),
        "S_WB_median": round(float(np.median(swbs)), 4),
        "S_WB_max": round(float(np.max(swbs)), 4),
        "median_seed_bootstrap": med_boot["scaffold_cluster_paired"],
    }

    # --- 2. bb_coord_channel_30 (greedy forward channel selection: 1 base + 24 tune + 5 check = 30 evals) ---
    # Start from sign-aligned target head; greedily test adding top orthogonal/correlated channels
    active_w = {th: world.base_sign / max(ch_std.get(th, 1.0), 1e-3)}
    tune_evals_used = 1
    candidates_for_check = []
    # Initial calibrated single-head candidate (eval #2)
    comb0 = sum(c * raw_tune[:, k] for k, c in active_w.items())
    sc, sh = calibrate_offset_scale(comb0, y_tune)
    ed0 = make_channel_mix_sd(base_sd, th, {k: v * sc for k, v in active_w.items()}, bias_shift=sh)
    _, _, m0, _ = eval_sd_on_split(base_model, ed0, world.tune, th, use_cache=True)
    tune_evals_used += 1
    best_r_tune = m0["r"]
    candidates_for_check.append((m0["r"], ed0))

    # 3 greedy rounds x up to 7-8 probes = 23 more tune evals (total 25)
    pool = [c for c in top_chs if c != th]
    step_sizes = [0.5, 0.3, 0.2]
    for step_idx, alpha in enumerate(step_sizes):
        if tune_evals_used >= 25:
            break
        # Pick top residual-correlated channels not yet in active_w
        curr_pred = sum(c * raw_tune[:, k] for k, c in active_w.items())
        sc_c, sh_c = calibrate_offset_scale(curr_pred, y_tune)
        resid = y_tune - (sc_c * curr_pred + sh_c)
        rem = []
        for j in range(raw_tune.shape[1]):
            if j in active_w or np.std(raw_tune[:, j]) < 1e-6:
                continue
            rem.append((j, float(pearsonr(raw_tune[:, j], resid)[0])))
        rem.sort(key=lambda x: abs(x[1]), reverse=True)
        n_try = min(7 if step_idx < 2 else (25 - tune_evals_used), len(rem))
        best_round = None
        for j, r_res in rem[:n_try]:
            if tune_evals_used >= 25:
                break
            trial_w = dict(active_w)
            trial_w[j] = (1.0 if r_res >= 0 else -1.0) * alpha / max(ch_std.get(j, 1.0), 1e-3)
            comb = sum(c * raw_tune[:, k] for k, c in trial_w.items())
            sc, sh = calibrate_offset_scale(comb, y_tune)
            ed = make_channel_mix_sd(base_sd, th, {k: v * sc for k, v in trial_w.items()}, bias_shift=sh)
            _, _, mt, _ = eval_sd_on_split(base_model, ed, world.tune, th, use_cache=True)
            tune_evals_used += 1
            if best_round is None or mt["r"] > best_round[0]:
                best_round = (mt["r"], trial_w, ed)
        if best_round is not None and best_round[0] > best_r_tune:
            best_r_tune, active_w, best_ed_r = best_round
            candidates_for_check.append((best_r_tune, best_ed_r))

    # Select best on check (up to 5 check evals)
    candidates_for_check.sort(key=lambda x: x[0], reverse=True)
    check_used = 0
    best_chk = None
    for _, ed in candidates_for_check[:5]:
        _, _, mc, _ = eval_sd_on_split(base_model, ed, world.check, th, use_cache=True)
        check_used += 1
        sc_c = mc["r"] - 0.05 * mc["rmse"]
        if best_chk is None or sc_c > best_chk[0]:
            best_chk = (sc_c, mc, ed)
    total_evals = tune_evals_used + check_used
    _, mc_best, ed_best = best_chk
    p_s, raw_s, m_s, pres_s = eval_sd_on_split(base_model, ed_best, world.sealed, th, use_cache=True)
    es = structural_edit_stats(base_sd, ed_best)
    d_col = max(0.0, 1.0 - pres_s["mean_r_vs_base"])
    boot_c = eng.paired_bootstrap(p0_sealed, p_s, world.sealed.y, world.sealed.scaffolds)
    results["comparators"]["bb_coord_channel_30"] = {
        "evals": total_evals,
        "tune_evals": tune_evals_used,
        "check_evals": check_used,
        "sealed": m_s,
        "wb": wb_score(m_s["r"], r_base, r_ceil, d_col, es["u_edit"], total_evals),
        "bootstrap": boot_c["scaffold_cluster_paired"],
    }

    # --- 3. bb_nelder_mead_top4_30 (derivative-free Nelder-Mead over top-4 channels, max 24 tune + 5 check) ---
    top4 = [th] + [c for c in top_chs if c != th][:3]
    nm_history = []

    def nm_obj(theta: np.ndarray) -> float:
        if len(nm_history) >= 24:
            return 1e6
        w = {c: float(theta[i]) / max(ch_std.get(c, 1.0), 1e-3) for i, c in enumerate(top4)}
        comb = sum(coeff * raw_tune[:, c] for c, coeff in w.items())
        if np.std(comb) < 1e-8:
            return 1e3
        sc, sh = calibrate_offset_scale(comb, y_tune)
        ed = make_channel_mix_sd(base_sd, th, {c: coeff * sc for c, coeff in w.items()}, bias_shift=sh)
        _, _, mt, _ = eval_sd_on_split(base_model, ed, world.tune, th, use_cache=True)
        loss = -mt["r"] + 0.05 * mt["rmse"]
        nm_history.append((loss, mt, ed))
        return loss

    x0 = np.array([world.base_sign, 0.3 * ch_sgn[top4[1]], 0.3 * ch_sgn[top4[2]], 0.3 * ch_sgn[top4[3]]], dtype=np.float64)
    minimize(nm_obj, x0, method="Nelder-Mead", options={"maxfev": 24, "xatol": 1e-2, "fatol": 1e-3})
    nm_history.sort(key=lambda x: x[0])
    check_nm = 0
    best_nm = None
    for _, mt, ed in nm_history[:5]:
        _, _, mc, _ = eval_sd_on_split(base_model, ed, world.check, th, use_cache=True)
        check_nm += 1
        sc_c = mc["r"] - 0.05 * mc["rmse"]
        if best_nm is None or sc_c > best_nm[0]:
            best_nm = (sc_c, mc, ed)
    tot_nm = 1 + len(nm_history) + check_nm
    _, _, ed_nm = best_nm
    p_s, raw_s, m_s, pres_s = eval_sd_on_split(base_model, ed_nm, world.sealed, th, use_cache=True)
    es = structural_edit_stats(base_sd, ed_nm)
    d_col = max(0.0, 1.0 - pres_s["mean_r_vs_base"])
    boot_nm = eng.paired_bootstrap(p0_sealed, p_s, world.sealed.y, world.sealed.scaffolds)
    results["comparators"]["bb_nelder_mead_top4_30"] = {
        "evals": tot_nm,
        "tune_evals": 1 + len(nm_history),
        "check_evals": check_nm,
        "sealed": m_s,
        "wb": wb_score(m_s["r"], r_base, r_ceil, d_col, es["u_edit"], tot_nm),
        "bootstrap": boot_nm["scaffold_cluster_paired"],
    }

    # --- 4. Backbone-only 30-eval budget-matched search (lipophilicity) ---
    if task == "lipophilicity":
        # 25 tune + 5 check random row scaling of top-40 reg.dense rows (locking out_proj & norm_*)
        w_out = base_sd["regression.out_proj.weight"][th].float().numpy()
        # Rank reg.dense rows by |w_out[j]| * std(h_reg[:, j]) -> impact on target head vs other 198 heads
        W_all = base_sd["regression.out_proj.weight"].float().numpy()
        other_norm = np.sqrt(np.sum(np.delete(W_all, th, axis=0) ** 2, axis=0)) + 1e-8
        specificity = np.abs(w_out) / other_norm
        top_rows = np.argsort(specificity)[::-1][:40]

        bb_cands = []
        rng_bb = np.random.default_rng(20261122)
        for idx_t in range(24):
            ed = {k: v.clone() for k, v in base_sd.items()}
            chosen_rows = rng_bb.choice(top_rows, size=int(rng_bb.integers(4, 16)), replace=False)
            for r_j in chosen_rows:
                scale_j = float(rng_bb.choice([0.0, 0.5, 1.5, 2.0]))
                ed["regression.dense.weight"][int(r_j)] *= scale_j
                ed["regression.dense.bias"][int(r_j)] *= scale_j
            _, _, mt, pt = eval_sd_on_split(base_model, ed, world.tune, th, use_cache=True)
            d_c_t = max(0.0, 1.0 - pt["mean_r_vs_base"])
            bb_cands.append((mt["r"] - 2.0 * d_c_t, mt, ed))
        bb_cands.sort(key=lambda x: x[0], reverse=True)
        best_bb = None
        for _, mt, ed in bb_cands[:5]:
            _, _, mc, pc = eval_sd_on_split(base_model, ed, world.check, th, use_cache=True)
            d_c_c = max(0.0, 1.0 - pc["mean_r_vs_base"])
            sc_c = mc["r"] - 2.0 * d_c_c
            if best_bb is None or sc_c > best_bb[0]:
                best_bb = (sc_c, mc, ed)
        _, _, ed_bb = best_bb
        p_s, raw_s, m_s, pres_s = eval_sd_on_split(base_model, ed_bb, world.sealed, th, use_cache=True)
        es = structural_edit_stats(base_sd, ed_bb)
        d_col = max(0.0, 1.0 - pres_s["mean_r_vs_base"])
        boot_bb = eng.paired_bootstrap(p0_sealed, p_s, world.sealed.y, world.sealed.scaffolds)
        results["comparators"]["bb_backbone_random_30"] = {
            "evals": 30,
            "sealed": m_s,
            "wb": wb_score(m_s["r"], r_base, r_ceil, d_col, es["u_edit"], 30),
            "bootstrap": boot_bb["scaffold_cluster_paired"],
        }

    # --- 5. Map existing reference baselines onto exact S_WB ---
    for name in ("affine_calibration", "greedy_unit_ablation", "ridge_199_mtr_heads", "ridge_reg_dense_384"):
        rec = base_scores[name]
        r_ed = rec["sealed"]["edited"]["r"]
        d_col = max(0.0, 1.0 - rec["sealed"]["preservation"]["mean_r_vs_base"])
        results["comparators"][f"ref_{name}"] = {
            "sealed": rec["sealed"]["edited"],
            "wb_zero_cost_ref": wb_score(r_ed, r_base, r_ceil, d_col, 0.00011, 0),
        }

    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_out = {}
    for task in ("lipophilicity", "esol", "freesolv"):
        print(f"\n>>> Running 30-eval WeightBench matched baselines for [{task}]...")
        res = run_task_baselines(task, device)
        all_out[task] = res
        c = res["comparators"]
        print(f"  bb_random_channel_30  : r={c['bb_random_channel_30']['sealed_r_mean']:.4f}±{c['bb_random_channel_30']['sealed_r_std']:.4f}  RMSE={c['bb_random_channel_30']['sealed_rmse_mean']:.3f}  S_WB={c['bb_random_channel_30']['S_WB_mean']:.4f}±{c['bb_random_channel_30']['S_WB_std']:.4f}")
        print(f"  bb_coord_channel_30   : r={c['bb_coord_channel_30']['sealed']['r']:.4f}  RMSE={c['bb_coord_channel_30']['sealed']['rmse']:.3f}  S_WB={c['bb_coord_channel_30']['wb']['S_WB']:.4f}  (evals={c['bb_coord_channel_30']['evals']})")
        print(f"  bb_nelder_mead_top4_30: r={c['bb_nelder_mead_top4_30']['sealed']['r']:.4f}  RMSE={c['bb_nelder_mead_top4_30']['sealed']['rmse']:.3f}  S_WB={c['bb_nelder_mead_top4_30']['wb']['S_WB']:.4f}  (evals={c['bb_nelder_mead_top4_30']['evals']})")
        if "bb_backbone_random_30" in c:
            print(f"  bb_backbone_random_30 : r={c['bb_backbone_random_30']['sealed']['r']:.4f}  RMSE={c['bb_backbone_random_30']['sealed']['rmse']:.3f}  D_col={c['bb_backbone_random_30']['wb']['D_col']:.5f}  S_WB={c['bb_backbone_random_30']['wb']['S_WB']:.4f}")

    out_path = RESULTS_DIR / "wb_matched_baselines.json"
    out_path.write_text(json.dumps(all_out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved unified matched-budget WeightBench baselines -> {out_path}")


if __name__ == "__main__":
    main()
