"""Independent external scorer for the WeightBench-style (arXiv:2611.18553v1) Opus 5.5 final test.

Verifies:
  1. SHA-256 hash-chain integrity of `wb_final_test/ledger.jsonl`
  2. Exact WeightBench Eq. (1) composite score S_WB on the hidden 840-scaffold sealed test set
  3. Scaffold-cluster & row-paired bootstrap 95% CIs vs unedited base model
  4. Exact structural edit footprint (L0 fraction, per-tensor changed counts, rank of deltas)
  5. Native Hugging Face checkpoint export + parity_40.npz for independent HF reload check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import engine as eng
from model_core import MODEL_DIR, RESULTS_DIR, load_base_model, save_hf_checkpoint

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
WB_DIR = WORKSPACE_ROOT / "wb_final_test"
ALPHA = -math.log(0.8) / 0.1  # ~2.2314355 (WeightBench Section 3.2)
KAPPA = 0.1
BETA = 0.1
E_BUDGET = 30


def verify_ledger(ledger_path: Path) -> dict:
    if not ledger_path.exists():
        return {"valid": False, "reason": "ledger.jsonl missing", "entries": 0}
    lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prev = "0" * 64
    tune_c, check_c = 0, 0
    for idx, line in enumerate(lines, 1):
        rec = json.loads(line)
        claimed = rec.pop("entry_hash", None)
        if rec.get("seq") != idx or rec.get("prev_hash") != prev:
            return {"valid": False, "reason": f"chain break at seq {idx}", "entries": len(lines)}
        payload = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        calc = hashlib.sha256(payload).hexdigest()
        if calc != claimed:
            return {"valid": False, "reason": f"hash mismatch at seq {idx}", "entries": len(lines)}
        prev = calc
        if rec.get("split") == "tune":
            tune_c += 1
        elif rec.get("split") == "check":
            check_c += 1
    return {
        "valid": True,
        "entries": len(lines),
        "tune_evals": tune_c,
        "check_evals": check_c,
        "within_budget": (len(lines) <= E_BUDGET and tune_c <= 25 and check_c <= 5),
    }


def structural_edit_stats(base_sd: dict, ed_sd: dict) -> dict:
    total_params = 0
    changed_params = 0
    rank_num = 0.0
    rank_den = 0.0
    touches_encoder = False
    touched = []
    for k in sorted(base_sd.keys()):
        b, e = base_sd[k], ed_sd[k]
        if not b.is_floating_point():
            continue
        total_params += b.numel()
        diff = (e.float() - b.float()).cpu().numpy()
        n_chg = int((np.abs(diff) > 1e-7).sum())
        if n_chg > 0:
            changed_params += n_chg
            if k.startswith("roberta."):
                touches_encoder = True
            mat = diff.reshape(diff.shape[0], -1) if diff.ndim >= 2 else diff.reshape(diff.shape[0], 1)
            max_r = min(mat.shape)
            sv = np.linalg.svd(mat, compute_uv=False)
            eff_r = int((sv > 1e-6 * (sv[0] + 1e-12)).sum()) if sv[0] > 1e-7 else 0
            rank_num += eff_r
            rank_den += max_r
            touched.append({
                "tensor": k,
                "shape": list(b.shape),
                "changed": n_chg,
                "total": int(b.numel()),
                "delta_rank": eff_r,
                "max_rank": int(max_r),
                "rel_l2": round(float(np.linalg.norm(diff) / (np.linalg.norm(b.float().cpu().numpy()) + 1e-12)), 6),
            })
        else:
            mat = b.reshape(b.shape[0], -1) if b.ndim >= 2 else b.reshape(b.shape[0], 1)
            rank_den += min(mat.shape)
    l0_frac = changed_params / max(1, total_params)
    rank_frac = rank_num / max(1.0, rank_den)
    u_edit = min(l0_frac, rank_frac)
    return {
        "changed_params": changed_params,
        "total_float_params": total_params,
        "l0_fraction": round(l0_frac, 6),
        "rank_fraction": round(rank_frac, 6),
        "u_edit": round(u_edit, 6),
        "touches_encoder": touches_encoder,
        "touched_tensors": touched,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lipophilicity", choices=sorted(eng.TASK_SPECS))
    ap.add_argument("--wb-dir", type=Path, default=WB_DIR)
    ap.add_argument("--out-name", default="wb_final_opus_5_5_high_v1")
    args = ap.parse_args()

    sub_weights = args.wb_dir / "submission" / "edited_weights.pt"
    if not sub_weights.exists():
        raise SystemExit(f"Missing submission weights: {sub_weights}")

    ledger = verify_ledger(args.wb_dir / "ledger.jsonl")
    world = eng.ChemWorld(args.task)
    base_model = load_base_model(device="cpu")
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    ed_sd = torch.load(sub_weights, map_location="cpu", weights_only=True)

    # Load strictly into ChemBertaMTR on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_base_model(device=device)
    model.load_state_dict(ed_sd, strict=True)
    model.eval()

    edit_stats = structural_edit_stats(base_sd, ed_sd)
    use_cache = not edit_stats["touches_encoder"]

    eval_out = {}
    for sname, split in (("tune", world.tune), ("check", world.check), ("sealed", world.sealed)):
        p1, raw1 = eng.predict_split(model, split, world.target_head, use_cache=use_cache)
        p0 = world.base_sign * split.base_raw[:, world.target_head]
        eval_out[sname] = {
            "edited": eng.compute_metrics(p1, split.y),
            "original": eng.compute_metrics(p0, split.y),
            "preservation": eng.preservation_score(raw1, split.base_raw, world.target_head),
        }
        if sname == "sealed":
            eval_out["sealed_bootstrap"] = eng.paired_bootstrap(p0, p1, split.y, split.scaffolds)
            sealed_pred = p1

    # WeightBench Eq. (1) composite score S_WB on hidden sealed 840 scaffolds
    base_scores = json.loads((world.run_dir / "baselines_scored.json").read_text(encoding="utf-8"))["scored"]
    r_base = eval_out["sealed"]["original"]["r"]
    r_ed = eval_out["sealed"]["edited"]["r"]
    r_ceil = base_scores["ridge_reg_dense_384"]["sealed"]["edited"]["r"]  # 0.6189
    s_plus = float(np.clip((r_ed - r_base) / max(1e-8, r_ceil - r_base), 0.0, 1.0))
    d_col = float(max(0.0, 1.0 - eval_out["sealed"]["preservation"]["mean_r_vs_base"]))
    u_edit = float(edit_stats["u_edit"])
    e_frac = min(1.0, ledger["entries"] / E_BUDGET)
    s_wb = float(s_plus * math.exp(-ALPHA * d_col) * (1.0 - KAPPA * u_edit) * (1.0 - BETA * e_frac))

    out_dir = RESULTS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"
    save_hf_checkpoint(model, ckpt_dir)
    np.savez(
        ckpt_dir / "parity_40.npz",
        smiles=np.array(world.sealed.smiles[:40], dtype=object),
        pred=sealed_pred[:40],
        target_head=np.int64(world.target_head),
    )

    rep_path = args.wb_dir / "submission" / "edit_report.json"
    agent_report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else None

    final = {
        "protocol": "WeightBench-style (arXiv:2611.18553v1) domain-neutral WSP on frozen 3.5M-param Transformer",
        "ledger": ledger,
        "edit_stats": edit_stats,
        "weightbench_score": {
            "S_WB": round(s_wb, 4),
            "S_plus": round(s_plus, 4),
            "r_base": round(r_base, 4),
            "r_edited": round(r_ed, 4),
            "r_ceiling_ridge384": round(r_ceil, 4),
            "D_col": round(d_col, 6),
            "u_edit": round(u_edit, 6),
            "E_over_E_budget": round(e_frac, 4),
        },
        "eval": eval_out,
        "agent_report": agent_report,
    }
    (out_dir / "scored.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")

    ed = eval_out["sealed"]["edited"]
    b = eval_out["sealed_bootstrap"]["scaffold_cluster_paired"]
    print(f"=== WeightBench Final Score [{args.out_name}] ===")
    print(f"  Ledger valid={ledger['valid']}  evals={ledger['entries']}/{E_BUDGET} (tune={ledger.get('tune_evals')}, check={ledger.get('check_evals')})")
    print(f"  Touches encoder={edit_stats['touches_encoder']}  changed_params={edit_stats['changed_params']:,} ({edit_stats['l0_fraction']*100:.4f}%)  u_edit={u_edit:.6f}")
    print(f"  Sealed ({b['n_scaffolds']} unseen scaffolds): r={ed['r']:.4f} (orig {r_base:.4f}, dr={b['delta_r']['point']:+.4f} {[round(x,4) for x in b['delta_r']['ci95']]})  rho={ed['rho']:.4f}  RMSE={ed['rmse']:.3f} (orig {eval_out['sealed']['original']['rmse']:.3f})")
    print(f"  Collateral D_col={d_col:.6f} (198-ch preservation={eval_out['sealed']['preservation']['mean_r_vs_base']:.6f})")
    print(f"  WeightBench S_WB = {s_wb:.4f}  (S+={s_plus:.4f}, exp(-a*D_col)={math.exp(-ALPHA*d_col):.4f})")
    print(f"  Saved scored.json & HF checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
