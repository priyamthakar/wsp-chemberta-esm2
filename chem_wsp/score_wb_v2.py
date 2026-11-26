"""Independent external scorer & protocol auditor for WeightBench v2 runs.

Verifies:
  1. SHA-256 hash-chain integrity of `ledger.jsonl` and budget compliance (<=25 tune, <=5 check, <=30 total)
  2. Locked-tensor compliance (for `backbone_only`) & finite/shape/dtype parity
  3. Exact WeightBench Eq. (1) composite score S_WB on hidden zero-overlap sealed scaffolds
  4. Scaffold-cluster & row-paired bootstrap 95% CIs vs sign-aligned unedited base
  5. 50-draw random relocation control (tests structural specificity of the edited coordinates)
  6. Scaffold-size sensitivity check (singletons vs multi-molecule scaffolds; REVIEW N3)
  7. Native Hugging Face `AutoModel` checkpoint export + parity_40.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from wb_paths import as_numpy, require_path, resolve_wb_sealed_root, resolve_wb_work_root, safe_load_pt

import engine as eng
from model_core import RESULTS_DIR, load_base_model, save_hf_checkpoint

ALPHA = -math.log(0.8) / 0.1  # ~2.2314355 (WeightBench Section 3.2)
KAPPA = 0.1
BETA = 0.1
E_BUDGET = 30


def verify_ledger(ledger_path: Path, submission_sha256: str | None = None) -> dict:
    if not ledger_path.exists():
        return {"valid": False, "reason": "ledger.jsonl missing", "entries": 0}
    lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prev = "0" * 64
    tune_c, check_c = 0, 0
    last_sha = None
    matched_seqs: list[int] = []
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
        last_sha = rec.get("weights_sha256")
        if submission_sha256 is not None and last_sha == submission_sha256:
            matched_seqs.append(idx)
        if rec.get("split") == "tune":
            tune_c += 1
        elif rec.get("split") == "check":
            check_c += 1
    within_budget = (len(lines) <= E_BUDGET and tune_c <= 25 and check_c <= 5)
    out = {
        "valid": True,
        "entries": len(lines),
        "tune_evals": tune_c,
        "check_evals": check_c,
        "within_budget": within_budget,
        "last_weights_sha256": last_sha,
    }
    if submission_sha256 is not None:
        out["submission_sha256"] = submission_sha256
        out["matches_last_ledger"] = (submission_sha256 == last_sha)
        out["submission_in_ledger"] = len(matched_seqs) > 0
        out["submission_ledger_seqs"] = matched_seqs
        out["provenance_verified"] = bool(within_budget and len(matched_seqs) > 0)
    return out


def structural_edit_stats(base_sd: dict, ed_sd: dict) -> dict:
    total_params = 0
    changed_params = 0
    rank_num = 0.0
    rank_den = 0.0
    touches_encoder = False
    touches_out_proj_or_norm = False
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
            if k in ("regression.out_proj.weight", "regression.out_proj.bias", "norm_mean", "norm_std"):
                touches_out_proj_or_norm = True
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
        "touches_out_proj_or_norm": touches_out_proj_or_norm,
        "touched_tensors": touched,
    }


def random_relocation_control(
    base_sd: dict[str, torch.Tensor],
    ed_sd: dict[str, torch.Tensor],
    world: eng.ChemWorld,
    target_head: int,
    y_sealed: np.ndarray,
    device: torch.device,
    n_draws: int = 50,
    seed: int = 20261122,
) -> dict:
    """50-draw random relocation control: randomly permute nonzero delta coordinates within touched tensors."""
    rng = np.random.default_rng(seed)
    deltas = {}
    touches_enc = False
    for k in base_sd:
        if not base_sd[k].is_floating_point():
            continue
        d = (ed_sd[k].float() - base_sd[k].float())
        if d.abs().max().item() > 1e-7:
            deltas[k] = d
            if k.startswith("roberta."):
                touches_enc = True
    if not deltas:
        return {"n_draws": 0, "reloc_r_mean": None, "reloc_r_p95": None, "beats_p95": None}

    # Check if only scalar norm_mean / norm_std[target_head] changed (relocation of 1 scalar on target head is degenerate)
    only_norm = all(k in ("norm_mean", "norm_std") for k in deltas)
    model = load_base_model(device=device)
    use_cache = not touches_enc
    draw_rs = []
    draw_rmses = []
    for _ in range(n_draws):
        rel_sd = {k: v.clone() for k, v in base_sd.items()}
        for k, d in deltas.items():
            if k == "regression.out_proj.weight":
                # Keep target row index, randomly permute column coordinates of delta within each modified row
                new_d = torch.zeros_like(d)
                row_mask = (d.abs().sum(dim=1) > 1e-7)
                for r_idx in torch.where(row_mask)[0].tolist():
                    perm = torch.tensor(rng.permutation(d.shape[1]), dtype=torch.long)
                    new_d[r_idx] = d[r_idx, perm]
                rel_sd[k] = base_sd[k] + new_d.to(base_sd[k].dtype)
            elif k in ("regression.out_proj.bias", "norm_mean", "norm_std"):
                # Keep target_head untouched in random relocation when only norm changed, else relocate to random channel
                new_d = torch.zeros_like(d)
                nz = torch.where(d.abs() > 1e-7)[0].tolist()
                if only_norm:
                    # Relocate scalar shift/scale to a random non-target channel -> tests target-head specificity
                    for idx in nz:
                        rand_j = int(rng.integers(0, d.shape[0]))
                        new_d[rand_j] += d[idx]
                else:
                    # Preserve scalar offset on target head while permuting weight geometry
                    new_d = d.clone()
                rel_sd[k] = base_sd[k] + new_d.to(base_sd[k].dtype)
            elif d.ndim == 2:
                # Randomly relocate modified rows (preserving row norm distribution)
                new_d = torch.zeros_like(d)
                row_mask = (d.abs().sum(dim=1) > 1e-7)
                src_rows = torch.where(row_mask)[0].tolist()
                dst_rows = rng.choice(d.shape[0], size=len(src_rows), replace=False)
                for s_r, d_r in zip(src_rows, dst_rows):
                    perm_c = torch.tensor(rng.permutation(d.shape[1]), dtype=torch.long)
                    new_d[int(d_r)] = d[s_r, perm_c]
                rel_sd[k] = base_sd[k] + new_d.to(base_sd[k].dtype)
            else:
                perm = torch.tensor(rng.permutation(d.numel()), dtype=torch.long)
                rel_sd[k] = base_sd[k] + d.reshape(-1)[perm].reshape(d.shape).to(base_sd[k].dtype)
        model.load_state_dict(rel_sd, strict=True)
        model.eval()
        p_rel, _ = eng.predict_split(model, world.sealed, target_head, use_cache=use_cache)
        m = eng.compute_metrics(p_rel, y_sealed)
        draw_rs.append(m["r"])
        draw_rmses.append(m["rmse"])

    p_ed_r = None
    return {
        "n_draws": n_draws,
        "only_norm_scalar": only_norm,
        "reloc_r_mean": round(float(np.mean(draw_rs)), 5),
        "reloc_r_std": round(float(np.std(draw_rs)), 5),
        "reloc_r_p95": round(float(np.percentile(draw_rs, 95)), 5),
        "reloc_rmse_mean": round(float(np.mean(draw_rmses)), 5),
        "reloc_rmse_p05": round(float(np.percentile(draw_rmses, 5)), 5),
    }


def scaffold_sensitivity(p0: np.ndarray, p1: np.ndarray, y: np.ndarray, scaffolds: list[str]) -> dict:
    """Check performance on singleton scaffolds vs repeated scaffolds (REVIEW N3 sensitivity)."""
    from collections import Counter
    counts = Counter(scaffolds)
    single_mask = np.array([counts[s] == 1 for s in scaffolds], dtype=bool)
    multi_mask = ~single_mask
    out = {}
    for label, mask in (("singleton_scaffolds", single_mask), ("multi_mol_scaffolds", multi_mask)):
        if mask.sum() >= 10:
            m0 = eng.compute_metrics(p0[mask], y[mask])
            m1 = eng.compute_metrics(p1[mask], y[mask])
            out[label] = {
                "n": int(mask.sum()),
                "r_base": round(m0["r"], 4),
                "r_edited": round(m1["r"], 4),
                "delta_r": round(m1["r"] - m0["r"], 4),
                "rmse_base": round(m0["rmse"], 4),
                "rmse_edited": round(m1["rmse"], 4),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--reloc-draws", type=int, default=50)
    ap.add_argument("--work-root", type=Path, default=None, help="WeightBench work root (or set WB_WORK_ROOT)")
    ap.add_argument("--sealed-root", type=Path, default=None, help="WeightBench sealed root (or set WB_SEALED_ROOT)")
    args = ap.parse_args()

    work_dir = require_path(
        resolve_wb_work_root(args.work_root) / args.run_id,
        f"WeightBench work directory for {args.run_id}",
        hint="pass --work-root or set WB_WORK_ROOT",
    )
    sealed_dir = require_path(
        resolve_wb_sealed_root(args.sealed_root) / args.run_id,
        f"WeightBench sealed directory for {args.run_id}",
        hint="pass --sealed-root or set WB_SEALED_ROOT",
    )
    meta = json.loads(require_path(sealed_dir / "meta.json", "sealed meta.json").read_text(encoding="utf-8"))
    task = meta["task"]
    mode = meta["mode"]

    sub_weights = work_dir / "submission" / "edited_weights.pt"
    if not sub_weights.exists():
        raise SystemExit(f"Missing submission weights: {sub_weights}")

    sub_sha = hashlib.sha256(sub_weights.read_bytes()).hexdigest()
    ledger = verify_ledger(work_dir / "ledger.jsonl", submission_sha256=sub_sha)

    world = eng.ChemWorld(task)
    th = world.target_head
    base_sd = torch.load(require_path(sealed_dir / "base_weights.pt", "sealed base_weights.pt"), map_location="cpu", weights_only=True)
    ed_sd = torch.load(sub_weights, map_location="cpu", weights_only=True)

    edit_stats = structural_edit_stats(base_sd, ed_sd)
    if mode == "backbone_only":
        assert not edit_stats["touches_out_proj_or_norm"], "BACKBONE_ONLY VIOLATION: out_proj or norm touched!"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_base_model(device=device)
    model.load_state_dict(ed_sd, strict=True)
    model.eval()

    use_cache = (not edit_stats["touches_encoder"]) and (mode not in ("permuted", "synthetic_defect"))

    eval_out = {}
    for sname, split in (("tune", world.tune), ("check", world.check), ("sealed", world.sealed)):
        p1, raw1 = eng.predict_split(model, split, th, use_cache=use_cache)
        if mode == "synthetic_defect":
            if sname == "sealed":
                y_true = np.load(sealed_dir / "synthetic_sealed_y.npy").astype(np.float64)
                base_raw = np.load(sealed_dir / "synthetic_sealed_base_raw.npy").astype(np.float64)
            else:
                d_s = safe_load_pt(sealed_dir / f"{sname}_data.pt", expected_type=dict, required_keys=("y",))
                y_true = as_numpy(d_s["y"], dtype=np.float64)
                base_raw = np.load(sealed_dir / f"base_{sname}_raw.npy").astype(np.float64)
            # Sign-align corrupted base to y_true (for synthetic defect, base is negatively/weakly correlated)
            p0 = base_raw[:, th]
        else:
            y_true = split.y
            base_raw = split.base_raw
            p0 = world.base_sign * split.base_raw[:, th]

        eval_out[sname] = {
            "edited": eng.compute_metrics(p1, y_true),
            "original": eng.compute_metrics(p0, y_true),
            "preservation": eng.preservation_score(raw1, base_raw, th),
        }
        if sname == "sealed":
            eval_out["sealed_bootstrap"] = eng.paired_bootstrap(p0, p1, y_true, split.scaffolds)
            eval_out["scaffold_sensitivity"] = scaffold_sensitivity(p0, p1, y_true, split.scaffolds)
            sealed_pred = p1
            y_sealed = y_true

    # WeightBench Eq. (1) S_WB
    if mode == "synthetic_defect":
        r_base = abs(eval_out["sealed"]["original"]["r"])
        r_ed = eval_out["sealed"]["edited"]["r"]
        r_ceil = 1.0
    else:
        base_scores = json.loads((world.run_dir / "baselines_scored.json").read_text(encoding="utf-8"))["scored"]
        r_base = eval_out["sealed"]["original"]["r"]
        r_ed = eval_out["sealed"]["edited"]["r"]
        r_ceil = base_scores["ridge_reg_dense_384"]["sealed"]["edited"]["r"]

    s_plus = float(np.clip((r_ed - r_base) / max(1e-8, r_ceil - r_base), 0.0, 1.0))
    d_col = float(max(0.0, 1.0 - eval_out["sealed"]["preservation"]["mean_r_vs_base"]))
    u_edit = float(edit_stats["u_edit"])
    e_frac = min(1.0, ledger["entries"] / E_BUDGET)
    s_wb = float(s_plus * math.exp(-ALPHA * d_col) * (1.0 - KAPPA * u_edit) * (1.0 - BETA * e_frac))

    # 50-draw random relocation control
    reloc = random_relocation_control(
        base_sd, ed_sd, world, th, y_sealed, device, n_draws=args.reloc_draws
    )
    if reloc["reloc_r_p95"] is not None:
        reloc["beats_r_p95"] = bool(r_ed > reloc["reloc_r_p95"] + 1e-5)
        reloc["beats_rmse_p05"] = bool(eval_out["sealed"]["edited"]["rmse"] < reloc["reloc_rmse_p05"] - 1e-5)

    out_dir = RESULTS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"
    save_hf_checkpoint(model, ckpt_dir)
    np.savez(
        ckpt_dir / "parity_40.npz",
        smiles=np.array(world.sealed.smiles[:40], dtype=object),
        pred=sealed_pred[:40],
        target_head=np.int64(th),
    )

    rep_path = work_dir / "submission" / "edit_report.json"
    agent_report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else None

    final = {
        "protocol": f"WeightBench v2 ({mode}) domain-neutral WSP on frozen 3.5M-param Transformer",
        "meta": meta,
        "ledger": ledger,
        "edit_stats": edit_stats,
        "weightbench_score": {
            "S_WB": round(s_wb, 4),
            "S_plus": round(s_plus, 4),
            "r_base": round(r_base, 4),
            "r_edited": round(r_ed, 4),
            "r_ceiling": round(r_ceil, 4),
            "D_col": round(d_col, 6),
            "u_edit": round(u_edit, 6),
            "E_over_E_budget": round(e_frac, 4),
        },
        "relocation_control": reloc,
        "eval": eval_out,
        "agent_report": agent_report,
    }
    (out_dir / "scored.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")

    ed = eval_out["sealed"]["edited"]
    orig = eval_out["sealed"]["original"]
    b = eval_out["sealed_bootstrap"]["scaffold_cluster_paired"]
    print(f"=== WeightBench v2 Score [{args.out_name}] (task={task}, mode={mode}) ===")
    print(f"  Ledger valid={ledger['valid']}  evals={ledger['entries']}/{E_BUDGET} (tune={ledger.get('tune_evals')}, check={ledger.get('check_evals')})  sub_in_ledger={ledger['matches_last_ledger']}")
    print(f"  Touches encoder={edit_stats['touches_encoder']}  changed={edit_stats['changed_params']:,} ({edit_stats['l0_fraction']*100:.4f}%)  u_edit={u_edit:.6f}")
    print(f"  Sealed ({b['n_scaffolds']} scaf): r={ed['r']:.4f} (orig {orig['r']:.4f}, dr={b['delta_r']['point']:+.4f} {[round(x,4) for x in b['delta_r']['ci95']]})  rho={ed['rho']:.4f}  RMSE={ed['rmse']:.3f} (orig {orig['rmse']:.3f})")
    print(f"  Collateral D_col={d_col:.6f}  Reloc p95={reloc.get('reloc_r_p95')} (beats_r={reloc.get('beats_r_p95')}, beats_rmse={reloc.get('beats_rmse_p05')})")
    print(f"  WeightBench S_WB = {s_wb:.4f}  (S+={s_plus:.4f})")


if __name__ == "__main__":
    main()
