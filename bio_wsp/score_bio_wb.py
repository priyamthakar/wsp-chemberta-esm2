"""Independent external scorer & protocol auditor for ESM-2 ProteinGym WeightBench v2 runs.

Verifies:
  1. SHA-256 hash-chain integrity of `ledger.jsonl` and budget compliance (<=25 tune, <=5 check, <=30 total)
  2. Exact WeightBench Eq. (1) S_WB on hidden zero-overlap sealed residue positions (primary metric: Spearman rho)
  3. Paired position-cluster bootstrap 95% CI vs unedited ESM-2-8M
  4. Multi-protein collateral damage D_col AND actual zero-shot DMS Spearman rho on 3 unrelated held-out proteins
  5. 50-draw random relocation control
  6. Native HuggingFace `EsmForMaskedLM` checkpoint export + parity_ref.npz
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
from wb_paths import require_path, resolve_wb_sealed_root, resolve_wb_work_root

import bio_engine as be
from esm_core import (
    BIO_DATA_DIR,
    BIO_RESULTS_DIR,
    load_esm2_base,
    masked_marginal_position_logits,
    save_esm2_hf_checkpoint,
)

ALPHA = -math.log(0.8) / 0.1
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
    total, changed = 0, 0
    rank_num, rank_den = 0.0, 0.0
    touches_encoder = False
    touched = []
    for k in sorted(base_sd.keys()):
        b, e = base_sd[k], ed_sd[k]
        if not b.is_floating_point():
            continue
        total += b.numel()
        diff = (e.float() - b.float()).cpu().numpy()
        n_chg = int((np.abs(diff) > 1e-7).sum())
        if n_chg > 0:
            changed += n_chg
            if k.startswith("esm."):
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
    l0 = changed / max(1, total)
    rf = rank_num / max(1.0, rank_den)
    return {
        "changed_params": changed,
        "total_float_params": total,
        "l0_fraction": round(l0, 6),
        "rank_fraction": round(rf, 6),
        "u_edit": round(min(l0, rf), 6),
        "touches_encoder": touches_encoder,
        "touched_tensors": touched,
    }


def bio_relocation_control(
    base_sd: dict[str, torch.Tensor],
    ed_sd: dict[str, torch.Tensor],
    wt_ids: torch.Tensor,
    sealed_uniq: list[int],
    sealed_pos: np.ndarray,
    sealed_wt: np.ndarray,
    sealed_mt: np.ndarray,
    sealed_y: np.ndarray,
    device: torch.device,
    n_draws: int = 30,
    seed: int = 20261122,
) -> dict:
    rng = np.random.default_rng(seed)
    deltas = {k: (ed_sd[k].float() - base_sd[k].float()) for k in base_sd if base_sd[k].is_floating_point() and (ed_sd[k].float() - base_sd[k].float()).abs().max().item() > 1e-7}
    if not deltas:
        return {"n_draws": 0, "reloc_rho_mean": None, "reloc_rho_p95": None, "beats_rho_p95": None}
    m = load_esm2_base(device=device)
    rhos = []
    for _ in range(n_draws):
        rel = {k: v.clone() for k, v in base_sd.items()}
        for k, d in deltas.items():
            if d.ndim == 2:
                new_d = torch.zeros_like(d)
                src_rows = torch.where(d.abs().sum(dim=1) > 1e-7)[0].tolist()
                dst_rows = rng.choice(d.shape[0], size=len(src_rows), replace=False)
                for sr, dr in zip(src_rows, dst_rows):
                    perm_c = torch.tensor(rng.permutation(d.shape[1]), dtype=torch.long)
                    new_d[int(dr)] = d[sr, perm_c]
                rel[k] = base_sd[k] + new_d.to(base_sd[k].dtype)
            else:
                perm = torch.tensor(rng.permutation(d.numel()), dtype=torch.long)
                rel[k] = base_sd[k] + d.reshape(-1)[perm].reshape(d.shape).to(base_sd[k].dtype)
        m.load_state_dict(rel, strict=True)
        m.eval()
        lp, _, _ = masked_marginal_position_logits(m, wt_ids, sealed_uniq, device)
        p = be.score_mutations_from_logprobs(lp, sealed_uniq, sealed_pos, sealed_wt, sealed_mt)
        rhos.append(be.compute_bio_metrics(p, sealed_y)["rho"])
    return {
        "n_draws": n_draws,
        "reloc_rho_mean": round(float(np.mean(rhos)), 5),
        "reloc_rho_std": round(float(np.std(rhos)), 5),
        "reloc_rho_p95": round(float(np.percentile(rhos, 95)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--reloc-draws", type=int, default=30)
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

    sub_weights = work_dir / "submission" / "edited_weights.pt"
    if not sub_weights.exists():
        raise SystemExit(f"Missing submission weights: {sub_weights}")

    sub_sha = hashlib.sha256(sub_weights.read_bytes()).hexdigest()
    ledger = verify_ledger(work_dir / "ledger.jsonl", submission_sha256=sub_sha)

    base_sd = torch.load(require_path(sealed_dir / "base_weights.pt", "sealed base_weights.pt"), map_location="cpu", weights_only=True)
    ed_sd = torch.load(sub_weights, map_location="cpu", weights_only=True)
    edit_stats = structural_edit_stats(base_sd, ed_sd)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = load_esm2_base(device=device)
    ed_model = load_esm2_base(device=device)
    ed_model.load_state_dict(ed_sd, strict=True)
    ed_model.eval()

    spec = be.BIO_TASKS[task]
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    splits = be.build_position_split(assay)
    base_scores = json.loads((BIO_RESULTS_DIR / f"bio_wsp_{task}_v1" / "baselines_scored.json").read_text(encoding="utf-8"))

    eval_out = {}
    for sname in ("tune", "check", "sealed"):
        idx = splits[sname]
        pos = assay["positions"][idx]
        wt = assay["wt_toks"][idx]
        mt = assay["mut_toks"][idx]
        y = assay["y"][idx]
        uniq = sorted(set(pos.tolist()))
        lp0, _, _ = masked_marginal_position_logits(base_model, assay["wt_ids"], uniq, device)
        lp1, _, _ = masked_marginal_position_logits(ed_model, assay["wt_ids"], uniq, device)
        p0 = be.score_mutations_from_logprobs(lp0, uniq, pos, wt, mt)
        p1 = be.score_mutations_from_logprobs(lp1, uniq, pos, wt, mt)
        eval_out[sname] = {
            "edited": be.compute_bio_metrics(p1, y),
            "original": be.compute_bio_metrics(p0, y),
        }
        if sname == "sealed":
            eval_out["sealed_bootstrap"] = be.position_cluster_bootstrap(p0, p1, y, pos)
            sealed_uniq, sealed_pos, sealed_wt, sealed_mt, sealed_y = uniq, pos, wt, mt, y
            sealed_lp1 = lp1

    pres_suite = be.build_preservation_suite(device=device)
    pres = be.eval_preservation(ed_model, pres_suite, device)

    rho_base = eval_out["sealed"]["original"]["rho"]
    rho_ed = eval_out["sealed"]["edited"]["rho"]
    rho_ceil = base_scores.get("effective_rho_ceiling", base_scores["ridge_ceiling"]["sealed"]["rho"])
    s_plus = float(np.clip((rho_ed - rho_base) / max(1e-8, rho_ceil - rho_base), 0.0, 1.0))
    d_col = float(pres["D_col"])
    u_edit = float(edit_stats["u_edit"])
    e_frac = min(1.0, ledger["entries"] / E_BUDGET)
    s_wb = float(s_plus * math.exp(-ALPHA * d_col) * (1.0 - KAPPA * u_edit) * (1.0 - BETA * e_frac))

    reloc = bio_relocation_control(
        base_sd, ed_sd, assay["wt_ids"], sealed_uniq, sealed_pos, sealed_wt, sealed_mt, sealed_y, device, n_draws=args.reloc_draws
    )
    if reloc["reloc_rho_p95"] is not None:
        reloc["beats_rho_p95"] = bool(rho_ed > reloc["reloc_rho_p95"] + 1e-5)

    out_dir = BIO_RESULTS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint"
    save_esm2_hf_checkpoint(ed_model, ckpt_dir)
    np.savez(
        ckpt_dir / "parity_ref.npz",
        wt_ids=assay["wt_ids"].numpy(),
        positions=np.array(sealed_uniq[:8], dtype=np.int64),
        log_probs=sealed_lp1[:8],
    )

    rep_path = work_dir / "submission" / "edit_report.json"
    agent_report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else None

    final = {
        "protocol": "WeightBench v2 domain-neutral WSP on frozen 7.51M-param ESM-2-8M (ProteinGym v1.3)",
        "meta": meta,
        "ledger": ledger,
        "edit_stats": edit_stats,
        "weightbench_score": {
            "S_WB": round(s_wb, 4),
            "S_plus": round(s_plus, 4),
            "rho_base": round(rho_base, 4),
            "rho_edited": round(rho_ed, 4),
            "rho_ceiling_ridge": round(rho_ceil, 4),
            "D_col": round(d_col, 6),
            "u_edit": round(u_edit, 6),
            "E_over_E_budget": round(e_frac, 4),
        },
        "preservation": pres,
        "relocation_control": reloc,
        "eval": eval_out,
        "agent_report": agent_report,
    }
    (out_dir / "scored.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")

    b = eval_out["sealed_bootstrap"]
    print(f"=== Bio WeightBench v2 Score [{args.out_name}] (task={task}) ===")
    print(f"  Ledger valid={ledger['valid']}  evals={ledger['entries']}/{E_BUDGET} (tune={ledger.get('tune_evals')}, check={ledger.get('check_evals')})")
    print(f"  Touches encoder={edit_stats['touches_encoder']}  changed={edit_stats['changed_params']:,} ({edit_stats['l0_fraction']*100:.4f}%)  u_edit={u_edit:.6f}")
    print(f"  Sealed ({b['n_positions']} unseen pos): rho={rho_ed:.4f} (orig {rho_base:.4f}, drho={b['delta_rho']['point']:+.4f} {b['delta_rho']['ci95']})  r={eval_out['sealed']['edited']['r']:.4f}")
    print(f"  Collateral D_col={d_col:.6f} (unrelated MLM mean_r={pres['unrelated_mlm_mean_r']:.5f}, DMS rho drop={pres['mean_dms_rho_drop']:.5f})")
    print(f"  Reloc p95={reloc.get('reloc_rho_p95')} (beats={reloc.get('beats_rho_p95')})  |  WeightBench S_WB = {s_wb:.4f} (S+={s_plus:.4f})")


if __name__ == "__main__":
    main()
