"""Sign-aligned 50-draw relocation null audit for negated-head ChemBERTa tasks (ESOL and FreeSolv).

The original `chem_wsp/score_wb_v2.py` relocation control permuted deltas relative to
the raw pretrained row without preserving baseline sign negation on ESOL (`-head[112]`)
and FreeSolv (`-head[72]`). This script recomputes the 50-draw relocation null relative
to the sign-aligned baseline row (`base_sign * w_base`) and exports the verified ledger.

Writes:
  - paper/jcim/v3/audit/sign_aligned_relocation_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chem_wsp"))

import engine as eng  # noqa: E402
import model_core as mc  # noqa: E402


def main() -> None:
    device = torch.device("cpu")
    base_m = mc.load_base_model(device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}

    out = {
        "protocol": "50-draw relocation null relative to sign-aligned baseline row (base_sign * w_base, seed=20261122)",
        "runs": {},
    }

    specs = [
        ("esol", ["wb_v2_neon_t2", "wb_v2_neon_c2_s2", "wb_v2_neon_c2_s3"]),
        ("freesolv", ["wb_v2_neon_t3", "wb_v2_neon_c3_s2", "wb_v2_neon_c3_s3"]),
    ]
    for task, run_names in specs:
        world = eng.ChemWorld(task)
        th = world.target_head
        sgn = world.base_sign
        y_s = world.sealed.y.astype(np.float64)

        sa_base = {k: v.clone() for k, v in base_sd.items()}
        sa_base["regression.out_proj.weight"][th] = sgn * base_sd["regression.out_proj.weight"][th]
        sa_base["regression.out_proj.bias"][th] = sgn * base_sd["regression.out_proj.bias"][th]

        for rname in run_names:
            w_path = ROOT / "chem_wsp" / "results" / rname / "checkpoint" / "pytorch_model.bin"
            ed_sd = torch.load(w_path, map_location="cpu", weights_only=True)
            em = mc.load_base_model(device=device)
            em.load_state_dict(ed_sd, strict=True)
            em.eval()
            raw_e, _, _, _ = mc.batched_predict(em, world.sealed.input_ids, world.sealed.attention_mask, cached_cls=world.sealed.base_cls)
            r_ed = float(pearsonr(raw_e[:, th], y_s)[0])

            rng = np.random.default_rng(20261122)
            draw_rs = []
            changed_keys = [
                k for k in sa_base if sa_base[k].is_floating_point() and (ed_sd[k].float() - sa_base[k].float()).abs().max().item() > 1e-7
            ]
            for _ in range(50):
                rel_sd = {k: v.clone() for k, v in sa_base.items()}
                for k in changed_keys:
                    d = ed_sd[k].float() - sa_base[k].float()
                    if k == "regression.out_proj.weight":
                        new_d = torch.zeros_like(d)
                        for r_idx in torch.where(d.abs().sum(dim=1) > 1e-7)[0].tolist():
                            perm = torch.tensor(rng.permutation(d.shape[1]), dtype=torch.long)
                            new_d[r_idx] = d[r_idx, perm]
                        rel_sd[k] = sa_base[k] + new_d.to(sa_base[k].dtype)
                    elif k in ("regression.out_proj.bias", "norm_mean", "norm_std"):
                        rel_sd[k] = sa_base[k] + d.to(sa_base[k].dtype)
                    elif d.ndim == 2:
                        new_d = torch.zeros_like(d)
                        src_rows = torch.where(d.abs().sum(dim=1) > 1e-7)[0].tolist()
                        dst_rows = rng.choice(d.shape[0], size=len(src_rows), replace=False)
                        for s_r, d_r in zip(src_rows, dst_rows):
                            perm_c = torch.tensor(rng.permutation(d.shape[1]), dtype=torch.long)
                            new_d[int(d_r)] = d[s_r, perm_c]
                        rel_sd[k] = sa_base[k] + new_d.to(sa_base[k].dtype)
                    else:
                        perm = torch.tensor(rng.permutation(d.numel()), dtype=torch.long)
                        rel_sd[k] = sa_base[k] + d.reshape(-1)[perm].reshape(d.shape).to(sa_base[k].dtype)
                em.load_state_dict(rel_sd, strict=True)
                raw_r, _, _, _ = mc.batched_predict(em, world.sealed.input_ids, world.sealed.attention_mask, cached_cls=world.sealed.base_cls)
                draw_rs.append(float(pearsonr(raw_r[:, th], y_s)[0]))

            p95 = float(np.percentile(draw_rs, 95))
            out["runs"][rname] = {
                "task": task,
                "base_sign": sgn,
                "edited_r": round(r_ed, 4),
                "n_draws": 50,
                "sign_aligned_reloc_r_mean": round(float(np.mean(draw_rs)), 5),
                "sign_aligned_reloc_r_std": round(float(np.std(draw_rs)), 5),
                "sign_aligned_reloc_r_p95": round(p95, 5),
                "beats_sign_aligned_p95": bool(r_ed > p95),
            }
            print(f"{rname} ({task}): ed_r={r_ed:.4f}, mean={np.mean(draw_rs):.4f}, p95={p95:.4f}, beats={r_ed > p95}")

    out_path = HERE / "sign_aligned_relocation_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
