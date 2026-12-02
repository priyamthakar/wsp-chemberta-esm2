"""Matched-probe ESM-2 collateral audit (seeded-random 75 reference + 270 held-out complementary positions).

Evaluates all six archived Phase-1 ESM-2-8M WSP checkpoints alongside matched
Null-Space FT-Head, unconstrained FT-Head, and unconstrained FT-Full on the
exact same seeded-random probe partition (`bio_engine.SPLIT_SEED + 777`) used
in `bio_wsp/bio_engine.py` and `bio_wsp/run_heldout_collateral_v2.py`.

Records:
  - SVD rank and condition number of the 75 x 320 reference state matrix R
  - Equal-protein (3-protein macro) and position-weighted (270-position micro) D_col
  - Max absolute log-probability shift on reference and complementary probes
  - Decoder Frobenius norm, total checkpoint Frobenius norm, numerical rank, and
    effective spectral rank (`decoder_eff_rank`)

Writes:
  - paper/jcim/v3/audit/matched_collateral_audit.json
"""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "bio_wsp"))
sys.path.insert(0, str(HERE))

import bio_engine as beng  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, load_esm2_base, masked_marginal_position_logits  # noqa: E402
from standard_baselines_and_ft import esm_forward_grad, soft_corr_loss  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    base = load_esm2_base(device=device)
    base.eval()
    W0 = base.lm_head.decoder.weight.detach().clone().to(device)
    b0 = base.lm_head.bias.detach().clone().to(device)

    rng = np.random.default_rng(beng.SPLIT_SEED + 777)
    ref_hlms, ref_probes, comp_probes, pos_counts = [], [], [], {}
    for pname, csv_name in beng.PRESERVATION_ASSAYS:
        a = beng.load_single_mutant_assay(BIO_DATA_DIR / csv_name)
        all_pos = sorted(set(a["positions"].tolist()))
        r_pos = sorted(rng.choice(all_pos, size=min(25, len(all_pos)), replace=False).tolist())
        c_pos = [p for p in all_pos if p not in set(r_pos)]
        rlp, rhlm, _ = masked_marginal_position_logits(base, a["wt_ids"], r_pos, device, bs=16)
        clp, _, _ = masked_marginal_position_logits(base, a["wt_ids"], c_pos, device, bs=16)
        ref_hlms.append(rhlm)
        ref_probes.append((pname, a["wt_ids"], r_pos, rlp))
        comp_probes.append((pname, a["wt_ids"], c_pos, clp))
        pos_counts[pname] = len(c_pos)

    R = np.vstack(ref_hlms).astype(np.float64)
    _, S_r, Vt_r = np.linalg.svd(R, full_matrices=False)
    num_rank_R = int(np.sum(S_r > 1e-10 * S_r[0]))
    P_null = torch.tensor(np.eye(R.shape[1]) - Vt_r.T @ Vt_r, dtype=torch.float32, device=device)

    def eval_col(model, probes):
        per, all_rs, max_abs = {}, [], 0.0
        for pname, wt_ids, pos_list, base_lp in probes:
            lp, _, _ = masked_marginal_position_logits(model, wt_ids, pos_list, device, bs=16)
            rs = [
                float(pearsonr(base_lp[i, AA20_IDS], lp[i, AA20_IDS])[0]) if np.std(lp[i, AA20_IDS]) > 1e-8 else 0.0
                for i in range(len(pos_list))
            ]
            per[pname] = round(max(0.0, float(1.0 - np.mean(rs))), 6)
            all_rs.extend(rs)
            max_abs = max(max_abs, float(np.max(np.abs(lp[:, AA20_IDS] - base_lp[:, AA20_IDS]))))
        return {
            "mean_D_col": round(float(np.mean(list(per.values()))), 6),
            "pos_weighted_D_col": round(max(0.0, float(1.0 - np.mean(all_rs))), 6),
            "max_D_col": round(float(max(per.values())), 6),
            "max_abs_lp_diff": round(max_abs, 6),
            "per_protein": per,
        }

    def tensor_stats(sd):
        dW = (sd["lm_head.decoder.weight"].float() - W0.cpu().float()).numpy()
        frob = float(np.linalg.norm(dW))
        sv = np.linalg.svd(dW, compute_uv=False)
        rank_eps = int(np.sum(sv > 1e-5 * sv[0])) if sv[0] > 1e-12 else 0
        eff_rank = (
            float(np.exp(-np.sum((sv**2 / np.sum(sv**2)) * np.log(sv**2 / np.sum(sv**2) + 1e-30))))
            if sv[0] > 1e-12
            else 0.0
        )
        total_frob_sq = sum(
            float(((sd[k].float() - base.state_dict()[k].float()) ** 2).sum().item())
            for k in sd
            if sd[k].is_floating_point()
        )
        return {
            "decoder_frob": round(frob, 5),
            "total_frob": round(float(np.sqrt(total_frob_sq)), 5),
            "decoder_rank_1e5": rank_eps,
            "decoder_eff_rank": round(eff_rank, 2),
        }

    results = {
        "probe_protocol": "Matched seeded-random 75 reference + 270 held-out complementary positions (bio_engine.SPLIT_SEED + 777)",
        "pos_counts": pos_counts,
        "reference_matrix_svd": {
            "shape": list(R.shape),
            "numerical_rank": num_rank_R,
            "null_dim": R.shape[1] - num_rank_R,
            "s_max": round(float(S_r[0]), 4),
            "s_min": round(float(S_r[-1]), 6),
            "cond": round(float(S_r[0] / S_r[-1]), 2),
        },
        "wsp_archived": {},
        "esm_nullspace_ft": {},
        "esm_ft_head": {},
        "esm_ft_full": {},
    }

    for label in ("gb1_s1", "gb1_s2", "gfp_s1", "gfp_s2", "sumo1_s1", "sumo1_s2"):
        sd = torch.load(ROOT / f"bio_wsp/results/bio_v2_neon_{label}/checkpoint/pytorch_model.bin", map_location="cpu", weights_only=True)
        m = load_esm2_base(device=device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        results["wsp_archived"][label] = {
            "ref_collateral": eval_col(m, ref_probes),
            "comp_collateral": eval_col(m, comp_probes),
            "tensor_stats": tensor_stats(sd),
        }

    for task in ("gb1", "gfp", "sumo1"):
        assay = beng.load_single_mutant_assay(BIO_DATA_DIR / beng.BIO_TASKS[task]["csv"])
        splits = beng.build_position_split(assay, seed=beng.SPLIT_SEED)
        wt_ids = assay["wt_ids"]

        def prep(sname):
            idx = splits[sname]
            pos, wt, mt, y = assay["positions"][idx], assay["wt_toks"][idx], assay["mut_toks"][idx], assay["y"][idx]
            uniq = sorted(set(pos.tolist()))
            p2r = {int(p): i for i, p in enumerate(uniq)}
            rows = np.array([p2r[int(p)] for p in pos], dtype=np.int64)
            _, h_lm, _ = masked_marginal_position_logits(base, wt_ids, uniq, device, bs=16)
            return dict(pos=pos, wt=wt, mt=mt, y=y, uniq=uniq, rows=rows, h_lm=torch.tensor(h_lm, dtype=torch.float32))

        tr, ch, se = prep("tune"), prep("check"), prep("sealed")
        rows_tr = torch.tensor(tr["rows"], dtype=torch.long)
        wt_tr, mt_tr = torch.tensor(tr["wt"], dtype=torch.long), torch.tensor(tr["mt"], dtype=torch.long)
        y_tr_t = torch.tensor(tr["y"], dtype=torch.float32)
        rows_ch = torch.tensor(ch["rows"], dtype=torch.long)
        wt_ch, mt_ch = torch.tensor(ch["wt"], dtype=torch.long), torch.tensor(ch["mt"], dtype=torch.long)

        # Null-Space FT-Head
        best_c, best_sd, best_cfg = -1e9, None, None
        for lr in (3e-3, 1e-2):
            for l2 in (1e-2, 1e-1, 1.0):
                torch.manual_seed(20261125)
                dW = torch.zeros_like(W0, requires_grad=True)
                opt = torch.optim.Adam([dW], lr=lr)
                for ep in range(80):
                    opt.zero_grad()
                    dW_proj = torch.zeros_like(dW)
                    dW_proj[AA20_IDS] = dW[AA20_IDS] @ P_null
                    lp = F.log_softmax(F.linear(tr["h_lm"], W0 + dW_proj, b0), dim=-1)
                    loss = soft_corr_loss(lp[rows_tr, mt_tr] - lp[rows_tr, wt_tr], y_tr_t) + l2 * (dW_proj[AA20_IDS] ** 2).mean()
                    loss.backward()
                    opt.step()
                    if (ep + 1) % 10 == 0:
                        with torch.no_grad():
                            dW_p = torch.zeros_like(dW)
                            dW_p[AA20_IDS] = dW[AA20_IDS] @ P_null
                            lc = F.log_softmax(F.linear(ch["h_lm"], W0 + dW_p, b0), dim=-1)
                            rc_v = float(spearmanr((lc[rows_ch, mt_ch] - lc[rows_ch, wt_ch]).numpy(), ch["y"])[0])
                        if rc_v > best_c:
                            best_c = rc_v
                            sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
                            sd["lm_head.decoder.weight"] = (W0 + dW_p).detach().cpu()
                            best_sd, best_cfg = sd, {"lr": lr, "l2": l2, "ep": ep + 1}

        m = load_esm2_base(device=device)
        m.load_state_dict(best_sd, strict=True)
        m.eval()
        lp_se, _, _ = masked_marginal_position_logits(m, wt_ids, se["uniq"], device, bs=16)
        p_se = beng.score_mutations_from_logprobs(lp_se, se["uniq"], se["pos"], se["wt"], se["mt"])
        results["esm_nullspace_ft"][task] = {
            "cfg": best_cfg,
            "check_rho": round(best_c, 4),
            "sealed_rho": round(float(spearmanr(p_se, se["y"])[0]), 4),
            "ref_collateral": eval_col(m, ref_probes),
            "comp_collateral": eval_col(m, comp_probes),
            "tensor_stats": tensor_stats(best_sd),
        }

        # Unconstrained FT-Head
        best_c, best_sd, best_cfg = -1e9, None, None
        for lr in (3e-3, 1e-2):
            for wd in (1e-1, 1.0):
                torch.manual_seed(20261125)
                m_t = load_esm2_base(device=device)
                for p in m_t.parameters():
                    p.requires_grad = False
                m_t.lm_head.decoder.weight.requires_grad = True
                m_t.lm_head.bias.requires_grad = True
                opt = torch.optim.AdamW([m_t.lm_head.decoder.weight, m_t.lm_head.bias], lr=lr, weight_decay=wd)
                for ep in range(60):
                    opt.zero_grad()
                    lp = F.log_softmax(F.linear(tr["h_lm"], m_t.lm_head.decoder.weight, m_t.lm_head.bias), dim=-1)
                    loss = soft_corr_loss(lp[rows_tr, mt_tr] - lp[rows_tr, wt_tr], y_tr_t)
                    loss.backward()
                    opt.step()
                    if (ep + 1) % 10 == 0:
                        with torch.no_grad():
                            lc = F.log_softmax(F.linear(ch["h_lm"], m_t.lm_head.decoder.weight, m_t.lm_head.bias), dim=-1)
                            rc_v = float(spearmanr((lc[rows_ch, mt_ch] - lc[rows_ch, wt_ch]).numpy(), ch["y"])[0])
                        if rc_v > best_c:
                            best_c, best_sd, best_cfg = rc_v, copy.deepcopy(m_t.state_dict()), {"lr": lr, "wd": wd, "epoch": ep + 1}

        m = load_esm2_base(device=device)
        m.load_state_dict(best_sd, strict=True)
        m.eval()
        lp_se, _, _ = masked_marginal_position_logits(m, wt_ids, se["uniq"], device, bs=16)
        p_se = beng.score_mutations_from_logprobs(lp_se, se["uniq"], se["pos"], se["wt"], se["mt"])
        results["esm_ft_head"][task] = {
            "cfg": best_cfg,
            "check_rho": round(best_c, 4),
            "sealed_rho": round(float(spearmanr(p_se, se["y"])[0]), 4),
            "ref_collateral": eval_col(m, ref_probes),
            "comp_collateral": eval_col(m, comp_probes),
            "tensor_stats": tensor_stats(best_sd),
        }

        # Unconstrained FT-Full (position mini-batch size 4)
        best_c, best_sd, best_cfg = -1e9, None, None
        B_tr = len(tr["uniq"])
        inp_tr = wt_ids.detach().clone().long().unsqueeze(0).repeat(B_tr, 1)
        for i, p in enumerate(tr["uniq"]):
            inp_tr[i, p] = 32
        pos_tr_t = torch.tensor(tr["uniq"], dtype=torch.long)
        for lr in (5e-5, 2e-4):
            torch.manual_seed(20261125)
            m_t = load_esm2_base(device=device)
            opt = torch.optim.AdamW(m_t.parameters(), lr=lr, weight_decay=1e-2)
            for ep in range(6):
                m_t.train()
                perm_p = torch.randperm(B_tr)
                for s in range(0, B_tr, 4):
                    p_idx = perm_p[s : s + 4]
                    in_batch = torch.isin(rows_tr, p_idx)
                    if int(in_batch.sum()) < 4:
                        continue
                    opt.zero_grad()
                    logits_all, _, _ = esm_forward_grad(m_t, inp_tr[p_idx])
                    logits = logits_all[torch.arange(len(p_idx)), pos_tr_t[p_idx]]
                    lp = F.log_softmax(logits, dim=-1)
                    g2l = torch.full((B_tr,), -1, dtype=torch.long)
                    g2l[p_idx] = torch.arange(len(p_idx))
                    loc_rows = g2l[rows_tr[in_batch]]
                    loss = soft_corr_loss(lp[loc_rows, mt_tr[in_batch]] - lp[loc_rows, wt_tr[in_batch]], y_tr_t[in_batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m_t.parameters(), 1.0)
                    opt.step()
                m_t.eval()
                lp_c, _, _ = masked_marginal_position_logits(m_t, wt_ids, ch["uniq"], device, bs=8)
                pc = beng.score_mutations_from_logprobs(lp_c, ch["uniq"], ch["pos"], ch["wt"], ch["mt"])
                rc_v = float(spearmanr(pc, ch["y"])[0])
                if rc_v > best_c:
                    best_c, best_sd, best_cfg = rc_v, copy.deepcopy(m_t.state_dict()), {"lr": lr, "epoch": ep + 1}
            del m_t, opt
            gc.collect()

        m = load_esm2_base(device=device)
        m.load_state_dict(best_sd, strict=True)
        m.eval()
        lp_se, _, _ = masked_marginal_position_logits(m, wt_ids, se["uniq"], device, bs=8)
        p_se = beng.score_mutations_from_logprobs(lp_se, se["uniq"], se["pos"], se["wt"], se["mt"])
        results["esm_ft_full"][task] = {
            "cfg": best_cfg,
            "check_rho": round(best_c, 4),
            "sealed_rho": round(float(spearmanr(p_se, se["y"])[0]), 4),
            "ref_collateral": eval_col(m, ref_probes),
            "comp_collateral": eval_col(m, comp_probes),
            "tensor_stats": tensor_stats(best_sd),
        }
        del m
        gc.collect()

    out_path = HERE / "matched_collateral_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
