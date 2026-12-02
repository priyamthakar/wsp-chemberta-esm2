"""Standard cheminformatics baselines (ECFP4 + Ridge/RF/XGBoost) and gradient fine-tuning
(head-only & full-model, with collateral damage) on the exact frozen ChemBERTa-2 and ESM-2 splits.

Zero LLM spend; runs locally on CPU/GPU and writes:
  - paper/jcim/v3/audit/standard_baselines_and_ft.json
  - paper/jcim/v3/audit/standard_baselines_and_ft.md
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "chem_wsp"))
sys.path.insert(0, str(ROOT / "bio_wsp"))

import engine as ceng  # noqa: E402
from model_core import load_base_model as load_chem_base  # noqa: E402
import bio_engine as beng  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, load_esm2_base, masked_marginal_position_logits  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(20261125)
np.random.seed(20261125)


def ecfp4_matrix(smiles_list: list[str], radius: int = 2, nbits: int = 2048) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    X = np.zeros((len(smiles_list), nbits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = gen.GetFingerprint(mol)
            arr = np.zeros((nbits,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            X[i] = arr
    return X


def chem_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    return {
        "r": round(float(pearsonr(pred, y)[0]), 4),
        "rho": round(float(spearmanr(pred, y)[0]), 4),
        "rmse": round(float(np.sqrt(np.mean((pred - y) ** 2))), 4),
    }


def eval_chem_model(model, split, th: int, base_sign: float) -> tuple[dict, dict]:
    model.eval()
    raws = []
    with torch.no_grad():
        for i in range(0, len(split.y), 128):
            raw, _, _, _ = model(split.input_ids[i:i+128].to(device), split.attention_mask[i:i+128].to(device))
            raws.append(raw.cpu().numpy())
    raw_all = np.vstack(raws)
    pred = base_sign * raw_all[:, th]
    m = chem_metrics(pred, split.y)
    pres = ceng.preservation_score(raw_all, split.base_raw, th)
    return m, {"D_col": round(float(1.0 - pres["mean_r_vs_base"]), 6), "mean_r": round(float(pres["mean_r_vs_base"]), 6), "min_r": round(float(pres["min_r_vs_base"]), 6)}


def finetune_chem(world: ceng.ChemWorld, head_only: bool) -> dict:
    th = world.target_head
    sgn = world.base_sign
    lrs = [5e-3, 1e-2, 3e-2] if head_only else [5e-5, 2e-4]
    epochs = 80 if head_only else 6
    best_check = -1e9
    best_state = None
    best_cfg = None
    t0 = time.time()

    for lr in lrs:
        torch.manual_seed(20261125)
        model = load_chem_base(device=device)
        if head_only:
            for p in model.parameters():
                p.requires_grad = False
            model.regression.out_proj.weight.requires_grad = True
            model.regression.out_proj.bias.requires_grad = True
            opt = torch.optim.AdamW([model.regression.out_proj.weight, model.regression.out_proj.bias], lr=lr, weight_decay=1e-2)
            X_tr = world.tune.base_cls.to(device)
            y_tr = torch.tensor(world.tune.y, dtype=torch.float32, device=device)
            X_ch = world.check.base_cls.to(device)
            for ep in range(epochs):
                model.train()
                opt.zero_grad()
                raw, _, _ = model.forward_from_cls(X_tr)
                pred = sgn * raw[:, th]
                loss = F.mse_loss(pred, y_tr)
                loss.backward()
                # Zero grads on all rows except th so D_col stays identically 0
                with torch.no_grad():
                    mask = torch.zeros_like(model.regression.out_proj.weight.grad)
                    mask[th] = 1.0
                    model.regression.out_proj.weight.grad.mul_(mask)
                    bmask = torch.zeros_like(model.regression.out_proj.bias.grad)
                    bmask[th] = 1.0
                    model.regression.out_proj.bias.grad.mul_(bmask)
                opt.step()
                if (ep + 1) % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        raw_c, _, _ = model.forward_from_cls(X_ch)
                        rc = float(pearsonr((sgn * raw_c[:, th]).cpu().numpy(), world.check.y)[0])
                    if rc > best_check:
                        best_check = rc
                        best_state = copy.deepcopy(model.state_dict())
                        best_cfg = {"lr": lr, "epoch": ep + 1}
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            n = len(world.tune.y)
            y_tr = torch.tensor(world.tune.y, dtype=torch.float32, device=device)
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n)
                for i in range(0, n, 64):
                    idx = perm[i:i+64]
                    opt.zero_grad()
                    raw, _, _, _ = model(world.tune.input_ids[idx].to(device), world.tune.attention_mask[idx].to(device))
                    loss = F.mse_loss(sgn * raw[:, th], y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                mc, _ = eval_chem_model(model, world.check, th, sgn)
                if mc["r"] > best_check:
                    best_check = mc["r"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_cfg = {"lr": lr, "epoch": ep + 1}

    model = load_chem_base(device=device)
    model.load_state_dict(best_state, strict=True)
    sealed_m, sealed_col = eval_chem_model(model, world.sealed, th, sgn)
    return {
        "best_cfg": best_cfg,
        "check_r": round(best_check, 4),
        "sealed": sealed_m,
        "sealed_collateral": sealed_col,
        "wall_s": round(time.time() - t0, 1),
    }


def run_chemistry() -> dict:
    out = {}
    for task in ("lipophilicity", "esol", "freesolv"):
        print(f"[chem] {task}...", flush=True)
        world = ceng.ChemWorld(task)
        X_tr = ecfp4_matrix(world.tune.smiles)
        X_ch = ecfp4_matrix(world.check.smiles)
        X_se = ecfp4_matrix(world.sealed.smiles)
        y_tr, y_ch, y_se = world.tune.y, world.check.y, world.sealed.y

        # 1. ECFP4 + Ridge
        best_r, best_a, best_m = -1e9, None, None
        for a in (0.1, 1.0, 10.0, 50.0, 200.0, 1000.0):
            m = Ridge(alpha=a).fit(X_tr, y_tr)
            rc = float(pearsonr(m.predict(X_ch), y_ch)[0])
            if rc > best_r:
                best_r, best_a, best_m = rc, a, m
        ecfp_ridge = {"alpha": best_a, "check_r": round(best_r, 4), "sealed": chem_metrics(best_m.predict(X_se), y_se)}

        # 2. ECFP4 + RandomForest
        best_r, best_cfg, best_m = -1e9, None, None
        for md in (None, 16):
            for msl in (1, 3):
                m = RandomForestRegressor(n_estimators=200, max_depth=md, min_samples_leaf=msl, n_jobs=-1, random_state=20261125).fit(X_tr, y_tr)
                rc = float(pearsonr(m.predict(X_ch), y_ch)[0])
                if rc > best_r:
                    best_r, best_cfg, best_m = rc, {"max_depth": md, "min_samples_leaf": msl}, m
        ecfp_rf = {"cfg": best_cfg, "check_r": round(best_r, 4), "sealed": chem_metrics(best_m.predict(X_se), y_se)}

        # 3. ECFP4 + XGBoost
        best_r, best_cfg, best_m = -1e9, None, None
        for md in (4, 6):
            for lr in (0.05, 0.1):
                m = XGBRegressor(n_estimators=300, max_depth=md, learning_rate=lr, subsample=0.8, colsample_bytree=0.5,
                                 n_jobs=-1, random_state=20261125, verbosity=0).fit(X_tr, y_tr)
                rc = float(pearsonr(m.predict(X_ch), y_ch)[0])
                if rc > best_r:
                    best_r, best_cfg, best_m = rc, {"max_depth": md, "lr": lr}, m
        ecfp_xgb = {"cfg": best_cfg, "check_r": round(best_r, 4), "sealed": chem_metrics(best_m.predict(X_se), y_se)}

        # 4. Head-only and Full gradient fine-tuning
        ft_head = finetune_chem(world, head_only=True)
        ft_full = finetune_chem(world, head_only=False)

        out[task] = {
            "ecfp4_ridge": ecfp_ridge,
            "ecfp4_rf": ecfp_rf,
            "ecfp4_xgb": ecfp_xgb,
            "chemberta_ft_head": ft_head,
            "chemberta_ft_full": ft_full,
        }
        print(
            f"  {task}: ECFP4-Ridge={ecfp_ridge['sealed']['r']:.4f} RF={ecfp_rf['sealed']['r']:.4f} "
            f"XGB={ecfp_xgb['sealed']['r']:.4f} | FT-head={ft_head['sealed']['r']:.4f} (Dcol={ft_head['sealed_collateral']['D_col']:.6f}) "
            f"| FT-full={ft_full['sealed']['r']:.4f} (Dcol={ft_full['sealed_collateral']['D_col']:.6f}, min_r={ft_full['sealed_collateral']['min_r']:.4f})",
            flush=True,
        )
    return out


def esm_heldout_collateral(model, base_ref_lps: dict, comp_assays: dict) -> dict:
    """Measure collateral on the unseen complementary positions of PIN1, CALM1, UBC9 (not the 75 ref positions)."""
    dcols = {}
    for pname, (wt_ids, comp_pos, base_lp) in comp_assays.items():
        lp, _, _ = masked_marginal_position_logits(model, wt_ids, comp_pos, device)
        rs = []
        for i in range(len(comp_pos)):
            a = base_lp[i, AA20_IDS]
            b = lp[i, AA20_IDS]
            rs.append(float(pearsonr(a, b)[0]))
        dcols[pname] = round(float(1.0 - np.mean(rs)), 6)
    return {
        "per_protein": dcols,
        "mean_D_col": round(float(np.mean(list(dcols.values()))), 6),
        "max_D_col": round(float(max(dcols.values())), 6),
    }


def soft_corr_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = pred - pred.mean()
    t = y - y.mean()
    corr = (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum() + 1e-8) + 1e-8)
    return 1.0 - corr


def esm_forward_grad(model, input_ids: torch.Tensor):
    """Differentiable forward pass matching Esm2MLM.forward (which has @torch.no_grad())."""
    attn = input_ids.ne(model.pad_token_id).long()
    x = model.esm.embeddings.word_embeddings(input_ids)
    if model.token_dropout:
        mask_loc = (input_ids == model.mask_token_id).unsqueeze(-1)
        x = x.masked_fill(mask_loc, 0.0)
        mask_ratio_train = 0.15 * 0.8
        src_lengths = attn.sum(-1)
        mask_ratio_observed = (input_ids == model.mask_token_id).sum(-1).float() / src_lengths.float().clamp(min=1.0)
        scale = ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_observed).clamp(min=1e-6))[:, None, None]
        x = x * scale.to(x.dtype)
    x = x * attn.unsqueeze(-1).to(x.dtype)
    attn_bias = (1.0 - attn[:, None, None, :].float()) * -10000.0
    inv_freq = model.esm.rotary_embeddings.inv_freq
    for layer in model.esm.encoder.layer:
        x = layer(x, attn_bias, inv_freq)
    h_last = model.esm.encoder.emb_layer_norm_after(x)
    h_lm = model.lm_head.layer_norm(F.gelu(model.lm_head.dense(h_last)))
    logits = model.lm_head.decoder(h_lm) + model.lm_head.bias
    return logits, h_lm, h_last


def run_biology() -> dict:
    base_model = load_esm2_base(device=device)
    # Build complementary held-out collateral positions on PIN1, CALM1, UBC9
    # Match bio_wsp/bio_engine.py:232-241 and run_heldout_collateral_v2.py:70-76 exactly:
    # seeded-random 25 reference positions per protein (SPLIT_SEED + 777); remaining 270 are complementary.
    comp_assays = {}
    rng_ref = np.random.default_rng(beng.SPLIT_SEED + 777)
    for pname, csv_name in beng.PRESERVATION_ASSAYS:
        a = beng.load_single_mutant_assay(BIO_DATA_DIR / csv_name)
        all_pos = sorted(set(a["positions"].tolist()))
        ref_set = set(rng_ref.choice(all_pos, size=min(25, len(all_pos)), replace=False).tolist())
        comp_pos = [p for p in all_pos if p not in ref_set]
        base_lp, _, _ = masked_marginal_position_logits(base_model, a["wt_ids"], comp_pos, device)
        comp_assays[pname] = (a["wt_ids"], comp_pos, base_lp)

    out = {}
    for task in ("gb1", "gfp", "sumo1"):
        print(f"[bio] {task}...", flush=True)
        assay = beng.load_single_mutant_assay(BIO_DATA_DIR / beng.BIO_TASKS[task]["csv"])
        splits = beng.build_position_split(assay, seed=beng.SPLIT_SEED)
        wt_ids = assay["wt_ids"]

        def get_split(name):
            idx = splits[name]
            pos = assay["positions"][idx]
            wt = assay["wt_toks"][idx]
            mt = assay["mut_toks"][idx]
            y = assay["y"][idx]
            uniq = sorted(set(pos.tolist()))
            p2r = {int(p): i for i, p in enumerate(uniq)}
            rows = np.array([p2r[int(p)] for p in pos], dtype=np.int64)
            return dict(pos=pos, wt=wt, mt=mt, y=y, uniq=uniq, rows=rows)

        sp_tr, sp_ch, sp_se = get_split("tune"), get_split("check"), get_split("sealed")

        # Cache h_lm for fast head-only fine-tuning
        with torch.no_grad():
            _, h_tr_np, _ = masked_marginal_position_logits(base_model, wt_ids, sp_tr["uniq"], device)
            _, h_ch_np, _ = masked_marginal_position_logits(base_model, wt_ids, sp_ch["uniq"], device)
            h_tr = torch.tensor(h_tr_np, dtype=torch.float32, device=device)
            h_ch = torch.tensor(h_ch_np, dtype=torch.float32, device=device)

        # 1. Head-only fine-tuning (lm_head.decoder.weight + bias)
        t0 = time.time()
        best_c, best_sd, best_cfg = -1e9, None, None
        rows_tr = torch.tensor(sp_tr["rows"], dtype=torch.long, device=device)
        wt_tr = torch.tensor(sp_tr["wt"], dtype=torch.long, device=device)
        mt_tr = torch.tensor(sp_tr["mt"], dtype=torch.long, device=device)
        y_tr_t = torch.tensor(sp_tr["y"], dtype=torch.float32, device=device)
        rows_ch = torch.tensor(sp_ch["rows"], dtype=torch.long, device=device)
        wt_ch = torch.tensor(sp_ch["wt"], dtype=torch.long, device=device)
        mt_ch = torch.tensor(sp_ch["mt"], dtype=torch.long, device=device)

        for lr in (3e-3, 1e-2):
            for wd in (1e-1, 1.0):
                torch.manual_seed(20261125)
                m = load_esm2_base(device=device)
                for p in m.parameters():
                    p.requires_grad = False
                m.lm_head.decoder.weight.requires_grad = True
                m.lm_head.bias.requires_grad = True
                opt = torch.optim.AdamW([m.lm_head.decoder.weight, m.lm_head.bias], lr=lr, weight_decay=wd)
                for ep in range(60):
                    opt.zero_grad()
                    logits = F.linear(h_tr, m.lm_head.decoder.weight, m.lm_head.bias)
                    lp = F.log_softmax(logits, dim=-1)
                    pred = lp[rows_tr, mt_tr] - lp[rows_tr, wt_tr]
                    loss = soft_corr_loss(pred, y_tr_t)
                    loss.backward()
                    opt.step()
                    if (ep + 1) % 10 == 0:
                        with torch.no_grad():
                            lc = F.log_softmax(F.linear(h_ch, m.lm_head.decoder.weight, m.lm_head.bias), dim=-1)
                            pc = (lc[rows_ch, mt_ch] - lc[rows_ch, wt_ch]).cpu().numpy()
                            rc = float(spearmanr(pc, sp_ch["y"])[0])
                        if rc > best_c:
                            best_c = rc
                            best_sd = copy.deepcopy(m.state_dict())
                            best_cfg = {"lr": lr, "wd": wd, "epoch": ep + 1}

        m_head = load_esm2_base(device=device)
        m_head.load_state_dict(best_sd, strict=True)
        m_head.eval()
        lp_se, _, _ = masked_marginal_position_logits(m_head, wt_ids, sp_se["uniq"], device)
        p_se = beng.score_mutations_from_logprobs(lp_se, sp_se["uniq"], sp_se["pos"], sp_se["wt"], sp_se["mt"])
        head_res = {
            "cfg": best_cfg,
            "check_rho": round(best_c, 4),
            "sealed_rho": round(float(spearmanr(p_se, sp_se["y"])[0]), 4),
            "heldout_collateral": esm_heldout_collateral(m_head, None, comp_assays),
            "wall_s": round(time.time() - t0, 1),
        }

        # 2. Full-model gradient fine-tuning (all 7.5M params)
        t0 = time.time()
        best_c, best_sd, best_cfg = -1e9, None, None
        mask_id = 32
        B_tr = len(sp_tr["uniq"])
        inp_tr = torch.tensor(wt_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(B_tr, 1)
        for i, p in enumerate(sp_tr["uniq"]):
            inp_tr[i, p] = mask_id
        pos_tr_t = torch.tensor(sp_tr["uniq"], dtype=torch.long, device=device)

        for lr in (5e-5, 2e-4):
            torch.manual_seed(20261125)
            m = load_esm2_base(device=device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
            for ep in range(6):
                m.train()
                # Process in position mini-batches of 4 so CPU memory stays bounded
                perm_p = torch.randperm(B_tr)
                for s in range(0, B_tr, 4):
                    p_idx = perm_p[s:s+4]
                    # Filter mutations belonging to these positions
                    in_batch = torch.isin(rows_tr, p_idx.to(device))
                    if int(in_batch.sum()) < 4:
                        continue
                    opt.zero_grad()
                    x = inp_tr[p_idx]
                    logits_all, _, _ = esm_forward_grad(m, x)
                    logits = logits_all[torch.arange(len(p_idx), device=device), pos_tr_t[p_idx]]
                    lp = F.log_softmax(logits, dim=-1)
                    # Map global row indices to local batch indices
                    g2l = torch.full((B_tr,), -1, dtype=torch.long, device=device)
                    g2l[p_idx.to(device)] = torch.arange(len(p_idx), device=device)
                    loc_rows = g2l[rows_tr[in_batch]]
                    pred = lp[loc_rows, mt_tr[in_batch]] - lp[loc_rows, wt_tr[in_batch]]
                    loss = soft_corr_loss(pred, y_tr_t[in_batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                lp_c, _, _ = masked_marginal_position_logits(m, wt_ids, sp_ch["uniq"], device)
                pc = beng.score_mutations_from_logprobs(lp_c, sp_ch["uniq"], sp_ch["pos"], sp_ch["wt"], sp_ch["mt"])
                rc = float(spearmanr(pc, sp_ch["y"])[0])
                if rc > best_c:
                    best_c = rc
                    best_sd = copy.deepcopy(m.state_dict())
                    best_cfg = {"lr": lr, "epoch": ep + 1}

        m_full = load_esm2_base(device=device)
        m_full.load_state_dict(best_sd, strict=True)
        m_full.eval()
        lp_se, _, _ = masked_marginal_position_logits(m_full, wt_ids, sp_se["uniq"], device)
        p_se = beng.score_mutations_from_logprobs(lp_se, sp_se["uniq"], sp_se["pos"], sp_se["wt"], sp_se["mt"])
        full_res = {
            "cfg": best_cfg,
            "check_rho": round(best_c, 4),
            "sealed_rho": round(float(spearmanr(p_se, sp_se["y"])[0]), 4),
            "heldout_collateral": esm_heldout_collateral(m_full, None, comp_assays),
            "wall_s": round(time.time() - t0, 1),
        }

        out[task] = {"esm2_ft_head": head_res, "esm2_ft_full": full_res}
        print(
            f"  {task}: FT-head rho={head_res['sealed_rho']:.4f} (comp Dcol={head_res['heldout_collateral']['mean_D_col']:.4f}, max={head_res['heldout_collateral']['max_D_col']:.4f}) "
            f"| FT-full rho={full_res['sealed_rho']:.4f} (comp Dcol={full_res['heldout_collateral']['mean_D_col']:.4f}, max={full_res['heldout_collateral']['max_D_col']:.4f})",
            flush=True,
        )
    return out


def main() -> None:
    chem = run_chemistry()
    bio = run_biology()
    res = {"chemistry": chem, "biology": bio}
    (HERE / "standard_baselines_and_ft.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    lines = [
        "# Standard Cheminformatics & Gradient Fine-Tuning Baselines (Zero LLM Spend)",
        "",
        "## 1. Chemistry (ChemBERTa-77M-MTR Frozen Scaffold Splits)",
        "",
        "| Task | ECFP4+Ridge r (RMSE) | ECFP4+RF r (RMSE) | ECFP4+XGB r (RMSE) | ChemBERTa FT-Head r (RMSE; D_col) | ChemBERTa FT-Full r (RMSE; D_col / min_r) |",
        "|---|---|---|---|---|---|",
    ]
    for t in ("lipophilicity", "esol", "freesolv"):
        c = chem[t]
        lines.append(
            f"| {t} | {c['ecfp4_ridge']['sealed']['r']:.4f} ({c['ecfp4_ridge']['sealed']['rmse']:.3f}) | "
            f"{c['ecfp4_rf']['sealed']['r']:.4f} ({c['ecfp4_rf']['sealed']['rmse']:.3f}) | "
            f"{c['ecfp4_xgb']['sealed']['r']:.4f} ({c['ecfp4_xgb']['sealed']['rmse']:.3f}) | "
            f"{c['chemberta_ft_head']['sealed']['r']:.4f} ({c['chemberta_ft_head']['sealed']['rmse']:.3f}; {c['chemberta_ft_head']['sealed_collateral']['D_col']:.6f}) | "
            f"{c['chemberta_ft_full']['sealed']['r']:.4f} ({c['chemberta_ft_full']['sealed']['rmse']:.3f}; {c['chemberta_ft_full']['sealed_collateral']['D_col']:.4f} / {c['chemberta_ft_full']['sealed_collateral']['min_r']:.4f}) |"
        )
    lines += [
        "",
        "## 2. Biology (ESM-2-8M Original Frozen Position Splits, Held-Out Complementary Collateral)",
        "",
        "| Assay | ESM-2 FT-Head sealed ρ (comp D_col mean / max) | ESM-2 FT-Full sealed ρ (comp D_col mean / max) |",
        "|---|---|---|",
    ]
    for t in ("gb1", "gfp", "sumo1"):
        b = bio[t]
        lines.append(
            f"| {t} | {b['esm2_ft_head']['sealed_rho']:.4f} ({b['esm2_ft_head']['heldout_collateral']['mean_D_col']:.4f} / {b['esm2_ft_head']['heldout_collateral']['max_D_col']:.4f}) | "
            f"{b['esm2_ft_full']['sealed_rho']:.4f} ({b['esm2_ft_full']['heldout_collateral']['mean_D_col']:.4f} / {b['esm2_ft_full']['heldout_collateral']['max_D_col']:.4f}) |"
        )
    (HERE / "standard_baselines_and_ft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
