"""Diagnose ChemBERTa-77M-MTR physical-chemistry signal & failure modes across Lipophilicity, ESOL, FreeSolv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from inspect_chemberta import ChemBertaMTR, ChemBertaTokenizer, DATA_DIR, MODEL_DIR, ROOT, scaffold_split

RDLogger.DisableLog("rdApp.*")


def forward_relu(model: ChemBertaMTR, tok: ChemBertaTokenizer, smis: list[str], device: torch.device, bs: int = 256):
    preds_raw, preds_z, h_regs, clss = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(smis), bs):
            ids, mask = tok.batch_encode(smis[i : i + bs])
            ids, mask = ids.to(device), mask.to(device)
            pos_ids = model.create_position_ids(ids)
            emb = model.roberta.embeddings
            x = emb.word_embeddings(ids) + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(torch.zeros_like(ids))
            x = emb.LayerNorm(x)
            attn_bias = (1.0 - mask[:, None, None, :].float()) * -10000.0
            for layer in model.roberta.encoder.layer:
                x = layer(x, attn_bias)
            cls = x[:, 0, :]
            h = torch.relu(model.regression.dense(cls))
            z = model.regression.out_proj(h)
            raw = z * model.norm_std + model.norm_mean
            preds_raw.append(raw.cpu().numpy())
            preds_z.append(z.cpu().numpy())
            h_regs.append(h.cpu().numpy())
            clss.append(cls.cpu().numpy())
    return np.vstack(preds_raw), np.vstack(preds_z), np.vstack(h_regs), np.vstack(clss)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = ChemBertaMTR(cfg)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    tok = ChemBertaTokenizer(MODEL_DIR)

    # Check HF parity ref if present
    ref_path = ROOT / "results" / "hf_parity_ref.pt"
    if ref_path.exists():
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        our_ids, our_mask = tok.batch_encode(ref["smiles"])
        print("HF ref found! Tokenizer exact match:", bool(torch.equal(our_ids, ref["input_ids"]) and torch.equal(our_mask, ref["attention_mask"])))
        with torch.no_grad():
            pos_ids = model.create_position_ids(ref["input_ids"].to(device))
            emb = model.roberta.embeddings
            x = emb.word_embeddings(ref["input_ids"].to(device)) + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(torch.zeros_like(ref["input_ids"].to(device)))
            x = emb.LayerNorm(x)
            attn_bias = (1.0 - ref["attention_mask"].to(device)[:, None, None, :].float()) * -10000.0
            for layer in model.roberta.encoder.layer:
                x = layer(x, attn_bias)
            cls_gpu = x[:, 0, :].cpu()
        print("Forward max abs diff vs HF AutoModel:", float((cls_gpu - ref["cls"]).abs().max().item()))
    else:
        print("HF ref not yet saved.")

    # Diagnose Lipophilicity (LogD 7.4) with ReLU regression head!
    df = pd.read_csv(DATA_DIR / "lipophilicity.csv")
    smis = df["smiles"].tolist()
    y = df["exp"].to_numpy(dtype=np.float64)
    preds_raw, preds_z, h_regs, clss = forward_relu(model, tok, smis, device)
    pred_logp = preds_raw[:, 112]
    tr, va, te = scaffold_split(smis, 0.6, 0.2, 0.2)

    mols = [Chem.MolFromSmiles(s) for s in smis]
    rd_logp = np.array([Descriptors.MolLogP(m) for m in mols])

    print("\n=== Lipophilicity (LogD 7.4, n=4200, scaffold split) with ReLU head ===")
    print(f"ChemBERTa head[112] vs RDKit MolLogP (all 4200): r={pearsonr(pred_logp, rd_logp)[0]:.4f}, MAE={np.mean(np.abs(pred_logp - rd_logp)):.3f}")
    print(f"RDKit MolLogP vs exp LogD7.4 (test n={len(te)}):      r={pearsonr(rd_logp[te], y[te])[0]:.4f}, rho={spearmanr(rd_logp[te], y[te])[0]:.4f}, RMSE={np.sqrt(np.mean((rd_logp[te] - y[te]) ** 2)):.3f}")
    print(f"ChemBERTa h112 vs exp LogD7.4 (test n={len(te)}):     r={pearsonr(pred_logp[te], y[te])[0]:.4f}, rho={spearmanr(pred_logp[te], y[te])[0]:.4f}, RMSE={np.sqrt(np.mean((pred_logp[te] - y[te]) ** 2)):.3f}")

    # Ridge on h_reg (384-d pre-out_proj), 199 MTR heads, and CLS (384-d)
    for label, X in [("199 MTR heads", preds_z), ("384-d reg.dense (ReLU)", h_regs), ("384-d CLS", clss)]:
        best_a, best_vr = 1.0, -2.0
        for a in np.logspace(-1, 4, 21):
            m_r = Ridge(alpha=a).fit(X[tr], y[tr])
            vr = pearsonr(m_r.predict(X[va]), y[va])[0]
            if vr > best_vr:
                best_vr, best_a = vr, a
        m_r = Ridge(alpha=best_a).fit(X[tr], y[tr])
        p = m_r.predict(X[te])
        print(f"Ridge on {label:22s} (alpha={best_a:6.2g}): test r={pearsonr(p, y[te])[0]:.4f}, rho={spearmanr(p, y[te])[0]:.4f}, RMSE={np.sqrt(np.mean((p - y[te]) ** 2)):.3f}")

    # Physical-chemistry ionization failure breakdown!
    acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    sulf_pat = Chem.MolFromSmarts("[SX4](=O)(=O)[NX3H1]")
    base_pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]")
    is_acid = np.array([m.HasSubstructMatch(acid_pat) for m in mols])
    is_base = np.array([m.HasSubstructMatch(base_pat) for m in mols])
    is_neut = (~is_acid) & (~is_base)
    print("\nIonization breakdown (ChemBERTa neutral MolLogP head[112] minus exp LogD7.4):")
    for lbl, mask in [("Carboxylic acids", is_acid), ("Aliphatic amines (bases)", is_base & (~is_acid)), ("Neutral drugs", is_neut)]:
        err = pred_logp[mask] - y[mask]
        print(f"  {lbl:26s} n={mask.sum():4d}  mean(h112 - LogD)={err.mean():+.3f}  MAE={np.abs(err).mean():.3f}  r={pearsonr(pred_logp[mask], y[mask])[0]:.4f}")

    # Also check ESOL & FreeSolv with ReLU head!
    for dname, fname, scol, ycol in [
        ("ESOL", "esol.csv", "smiles", "measured log solubility in mols per litre"),
        ("FreeSolv", "freesolv.csv", "smiles", "expt"),
    ]:
        df2 = pd.read_csv(DATA_DIR / fname)
        s2 = df2[scol].tolist()
        y2 = df2[ycol].to_numpy(dtype=np.float64)
        pr, pz, hr, cl = forward_relu(model, tok, s2, device)
        tr2, va2, te2 = scaffold_split(s2, 0.6, 0.2, 0.2)
        rs_tr = [pearsonr(pz[tr2, j], y2[tr2])[0] if pz[tr2, j].std() > 1e-8 else 0.0 for j in range(199)]
        bj = int(np.argmax(np.abs(rs_tr)))
        sgn = 1.0 if rs_tr[bj] >= 0 else -1.0
        print(f"\n=== {dname} (n={len(y2)}, scaffold split: tr={len(tr2)}, va={len(va2)}, te={len(te2)}) ===")
        print(f"  Zero-shot best head[{bj:3d}] (sign={sgn:+.0f}): test r={pearsonr(sgn * pr[te2, bj], y2[te2])[0]:.4f}, rho={spearmanr(sgn * pr[te2, bj], y2[te2])[0]:.4f}")
        for label, X in [("199 MTR heads", pz), ("384-d reg.dense (ReLU)", hr), ("384-d CLS", cl)]:
            best_a, best_vr = 1.0, -2.0
            for a in np.logspace(-1, 4, 21):
                m_r = Ridge(alpha=a).fit(X[tr2], y2[tr2])
                vr = pearsonr(m_r.predict(X[va2]), y2[va2])[0]
                if vr > best_vr:
                    best_vr, best_a = vr, a
            m_r = Ridge(alpha=best_a).fit(X[tr2], y2[tr2])
            p = m_r.predict(X[te2])
            print(f"  Ridge {label:22s} (alpha={best_a:6.2g}): test r={pearsonr(p, y2[te2])[0]:.4f}, rho={spearmanr(p, y2[te2])[0]:.4f}, RMSE={np.sqrt(np.mean((p - y2[te2]) ** 2)):.3f}")


if __name__ == "__main__":
    main()
