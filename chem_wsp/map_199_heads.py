"""Map all 199 pretrained regression heads of DeepChem/ChemBERTa-77M-MTR to RDKit descriptors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from inspect_chemberta import ChemBertaMTR, MODEL_DIR, ROOT

RDLogger.DisableLog("rdApp.*")


def main():
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = ChemBertaMTR(cfg)
    model.load_state_dict(sd, strict=True)
    model.cuda().eval()

    # Use ESOL + Lipophilicity (5,328 diverse molecules) with exact HF tokenization
    d1 = torch.load(ROOT / "results" / "esol_hf_tok.pt", map_location="cpu", weights_only=True)
    d2 = torch.load(ROOT / "results" / "lipophilicity_hf_tok.pt", map_location="cpu", weights_only=True)
    # Run forward separately (different padded widths)
    def run_raw(ids, mask):
        out = []
        with torch.no_grad():
            for i in range(0, len(ids), 256):
                ii, mm = ids[i : i + 256].cuda(), mask[i : i + 256].cuda()
                pos = model.create_position_ids(ii)
                emb = model.roberta.embeddings
                x = emb.LayerNorm(emb.word_embeddings(ii) + emb.position_embeddings(pos) + emb.token_type_embeddings(torch.zeros_like(ii)))
                ab = (1.0 - mm[:, None, None, :].float()) * -10000.0
                for layer in model.roberta.encoder.layer:
                    x = layer(x, ab)
                h = torch.relu(model.regression.dense(x[:, 0, :]))
                raw = model.regression.out_proj(h) * model.norm_std + model.norm_mean
                out.append(raw.cpu().numpy())
        return np.vstack(out)

    raw_all = np.vstack([run_raw(d1["input_ids"], d1["attention_mask"]),
                         run_raw(d2["input_ids"], d2["attention_mask"])])
    smis_all = d1["smiles"] + d2["smiles"]
    mols = [Chem.MolFromSmiles(s) for s in smis_all]

    # Compute all RDKit descriptors
    rd_names = []
    rd_mat = []
    for name, fn in Descriptors._descList:
        try:
            vals = np.array([float(fn(m)) for m in mols], dtype=np.float64)
            if np.all(np.isfinite(vals)):
                rd_names.append(name)
                rd_mat.append(vals)
        except Exception:
            pass
    rd_mat = np.vstack(rd_mat)  # (D, N)

    # Match each of the 199 heads to best RDKit descriptor by correlation + scale proximity
    head_map = []
    used_rd = set()
    for j in range(199):
        pred = raw_all[:, j]
        nm, ns = float(cfg["norm_mean"][j]), float(cfg["norm_std"][j])
        if pred.std() < 1e-8 or ns == 0.0:
            head_map.append({"head": j, "name": f"CONSTANT_{j}", "r": 0.0, "norm_mean": nm, "norm_std": ns})
            continue
        p_z = (pred - pred.mean()) / pred.std()
        best = (-2.0, -1, 1e9)
        for k, dname in enumerate(rd_names):
            v = rd_mat[k]
            if v.std() < 1e-8:
                continue
            r = float(np.mean(p_z * ((v - v.mean()) / v.std())))
            mae_norm = float(np.mean(np.abs(v - pred)) / (ns + 1e-8))
            score = r - 0.05 * min(mae_norm, 10.0)
            if score > best[0]:
                best = (score, k, mae_norm, r)
        k = best[1]
        dname = rd_names[k]
        head_map.append({
            "head": j,
            "name": dname,
            "r": round(best[3], 4),
            "mae_over_std": round(best[2], 4),
            "norm_mean": round(nm, 4),
            "norm_std": round(ns, 4),
        })
        used_rd.add(dname)

    out_path = ROOT / "results" / "chemberta_199_heads.json"
    out_path.write_text(json.dumps(head_map, indent=2), encoding="utf-8")
    strong = [h for h in head_map if h["r"] >= 0.85]
    print(f"Mapped 199 heads -> {out_path} ({len(strong)} heads with r >= 0.85, {len(used_rd)} unique RDKit descriptors)")
    interesting = [
        "MolLogP", "MolWt", "ExactMolWt", "TPSA", "MolMR", "QED", "FractionCSP3",
        "NumHDonors", "NumHAcceptors", "NumRotatableBonds", "RingCount", "NumAromaticRings",
        "NumAliphaticRings", "HeavyAtomCount", "MaxPartialCharge", "MinPartialCharge",
        "fr_COO", "fr_COO2", "fr_Al_COO", "fr_Ar_COO", "fr_NH0", "fr_NH1", "fr_NH2",
        "fr_Al_OH", "fr_Ar_OH", "fr_amide", "fr_sulfonamd", "fr_halogen", "fr_pyridine",
        "fr_aniline", "fr_phenol", "fr_urea", "fr_ester", "fr_ether", "fr_ketone",
    ]
    print("\nKey physicochemical & functional-group heads:")
    for h in head_map:
        if h["name"] in interesting:
            print(f"  head[{h['head']:3d}] = {h['name']:20s} r={h['r']:.4f}  mean={h['norm_mean']:8.3f}  std={h['norm_std']:8.3f}")


if __name__ == "__main__":
    main()
