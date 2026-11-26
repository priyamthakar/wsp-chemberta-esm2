"""Recompute the Lipophilicity ionization-class breakdown (manuscript Table 4) for the two
released ChemBERTa-77M-WSP checkpoints from first principles.

Inputs (read only): chem_wsp/data/lipophilicity.csv, the sealed indices in
chem_wsp/results/chem_wsp_lipophilicity_v1/split.json, and each checkpoint's predict.py.
Output: paper/jcim/v3/audit/table4_recomputed.json (new file).
Bias is mean(prediction - experiment); MAE and RMSE are on the same 840 sealed molecules.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "table4_recomputed.json"

df = pd.read_csv(ROOT / "chem_wsp/data/lipophilicity.csv")
split = json.loads((ROOT / "chem_wsp/results/chem_wsp_lipophilicity_v1/split.json").read_text())
sealed = df.iloc[split["sealed_indices"]].reset_index(drop=True)
smiles = sealed["smiles"].tolist()
y = sealed["exp"].to_numpy(float)

mols = [Chem.MolFromSmiles(s) for s in smiles]
acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
base_pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]")
is_acid = np.array([bool(m and m.HasSubstructMatch(acid_pat)) for m in mols])
is_base = np.array([bool(m and m.HasSubstructMatch(base_pat)) for m in mols]) & ~is_acid
is_neut = ~is_acid & ~is_base


def load_predictor(model_dir: Path):
    spec = importlib.util.spec_from_file_location(f"pred_{model_dir.name}", model_dir / "predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.predict_smiles


def stats(pred: np.ndarray) -> dict:
    err = pred - y
    row = {
        "n": len(y),
        "overall_r": float(np.corrcoef(pred, y)[0, 1]),
        "overall_rmse": float(np.sqrt((err**2).mean())),
    }
    for name, mask in (("acids", is_acid), ("bases", is_base), ("neutral", is_neut)):
        row[f"{name}_n"] = int(mask.sum())
        row[f"{name}_bias"] = float(err[mask].mean())
        row[f"{name}_mae"] = float(np.abs(err[mask]).mean())
    return row


results = {}
preds_by_model = {}
for name in ("ChemBERTa-77M-WSP-Neon-ZeroCol", "ChemBERTa-77M-WSP-Neon"):
    predict = load_predictor(ROOT / "chem_wsp/models" / name)
    preds = []
    for i in range(0, len(smiles), 64):
        preds += [r["logD_7_4"] for r in predict(smiles[i : i + 64])]
    results[name] = stats(np.array(preds))
    preds_by_model[name] = np.array(preds)
    if name.endswith("ZeroCol"):
        base_preds = []
        for i in range(0, len(smiles), 64):
            base_preds += [r["MolLogP_orig_ch112"] for r in predict(smiles[i : i + 64])]
        base_preds = np.array(base_preds)

# Concrete retained instance: the sealed carboxylic acid whose unedited-model absolute error is the median
# of the 63 acids (rule fixed before looking at the edited prediction).
acid_idx = np.where(is_acid)[0]
base_abs = np.abs(base_preds[acid_idx] - y[acid_idx])
order = np.argsort(base_abs)
mid = acid_idx[order[len(order) // 2]]
results["median_error_acid_instance"] = {
    "rule": "median absolute unedited error among the 63 sealed carboxylic acids",
    "sealed_row": int(mid), "chembl_id": sealed.loc[mid, "CMPD_CHEMBLID"], "smiles": smiles[mid],
    "experimental_logD_7_4": float(y[mid]), "unedited_MolLogP_head112": float(base_preds[mid]),
    "ZeroCol_logD": float(preds_by_model["ChemBERTa-77M-WSP-Neon-ZeroCol"][mid]),
    "Bypass_logD": float(preds_by_model["ChemBERTa-77M-WSP-Neon"][mid]),
}

OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
print(json.dumps(results, indent=1))
