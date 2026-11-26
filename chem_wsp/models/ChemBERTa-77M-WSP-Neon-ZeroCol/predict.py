"""Inference wrapper for ChemBERTa-77M-WSP-Neon-ZeroCol. The encoder is loaded with AutoModel and the regression head is applied from checkpoint tensors."""
import json, sys
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent

def predict_smiles(smiles_list: list[str]) -> list[dict]:
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    base = AutoModel.from_pretrained(str(MODEL_DIR), add_pooling_layer=False).eval()
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    enc = tok(smiles_list, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        cls = base(**enc).last_hidden_state[:, 0, :]
        h = torch.relu(cls @ sd["regression.dense.weight"].T + sd["regression.dense.bias"])
        z = h @ sd["regression.out_proj.weight"].T + sd["regression.out_proj.bias"]
        raw = z * sd["norm_std"] + sd["norm_mean"]
    out = []
    for smi, row in zip(smiles_list, raw.numpy()):
        out.append({
            "smiles": smi,
            "logD_7_4": round(float(row[10]), 4),
            "logS_ESOL": round(float(row[11]), 4),
            "dG_hyd_FreeSolv": round(float(row[12]), 4),
            "MolLogP_orig_ch112": round(float(row[112]), 4),
            "TPSA_orig_ch72": round(float(row[72]), 4),
        })
    return out

if __name__ == "__main__":
    samples = sys.argv[1:] or ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    print(json.dumps(predict_smiles(samples), indent=2))

