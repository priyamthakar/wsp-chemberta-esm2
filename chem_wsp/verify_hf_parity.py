"""Verify exact tokenizer and forward-pass parity between HuggingFace and our pure-PyTorch ChemBertaMTR."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "ChemBERTa-77M-MTR"
DATA_DIR = ROOT / "data"


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModel.from_pretrained(str(MODEL_DIR), add_pooling_layer=False)
    model.eval()

    sample_smiles = [
        "CCO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "c1ccc(cc1)Cl",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "[Na+].[O-]C(=O)c1ccccc1",
    ]
    print("HF Tokenizer special IDs:", {
        "pad": tok.pad_token_id,
        "cls": tok.cls_token_id,
        "sep": tok.sep_token_id,
        "bos": tok.bos_token_id,
        "eos": tok.eos_token_id,
        "unk": tok.unk_token_id,
    })
    for s in sample_smiles:
        enc = tok(s)
        print(f"  {s:32s} -> ids={enc['input_ids']}  toks={tok.convert_ids_to_tokens(enc['input_ids'])}")

    batch = tok(sample_smiles, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**batch).last_hidden_state
    cls = out[:, 0, :]

    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    dense_w, dense_b = sd["regression.dense.weight"], sd["regression.dense.bias"]
    out_w, out_b = sd["regression.out_proj.weight"], sd["regression.out_proj.bias"]
    norm_mean, norm_std = sd["norm_mean"], sd["norm_std"]

    for act_name, act_fn in [("relu", torch.relu), ("tanh", torch.tanh), ("gelu", torch.nn.functional.gelu), ("none", lambda x: x)]:
        h = act_fn(torch.nn.functional.linear(cls, dense_w, dense_b))
        z = torch.nn.functional.linear(h, out_w, out_b)
        raw = z * norm_std + norm_mean
        # Check head 112 (MolLogP) on these 6 known molecules!
        # Known RDKit MolLogP: CCO=-0.0014, aspirin=1.310, caffeine=-1.029, chlorobenzene=2.340, ibuprofen=3.073
        print(f"  act={act_name:4s}  head[112] (MolLogP) = {[round(float(v), 3) for v in raw[:, 112]]}")

    # Save exact HF reference outputs for parity test against GPU pure-PyTorch engine
    ref_path = ROOT / "results" / "hf_parity_ref.pt"
    torch.save({
        "smiles": sample_smiles,
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "cls": cls,
    }, ref_path)
    print(f"Saved HF reference to {ref_path}")


if __name__ == "__main__":
    main()
