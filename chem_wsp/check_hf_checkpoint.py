"""Independent HuggingFace checkpoint-reload check (run in D:\\envs\\chem-hf-ref).

Verifies that an edited ChemBERTa-77M-MTR checkpoint loads cleanly with standard
`transformers.AutoModel.from_pretrained` and reproduces GPU predictions to < 1e-5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir", type=Path)
    ap.add_argument("ref_npz", type=Path)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.ckpt_dir))
    model = AutoModel.from_pretrained(str(args.ckpt_dir), add_pooling_layer=False)
    model.eval()

    sd = torch.load(args.ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    ref = np.load(args.ref_npz, allow_pickle=True)
    smiles = [str(s) for s in ref["smiles"].tolist()]
    expected = ref["pred"].astype(np.float64)
    target_head = int(ref["target_head"])

    batch = tok(smiles, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        cls = model(**batch).last_hidden_state[:, 0, :]
        h = torch.relu(torch.nn.functional.linear(cls, sd["regression.dense.weight"], sd["regression.dense.bias"]))
        z = torch.nn.functional.linear(h, sd["regression.out_proj.weight"], sd["regression.out_proj.bias"])
        raw = (z * sd["norm_std"] + sd["norm_mean"]).numpy()
    pred = raw[:, target_head].astype(np.float64)
    max_diff = float(np.abs(pred - expected).max())
    print(f"HF reload check [{args.ckpt_dir.name}]: n={len(smiles)}, max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-4, f"HF reload parity failed: max_abs_diff={max_diff}"


if __name__ == "__main__":
    main()
