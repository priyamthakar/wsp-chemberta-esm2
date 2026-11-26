"""Test the explanation given for the ChemBERTa-77M-WSP-Neon (bypass) collateral on ESOL and FreeSolv:
that regression.dense neurons which are dead on drug-like Lipophilicity molecules fire on the small molecules
of ESOL and FreeSolv.

Reads the base checkpoint (never modified), computes the pre-activation of each neuron on every molecule of
the three datasets, and reports for the 8 neurons repurposed in Lipophilicity edit s2 (wb_c1_s2) the maximum
pre-activation and the number of molecules with pre-activation > 0 per dataset. New output file only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "chem_wsp/models/ChemBERTa-77M-MTR"
NEURONS = [373, 217, 70, 16, 293, 90, 331, 146]  # from the wb_c1_s2 edit report
OUT = Path(__file__).resolve().parent / "dead_neuron_check.json"

tok = AutoTokenizer.from_pretrained(str(BASE))
enc_model = AutoModel.from_pretrained(str(BASE), add_pooling_layer=False).eval()
sd = torch.load(BASE / "pytorch_model.bin", map_location="cpu", weights_only=True)
wkey = [k for k in sd if k.endswith("regression.dense.weight")][0]
bkey = [k for k in sd if k.endswith("regression.dense.bias")][0]
W, b = sd[wkey], sd[bkey]

report = {"neurons": NEURONS, "datasets": {}}
for name in ("lipophilicity", "esol", "freesolv"):
    smiles = pd.read_csv(ROOT / f"chem_wsp/data/{name}.csv")["smiles"].tolist()
    pre = []
    for i in range(0, len(smiles), 128):
        batch = tok(smiles[i : i + 128], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            cls = enc_model(**batch).last_hidden_state[:, 0, :]
            pre.append((cls @ W.T + b)[:, NEURONS].numpy())
    pre = np.vstack(pre)
    report["datasets"][name] = {
        "n_molecules": int(len(smiles)),
        "max_preactivation_per_neuron": [round(float(x), 4) for x in pre.max(0)],
        "n_molecules_any_neuron_positive": int((pre > 0).any(1).sum()),
        "n_positive_per_neuron": [int(x) for x in (pre > 0).sum(0)],
    }
OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
