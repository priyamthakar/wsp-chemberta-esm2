"""Count regression.dense neurons that never fire on the Lipophilicity tune, check and all records, rank the 8
repurposed neurons by maximum pre-activation, and measure the output spread of channels 10-13 (reviewer check).
New output file: dead_counts_check.json."""
from pathlib import Path
import json
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "chem_wsp/models/ChemBERTa-77M-MTR"
tok = AutoTokenizer.from_pretrained(str(BASE)); enc = AutoModel.from_pretrained(str(BASE), add_pooling_layer=False).eval()
sd = torch.load(BASE / "pytorch_model.bin", map_location="cpu", weights_only=True)
k = lambda s: [x for x in sd if x.endswith(s)][0]
Wd, bd, Wo, bo, ns, nm = (sd[k(s)] for s in ("regression.dense.weight", "regression.dense.bias", "regression.out_proj.weight", "regression.out_proj.bias", "norm_std", "norm_mean"))
df = pd.read_csv(ROOT / "chem_wsp/data/lipophilicity.csv"); smi = df["smiles"].tolist()
split = json.load(open(ROOT / "chem_wsp/results/chem_wsp_lipophilicity_v1/split.json"))
pre = []; raw = []
for i in range(0, len(smi), 128):
    b = tok(smi[i:i+128], padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        c = enc(**b).last_hidden_state[:, 0, :]; p = c @ Wd.T + bd; pre.append(p.numpy())
        raw.append((torch.relu(p) @ Wo.T + bo) * ns + nm)
pre = np.vstack(pre); raw = torch.cat(raw).numpy()
tune, chk = np.array(split["tune_indices"]), np.array(split["check_indices"])
out = {}
for name, idx in (("tune", tune), ("tune+check", np.r_[tune, chk]), ("all_4200", np.arange(len(smi)))):
    out[f"never_positive_{name}"] = int((pre[idx].max(0) <= 0).sum())
order = np.argsort(pre.max(0))  # deepest first
rank = {int(n): int(np.where(order == n)[0][0]) + 1 for n in [373, 217, 70, 16, 293, 90, 331, 146]}
out["rank_of_repurposed_by_depth_all"] = rank
out["max_preact_repurposed_tune"] = {str(n): round(float(pre[tune, n].max()), 4) for n in rank}
sub = raw[:300]
out["output_sd_300mol_ch10_13"] = [round(float(sub[:, j].std()), 4) for j in (10, 11, 12, 13)]
out["output_sd_300mol_ch0_3"] = [round(float(sub[:, j].std()), 4) for j in (0, 1, 2, 3)]
out["norm_std_ch10_13"] = [round(float(ns[j]), 6) for j in (10, 11, 12, 13)]
Path(__file__).with_name("dead_counts_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
