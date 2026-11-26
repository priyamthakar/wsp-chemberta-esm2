"""Tensor-group ablations of the six archived Neon ESM-2 edits (no editor run, no new edit).

For each edit the changed tensors are split into a gate group (lm_head.dense.*, lm_head.layer_norm.*) and a decoder group
(lm_head.decoder.*, lm_head.bias). Variants apply only one group's change to the unedited weights. Sealed rho and the
paired position-cluster interval of each variant against the unedited model are reported (2,000 draws).
A group is called necessary when removing it loses most of the gain and sufficient when it alone recovers most of the gain.
New output file only: esm_ablations.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))
from wb_paths import resolve_edited_weights, resolve_wb_work_root  # noqa: E402
import bio_engine as be  # noqa: E402
from esm_core import BIO_DATA_DIR, load_esm2_base, masked_marginal_position_logits  # noqa: E402

WORK = resolve_wb_work_root()
RUNS = {"gb1": ["wb_b1_s1", "wb_b1_s2"], "gfp": ["wb_b3_s1", "wb_b3_s2"], "sumo1": ["wb_b2_s1", "wb_b2_s2"]}
device = torch.device("cpu")
GATE = ("lm_head.dense", "lm_head.layer_norm")
DEC = ("lm_head.decoder", "lm_head.bias")
out: dict = {"n_boot": 2000, "tasks": {}}

for task, runs in RUNS.items():
    spec = be.BIO_TASKS[task]
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    idx = be.build_position_split(assay)["sealed"]
    pos, wt, mt, y = assay["positions"][idx], assay["wt_toks"][idx], assay["mut_toks"][idx], assay["y"][idx]
    uniq = sorted(set(pos.tolist()))
    model = load_esm2_base(device=device)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def score(sd):
        model.load_state_dict(sd, strict=True)
        model.eval()
        lp, _, _ = masked_marginal_position_logits(model, assay["wt_ids"], uniq, device)
        return be.score_mutations_from_logprobs(lp, uniq, pos, wt, mt)

    p_base = score(base_sd)
    res = {"unedited_rho": round(float(spearmanr(p_base, y)[0]), 4), "edits": {}}
    for run in runs:
        ed = torch.load(resolve_edited_weights(run, WORK), map_location="cpu", weights_only=True)
        changed = [k for k in base_sd if not torch.equal(base_sd[k], ed[k].to(base_sd[k].dtype))]
        gate = [k for k in changed if k.startswith(GATE)]
        dec = [k for k in changed if k.startswith(DEC)]
        other = [k for k in changed if k not in gate + dec]
        variants = {"full": changed, "decoder_group_only": dec, "gate_group_only": gate}
        rec = {"changed_tensors": changed, "ungrouped": other, "variants": {}}
        for name, keys in variants.items():
            if name != "full" and (not keys or set(keys) == set(changed)):
                rec["variants"][name] = "not applicable (group empty or identical to full edit)"
                continue
            sd = {k: (ed[k].to(base_sd[k].dtype) if k in keys else base_sd[k]) for k in base_sd}
            p = score(sd)
            bt = be.position_cluster_bootstrap(p_base, p, y, pos, n_boot=2000)
            rec["variants"][name] = {"sealed_rho": round(float(spearmanr(p, y)[0]), 4), "delta_rho_vs_unedited": bt["delta_rho"]}
        res["edits"][run] = rec
    out["tasks"][task] = res
    print(task, json.dumps(res, indent=1)[:2500])

Path(__file__).with_name("esm_ablations.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
