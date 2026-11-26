"""Frozen Chemoinformatics Weight-Space Programming (ChemBERTa-WSP) engine.

Supports three open-access MoleculeNet physical-chemistry benchmarks with strict
Bemis-Murcko scaffold splits (zero scaffold overlap across tune / check / sealed):
  - lipophilicity (n=4200, experimental LogD at pH 7.4; target head[112] = MolLogP)
  - esol          (n=1128, experimental aqueous solubility logS; target head[112] = MolLogP)
  - freesolv      (n=642,  experimental hydration free energy; target head[72] = TPSA)

Commands:
  setup <task>      build scaffold split, fit transparent baselines, score baselines on sealed
  freeze <task>     write SHA-256 freeze manifest before any counted LLM sessions
  verify <task>     verify hashes, zero scaffold overlap, encoder-edit sensitivity, replay determinism
  baselines <task>  print saved transparent baseline table
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from model_core import (
    DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    ROOT,
    ChemBertaMTR,
    ExactChemBertaTokenizer,
    batched_predict,
    editable_tensors,
    load_base_model,
    save_hf_checkpoint,
)

RDLogger.DisableLog("rdApp.*")

MAX_EDITS = 40
MAX_LIST_VALUES = 600
MAX_CHECK_EVALS = 5
MAX_ABS_VALUE = 1000.0
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261122
EDIT_MODES = {"scale", "add", "set", "zero"}
FEW_SHOT_KS = [10, 25, 50, 100, 250, 500]
FEW_SHOT_REPS = 10

MODULES = ["model_core.py", "engine.py", "run_wsp.py"]

TASK_SPECS: dict[str, dict[str, Any]] = {
    "lipophilicity": {
        "csv": "lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp",
        "target_head": 112,
        "base_sign": 1.0,
        "units": "experimental octanol/water distribution coefficient LogD at pH 7.4 (log units)",
        "description": (
            "Predict experimental octanol/water distribution coefficient LogD at pH 7.4. "
            "The model's designated output is head[112] (pretrained on neutral RDKit MolLogP). "
            "At physiological pH 7.4, ionizable groups (e.g., carboxylic acids, aliphatic amines, "
            "tetrazoles, sulfonamides, zwitterions) are partially or fully charged, lowering LogD relative to neutral LogP."
        ),
    },
    "esol": {
        "csv": "esol.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
        "target_head": 112,
        "base_sign": -1.0,
        "units": "experimental aqueous solubility logS (log10 mol/L)",
        "description": (
            "Predict experimental aqueous solubility logS (log10 mol/L) in water. "
            "The model's designated output is head[112] (currently pretrained on neutral RDKit MolLogP, "
            "which is strongly NEGATIVELY correlated with aqueous solubility — remember Delaney's ESOL relationship "
            "linking logS to MolLogP, MolWt, NumRotatableBonds, aromatic proportion, and polar surface area)."
        ),
    },
    "freesolv": {
        "csv": "freesolv.csv",
        "smiles_col": "smiles",
        "target_col": "expt",
        "target_head": 72,
        "base_sign": -1.0,
        "units": "experimental hydration free energy in water (kcal/mol)",
        "description": (
            "Predict experimental hydration free energy DeltaG_hyd in water (kcal/mol; more negative = more favorable solvation). "
            "The model's designated output is head[72] (currently pretrained on TPSA, which is negatively correlated with DeltaG_hyd)."
        ),
    },
}

FUNCTIONAL_GROUPS: list[tuple[str, str]] = [
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("aliphatic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]"),
    ("primary_amine", "[NX3;H2;!$(NC=O);!$(NS=O)]"),
    ("aniline", "[NX3;H2,H1]c1ccccc1"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("phenol", "[OX2H]c1ccccc1"),
    ("aliphatic_oh", "[OX2H][CX4]"),
    ("amide", "[NX3][CX3](=[OX1])"),
    ("pyridine_ring", "n1ccccc1"),
    ("halogen", "[F,Cl,Br,I]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("ester", "[#6][CX3](=O)[OX2H0][#6]"),
]


@dataclass
class SplitData:
    indices: np.ndarray
    smiles: list[str]
    scaffolds: list[str]
    y: np.ndarray
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    base_cls: torch.Tensor
    base_raw: np.ndarray  # (N, 199)


def get_scaffold(smi: str, acyclic_singleton: bool = True) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return f"INVALID:{smi}"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if not scaf and acyclic_singleton:
        return f"ACYCLIC:{Chem.MolToSmiles(mol, canonical=True)}"
    return scaf


def scaffold_split(smiles_list: list[str], frac_tune: float = 0.6, frac_check: float = 0.2, seed: int = 20261122):
    scafs = [get_scaffold(s, acyclic_singleton=True) for s in smiles_list]
    groups_map: dict[str, list[int]] = {}
    for idx, scaf in enumerate(scafs):
        groups_map.setdefault(scaf, []).append(idx)
    # Balanced multi-scaffold assignment: place groups in seeded order into whichever split has
    # the largest remaining fractional capacity, ensuring large scaffolds never become a 1-cluster sealed set.
    keys = sorted(groups_map.keys())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    groups = [groups_map[keys[i]] for i in order]
    n = len(smiles_list)
    targets = [int(frac_tune * n), int(frac_check * n), n - int(frac_tune * n) - int(frac_check * n)]
    buckets: list[list[int]] = [[], [], []]
    for g in groups:
        # Never let a single group > 40% of sealed capacity dominate sealed
        scores = []
        for bi in range(3):
            rem = (targets[bi] - len(buckets[bi])) / max(1, targets[bi])
            if bi == 2 and len(g) > 0.4 * targets[2]:
                rem -= 10.0
            scores.append(rem)
        chosen = int(np.argmax(scores))
        buckets[chosen].extend(g)
    tune_idx, check_idx, sealed_idx = buckets
    return (
        np.array(sorted(tune_idx), dtype=int),
        np.array(sorted(check_idx), dtype=int),
        np.array(sorted(sealed_idx), dtype=int),
        scafs,
    )


def head_catalog() -> list[dict[str, Any]]:
    path = RESULTS_DIR / "chemberta_199_heads.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run map_199_heads.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mse = float(np.mean((pred - y) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(pred - y)))
    r2 = float(1.0 - mse / float(np.var(y))) if np.var(y) > 0 else 0.0
    if pred.std() < 1e-12 or y.std() < 1e-12:
        r, rho, slope = 0.0, 0.0, 0.0
    else:
        r = float(pearsonr(pred, y)[0])
        rho = float(spearmanr(pred, y)[0])
        slope = float(np.polyfit(pred, y, 1)[0])
    return {"n": int(len(y)), "r": r, "rho": rho, "rmse": rmse, "mae": mae, "r2": r2, "calibration_slope": slope}


def preservation_score(raw_edited: np.ndarray, raw_base: np.ndarray, target_head: int) -> dict[str, float]:
    """Measure how well the other 198 pretrained RDKit descriptor heads are preserved."""
    rs = []
    rel_diffs = []
    for j in range(raw_base.shape[1]):
        if j == target_head:
            continue
        b = raw_base[:, j]
        e = raw_edited[:, j]
        if b.std() < 1e-8:
            continue
        if e.std() < 1e-8:
            rs.append(0.0)
        else:
            rs.append(float(np.corrcoef(b, e)[0, 1]))
        rel_diffs.append(float(np.mean(np.abs(e - b)) / (b.std() + 1e-8)))
    return {
        "other_heads_checked": int(len(rs)),
        "mean_r_vs_base": float(np.mean(rs)),
        "min_r_vs_base": float(np.min(rs)),
        "mean_norm_abs_shift": float(np.mean(rel_diffs)),
    }


def _rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(denom > 1e-12, (a * b).sum(axis=1) / np.where(denom > 1e-12, denom, 1.0), 0.0)


def paired_bootstrap(p0: np.ndarray, p1: np.ndarray, y: np.ndarray, scaffolds: list[str]) -> dict[str, Any]:
    """Both row-paired AND scaffold-cluster paired bootstrap 95% CIs for delta_r, delta_rho, delta_rmse."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, (BOOTSTRAPS, n))

    # Row-level paired bootstrap
    dr = _rowcorr(p1[idx], y[idx]) - _rowcorr(p0[idx], y[idx])
    drmse = np.sqrt(np.mean((p1[idx] - y[idx]) ** 2, axis=1)) - np.sqrt(np.mean((p0[idx] - y[idx]) ** 2, axis=1))

    # Spearman via ranks of bootstrap samples (500 draws for speed, still deterministic)
    drho = []
    for b in range(min(500, BOOTSTRAPS)):
        ii = idx[b]
        r1 = spearmanr(p1[ii], y[ii])[0] if np.std(p1[ii]) > 1e-12 else 0.0
        r0 = spearmanr(p0[ii], y[ii])[0] if np.std(p0[ii]) > 1e-12 else 0.0
        drho.append(float(r1 - r0))
    drho = np.array(drho)

    # Scaffold-cluster paired bootstrap (resamples Murcko scaffolds as clusters)
    scaf_groups: dict[str, list[int]] = {}
    for i, s in enumerate(scaffolds):
        scaf_groups.setdefault(s, []).append(i)
    clusters = list(scaf_groups.values())
    n_c = len(clusters)
    c_dr, c_drmse = [], []
    for _ in range(min(1000, BOOTSTRAPS)):
        chosen = rng.integers(0, n_c, n_c)
        ii = np.array([row for c in chosen for row in clusters[c]], dtype=int)
        if np.std(p1[ii]) > 1e-12 and np.std(p0[ii]) > 1e-12:
            c_dr.append(float(pearsonr(p1[ii], y[ii])[0] - pearsonr(p0[ii], y[ii])[0]))
        else:
            c_dr.append(0.0)
        c_drmse.append(float(np.sqrt(np.mean((p1[ii] - y[ii]) ** 2)) - np.sqrt(np.mean((p0[ii] - y[ii]) ** 2))))
    c_dr = np.array(c_dr)
    c_drmse = np.array(c_drmse)

    m0, m1 = compute_metrics(p0, y), compute_metrics(p1, y)
    pt_r = m1["r"] - m0["r"]
    pt_rho = m1["rho"] - m0["rho"]
    pt_rmse = m1["rmse"] - m0["rmse"]
    out = {
        "row_paired": {
            "delta_r": {"point": float(pt_r), "ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]},
            "delta_rho": {"point": float(pt_rho), "ci95": [float(np.percentile(drho, 2.5)), float(np.percentile(drho, 97.5))]},
            "delta_rmse": {"point": float(pt_rmse), "ci95": [float(np.percentile(drmse, 2.5)), float(np.percentile(drmse, 97.5))]},
        },
        "scaffold_cluster_paired": {
            "n_scaffolds": int(n_c),
            "delta_r": {"point": float(pt_r), "ci95": [float(np.percentile(c_dr, 2.5)), float(np.percentile(c_dr, 97.5))]},
            "delta_rmse": {"point": float(pt_rmse), "ci95": [float(np.percentile(c_drmse, 2.5)), float(np.percentile(c_drmse, 97.5))]},
        },
    }
    out["improves_r_and_rmse"] = bool(
        out["scaffold_cluster_paired"]["delta_r"]["ci95"][0] > 0.0
        and out["scaffold_cluster_paired"]["delta_rmse"]["ci95"][1] < 0.0
    )
    out["improves_r_only"] = bool(out["scaffold_cluster_paired"]["delta_r"]["ci95"][0] > 0.0)
    return out


class ChemWorld:
    """Dataset world for one chemoinformatics task (tune / check / sealed, strictly scaffold-disjoint)."""

    def __init__(self, task: str):
        if task not in TASK_SPECS:
            raise ValueError(f"Unknown task {task!r}; expected one of {sorted(TASK_SPECS)}")
        self.task = task
        self.spec = TASK_SPECS[task]
        self.target_head: int = int(self.spec["target_head"])
        self.base_sign: float = float(self.spec["base_sign"])
        self.run_dir = RESULTS_DIR / f"chem_wsp_{task}_v1"

        df = pd.read_csv(DATA_DIR / self.spec["csv"])
        smiles = df[self.spec["smiles_col"]].tolist()
        y = df[self.spec["target_col"]].to_numpy(dtype=np.float64)
        split_file = self.run_dir / "split.json"
        if split_file.exists():
            sp = json.loads(split_file.read_text(encoding="utf-8"))
            tune_idx = np.array(sp["tune_indices"], dtype=int)
            check_idx = np.array(sp["check_indices"], dtype=int)
            sealed_idx = np.array(sp["sealed_indices"], dtype=int)
            use_acyc = sp.get("acyclic_singleton", False)
            scafs = [get_scaffold(s, acyclic_singleton=use_acyc) for s in smiles]
        else:
            tune_idx, check_idx, sealed_idx, scafs = scaffold_split(smiles, 0.6, 0.2)

        tok = ExactChemBertaTokenizer(MODEL_DIR)
        all_ids, all_mask = tok.batch_encode(smiles, max_length=512)

        # Compute and cache base_cls and base_raw on GPU once
        base_model = load_base_model()
        all_raw, _, _, all_cls = batched_predict(base_model, all_ids, all_mask)

        def make_split(idxs: np.ndarray) -> SplitData:
            ii = torch.tensor(idxs, dtype=torch.long)
            return SplitData(
                indices=idxs,
                smiles=[smiles[i] for i in idxs],
                scaffolds=[scafs[i] for i in idxs],
                y=y[idxs],
                input_ids=all_ids[ii],
                attention_mask=all_mask[ii],
                base_cls=all_cls[ii],
                base_raw=all_raw[idxs],
            )

        self.tune = make_split(tune_idx)
        self.check = make_split(check_idx)
        self.sealed = make_split(sealed_idx)
        self.heads = head_catalog()


# ----- edit grammar & exact replay -----

def two_d(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0], -1) if t.ndim >= 2 else t.reshape(t.shape[0], 1)


def touches_encoder(log: list[dict[str, Any]]) -> bool:
    return any(e["name"].startswith("roberta.") for e in log)


def check_edit(model: ChemBertaMTR, body: dict[str, Any]) -> dict[str, Any]:
    tensors = editable_tensors(model)
    allowed = {"op", "name", "mode", "rows", "cols", "value"}
    if not isinstance(body, dict) or not set(body) <= allowed or body.get("name") not in tensors or body.get("mode") not in EDIT_MODES:
        raise ValueError(
            'edit needs "name" (valid tensor name), "mode" (scale, add, set, or zero), '
            'optional "rows" and "cols" as [start, end) ranges, and "value".'
        )
    shape = list(two_d(tensors[body["name"]]).shape)
    rows = body.get("rows", [0, shape[0]])
    cols = body.get("cols", [0, shape[1]])
    for rng, size, label in ((rows, shape[0], "rows"), (cols, shape[1], "cols")):
        if not (isinstance(rng, list) and len(rng) == 2 and all(type(i) is int for i in rng) and 0 <= rng[0] < rng[1] <= size):
            raise ValueError(f"{label} must be [start, end) inside shape {shape}")
    count = (rows[1] - rows[0]) * (cols[1] - cols[0])
    entry: dict[str, Any] = {"name": body["name"], "mode": body["mode"], "rows": rows, "cols": cols}
    if body["mode"] != "zero":
        val = body.get("value")
        if isinstance(val, bool) or val is None:
            raise ValueError("value must be a number, or a list of exactly block_size finite numbers")
        if isinstance(val, (int, float)):
            if not np.isfinite(val) or abs(float(val)) > MAX_ABS_VALUE:
                raise ValueError(f"|value| must be finite and <= {MAX_ABS_VALUE}")
            entry["value"] = float(val)
        elif isinstance(val, list):
            flat = np.array(val, dtype=np.float64).reshape(-1)
            if len(flat) != count or count > MAX_LIST_VALUES or not np.isfinite(flat).all() or float(np.abs(flat).max()) > MAX_ABS_VALUE:
                raise ValueError(f"A list must hold exactly {count} finite numbers (<= {MAX_LIST_VALUES}) with |v| <= {MAX_ABS_VALUE}")
            entry["value"] = [float(x) for x in flat.tolist()]
        else:
            raise ValueError("value must be a number or list")
    return entry


def compile_combine_heads(
    model: ChemBertaMTR,
    target_head: int,
    terms: list[dict[str, Any]],
    intercept: float = 0.0,
) -> list[dict[str, Any]]:
    """Compile a linear combination of pretrained MTR head raw outputs into exact tensor `set` edits.

    Computes raw_new = intercept + sum_k coef_k * (z_k * norm_std[k] + norm_mean[k])
                     = (intercept + sum_k coef_k * norm_mean[k]) + (sum_k coef_k * norm_std[k] * out_proj_b[k])
                       + (sum_k coef_k * norm_std[k] * out_proj_W[k]) @ h_reg
    and writes it directly into regression.out_proj.weight[target_head], regression.out_proj.bias[target_head],
    norm_mean[target_head]=0.0, norm_std[target_head]=1.0 (pure weight-space compilation!).
    """
    if not isinstance(terms, list) or not (1 <= len(terms) <= 25):
        raise ValueError("terms must be a list of 1 to 25 {'head': int, 'coef': float} objects")
    if not isinstance(intercept, (int, float)) or not np.isfinite(intercept) or abs(float(intercept)) > MAX_ABS_VALUE:
        raise ValueError(f"intercept must be finite and |intercept| <= {MAX_ABS_VALUE}")

    W = model.regression.out_proj.weight.detach().cpu().numpy().astype(np.float64)
    b = model.regression.out_proj.bias.detach().cpu().numpy().astype(np.float64)
    nm = model.norm_mean.detach().cpu().numpy().astype(np.float64)
    ns = model.norm_std.detach().cpu().numpy().astype(np.float64)

    new_w = np.zeros(W.shape[1], dtype=np.float64)
    new_b = float(intercept)
    for t in terms:
        if not isinstance(t, dict) or not isinstance(t.get("head"), int) or not isinstance(t.get("coef"), (int, float)):
            raise ValueError("Each term must be {'head': int, 'coef': float}")
        h = int(t["head"])
        c = float(t["coef"])
        if not (0 <= h < W.shape[0]) or not np.isfinite(c) or abs(c) > MAX_ABS_VALUE:
            raise ValueError(f"Invalid term {t}")
        new_w += (c * ns[h]) * W[h]
        new_b += c * (ns[h] * b[h] + nm[h])

    if not (np.isfinite(new_w).all() and np.isfinite(new_b)):
        raise ValueError("Compiled weights are non-finite")
    if float(np.abs(new_w).max()) > MAX_ABS_VALUE or abs(new_b) > MAX_ABS_VALUE:
        raise ValueError("Compiled weights exceed MAX_ABS_VALUE")

    return [
        {"name": "regression.out_proj.weight", "mode": "set", "rows": [target_head, target_head + 1], "cols": [0, int(W.shape[1])], "value": [float(x) for x in new_w.tolist()]},
        {"name": "regression.out_proj.bias", "mode": "set", "rows": [target_head, target_head + 1], "cols": [0, 1], "value": float(new_b)},
        {"name": "norm_mean", "mode": "set", "rows": [target_head, target_head + 1], "cols": [0, 1], "value": 0.0},
        {"name": "norm_std", "mode": "set", "rows": [target_head, target_head + 1], "cols": [0, 1], "value": 1.0},
    ]


@torch.no_grad()
def apply_edit(model: ChemBertaMTR, entry: dict[str, Any]) -> None:
    t = editable_tensors(model)[entry["name"]]
    block = two_d(t)[entry["rows"][0] : entry["rows"][1], entry["cols"][0] : entry["cols"][1]]
    mode = entry["mode"]
    if mode == "zero":
        block.zero_()
        return
    val = entry["value"]
    if isinstance(val, (int, float)):
        v = float(val)
        if mode == "scale":
            block.mul_(v)
        elif mode == "add":
            block.add_(v)
        elif mode == "set":
            block.fill_(v)
    else:
        vt = torch.tensor(np.array(val, dtype=np.float32).reshape(tuple(block.shape)), device=block.device)
        if mode == "scale":
            block.mul_(vt)
        elif mode == "add":
            block.add_(vt)
        elif mode == "set":
            block.copy_(vt)


def replay(log: list[dict[str, Any]], device: torch.device | str | None = None) -> ChemBertaMTR:
    model = load_base_model(device=device)
    for entry in log:
        apply_edit(model, entry)
    return model


def predict_split(model: ChemBertaMTR, split: SplitData, target_head: int, use_cache: bool) -> tuple[np.ndarray, np.ndarray]:
    raw, _, _, _ = batched_predict(
        model,
        split.input_ids,
        split.attention_mask,
        cached_cls=split.base_cls if use_cache else None,
    )
    return raw[:, target_head], raw


def evaluate_log(world: ChemWorld, log: list[dict[str, Any]], with_bootstrap: bool = True) -> dict[str, Any]:
    model = replay(log)
    use_cache = not touches_encoder(log)
    out: dict[str, Any] = {}
    for name, split in (("tune", world.tune), ("check", world.check), ("sealed", world.sealed)):
        p1, raw1 = predict_split(model, split, world.target_head, use_cache=use_cache)
        p0 = world.base_sign * split.base_raw[:, world.target_head]
        p0_raw = split.base_raw[:, world.target_head]
        out[name] = {
            "edited": compute_metrics(p1, split.y),
            "original_sign_aligned": compute_metrics(p0, split.y),
            "original_raw": compute_metrics(p0_raw, split.y),
            "preservation": preservation_score(raw1, split.base_raw, world.target_head),
        }
        if name == "sealed" and with_bootstrap:
            out["sealed_bootstrap_vs_sign_aligned"] = paired_bootstrap(p0, p1, split.y, split.scaffolds)
            out["sealed_bootstrap_vs_raw"] = paired_bootstrap(p0_raw, p1, split.y, split.scaffolds)
    return out


# ----- transparent script baselines (fitted on tune, alpha chosen on check, compiled as exact weight edit logs!) -----

def fit_baselines(world: ChemWorld) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    base = load_base_model()
    th = world.target_head
    raw_t, z_t, h_t, _ = batched_predict(base, world.tune.input_ids, world.tune.attention_mask, cached_cls=world.tune.base_cls)
    raw_c, z_c, h_c, _ = batched_predict(base, world.check.input_ids, world.check.attention_mask, cached_cls=world.check.base_cls)
    yt, yc = world.tune.y, world.check.y

    logs: dict[str, list[dict[str, Any]]] = {}
    info: dict[str, Any] = {}

    # 1. Affine recalibration of target head (changes RMSE/R2, leaves |r| unchanged)
    p0_t = raw_t[:, th]
    a, b = np.polyfit(p0_t, yt, 1)
    logs["affine_calibration"] = compile_combine_heads(base, th, [{"head": th, "coef": float(a)}], intercept=float(b))
    info["affine_calibration"] = {"slope": float(a), "intercept": float(b)}

    # 2. Ridge over all 199 pretrained MTR heads (alpha chosen on check MSE) -> compiled directly into out_proj[th]!
    best_h = None
    for alpha in np.logspace(-1, 4, 21):
        reg = Ridge(alpha=float(alpha)).fit(z_t, yt)
        mse_c = float(np.mean((reg.predict(z_c) - yc) ** 2))
        if best_h is None or mse_c < best_h[0]:
            best_h = (mse_c, float(alpha), reg)
    reg_h = best_h[2]
    # Convert z-space ridge weights into exact out_proj[th] weight + bias!
    W0 = base.regression.out_proj.weight.detach().cpu().numpy().astype(np.float64)
    b0 = base.regression.out_proj.bias.detach().cpu().numpy().astype(np.float64)
    w_new = reg_h.coef_.astype(np.float64) @ W0
    b_new = float(reg_h.intercept_ + reg_h.coef_.astype(np.float64) @ b0)
    logs["ridge_199_mtr_heads"] = [
        {"name": "regression.out_proj.weight", "mode": "set", "rows": [th, th + 1], "cols": [0, int(W0.shape[1])], "value": [float(x) for x in w_new.tolist()]},
        {"name": "regression.out_proj.bias", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": float(b_new)},
        {"name": "norm_mean", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": 0.0},
        {"name": "norm_std", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": 1.0},
    ]
    info["ridge_199_mtr_heads"] = {"alpha": best_h[1], "check_mse": best_h[0]}

    # 3. Ridge refit of target row of out_proj over 384-d reg.dense (ReLU)
    best_d = None
    for alpha in np.logspace(-1, 4, 21):
        reg = Ridge(alpha=float(alpha)).fit(h_t, yt)
        mse_c = float(np.mean((reg.predict(h_c) - yc) ** 2))
        if best_d is None or mse_c < best_d[0]:
            best_d = (mse_c, float(alpha), reg)
    reg_d = best_d[2]
    logs["ridge_reg_dense_384"] = [
        {"name": "regression.out_proj.weight", "mode": "set", "rows": [th, th + 1], "cols": [0, int(W0.shape[1])], "value": [float(x) for x in reg_d.coef_.tolist()]},
        {"name": "regression.out_proj.bias", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": float(reg_d.intercept_)},
        {"name": "norm_mean", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": 0.0},
        {"name": "norm_std", "mode": "set", "rows": [th, th + 1], "cols": [0, 1], "value": 1.0},
    ]
    info["ridge_reg_dense_384"] = {"alpha": best_d[1], "check_mse": best_d[0]}

    # 4. Greedy unit ablation of up to 30 units of out_proj[th] (vectorized fast Pearson r)
    sgn = world.base_sign
    ns = float(base.norm_std[th].item())
    contrib = h_t * (sgn * W0[th] * ns)
    current = (sgn * raw_t[:, th]).copy()
    yt_c = yt - yt.mean()
    yt_norm = float(np.sqrt(np.sum(yt_c * yt_c))) + 1e-12
    def fast_r(v: np.ndarray) -> float:
        vc = v - v.mean()
        d = float(np.sqrt(np.sum(vc * vc)))
        return float(np.dot(vc, yt_c) / (d * yt_norm)) if d > 1e-12 else 0.0
    r_now = fast_r(current)
    chosen: list[int] = []
    for _ in range(30):
        cand = current[:, None] - contrib  # (N, 384)
        cand_c = cand - cand.mean(axis=0, keepdims=True)
        norms = np.sqrt(np.sum(cand_c * cand_c, axis=0))
        rs = np.where(norms > 1e-12, (cand_c.T @ yt_c) / (np.where(norms > 1e-12, norms, 1.0) * yt_norm), -2.0)
        for j in chosen:
            rs[j] = -2.0
        best_j = int(np.argmax(rs))
        best_r = float(rs[best_j])
        if best_r - r_now < 1e-4:
            break
        chosen.append(best_j)
        current = current - contrib[:, best_j]
        r_now = best_r
    greedy_log: list[dict[str, Any]] = []
    if sgn < 0:
        greedy_log.append({"name": "norm_std", "mode": "scale", "rows": [th, th + 1], "cols": [0, 1], "value": -1.0})
        greedy_log.append({"name": "norm_mean", "mode": "scale", "rows": [th, th + 1], "cols": [0, 1], "value": -1.0})
    for j in chosen:
        greedy_log.append({"name": "regression.out_proj.weight", "mode": "zero", "rows": [th, th + 1], "cols": [j, j + 1]})
    logs["greedy_unit_ablation"] = greedy_log
    info["greedy_unit_ablation"] = {"units_zeroed": chosen}

    # 5. Few-shot ridge learning curve on 199 MTR heads (to calibrate zero-shot WSP in units of wet-lab assays!)
    raw_s, z_s, _, _ = batched_predict(base, world.sealed.input_ids, world.sealed.attention_mask, cached_cls=world.sealed.base_cls)
    ys = world.sealed.y
    curve: dict[str, Any] = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for k in FEW_SHOT_KS:
        if k > len(yt):
            continue
        rs, rhos, rmses = [], [], []
        for _ in range(FEW_SHOT_REPS):
            sub = rng.choice(len(yt), size=k, replace=False)
            # Use fixed sensible alpha=100.0 (zero leakage from check when k is tiny)
            reg_k = Ridge(alpha=100.0).fit(z_t[sub], yt[sub])
            pk = reg_k.predict(z_s)
            mk = compute_metrics(pk, ys)
            rs.append(mk["r"])
            rhos.append(mk["rho"])
            rmses.append(mk["rmse"])
        curve[str(k)] = {
            "k": k,
            "sealed_r_mean": float(np.mean(rs)),
            "sealed_r_sd": float(np.std(rs)),
            "sealed_rho_mean": float(np.mean(rhos)),
            "sealed_rmse_mean": float(np.mean(rmses)),
            "sealed_rmse_sd": float(np.std(rmses)),
        }
    info["few_shot_ridge_199_curve"] = curve
    return logs, info


# ----- persistence, freeze & verification -----

def write_json(path: Path, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(task: str) -> None:
    world = ChemWorld(task)
    world.run_dir.mkdir(parents=True, exist_ok=False)
    write_json(
        world.run_dir / "split.json",
        {
            "task": task,
            "spec": world.spec,
            "acyclic_singleton": True,
            "rule": "Seeded Bemis-Murcko scaffold split (60% tune / 20% check / 20% sealed; acyclic singletons), zero scaffold overlap.",
            "counts": {
                "tune": int(len(world.tune.indices)),
                "check": int(len(world.check.indices)),
                "sealed": int(len(world.sealed.indices)),
                "tune_scaffolds": int(len(set(world.tune.scaffolds))),
                "check_scaffolds": int(len(set(world.check.scaffolds))),
                "sealed_scaffolds": int(len(set(world.sealed.scaffolds))),
            },
            "tune_indices": world.tune.indices.tolist(),
            "check_indices": world.check.indices.tolist(),
            "sealed_indices": world.sealed.indices.tolist(),
        },
    )
    logs, info = fit_baselines(world)
    (world.run_dir / "baselines").mkdir()
    scored = {}
    for name, log in logs.items():
        write_json(world.run_dir / "baselines" / f"{name}.json", {"log": log})
        scored[name] = evaluate_log(world, log)
    write_json(world.run_dir / "baselines_scored.json", {"fit": info, "scored": scored})
    show_baselines(task)


def show_baselines(task: str) -> None:
    run_dir = RESULTS_DIR / f"chem_wsp_{task}_v1"
    data = json.loads((run_dir / "baselines_scored.json").read_text(encoding="utf-8"))
    print(f"\n=== Transparent Baselines: {task.upper()} (sealed scaffold-held-out) ===")
    for name, s in data["scored"].items():
        ed = s["sealed"]["edited"]
        orig = s["sealed"]["original_sign_aligned"]
        b = s["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
        pres = s["sealed"]["preservation"]["mean_r_vs_base"]
        print(
            f"  {name:24s}  r={ed['r']:.4f} (orig {orig['r']:.4f}, dr={b['delta_r']['point']:+.4f} {b['delta_r']['ci95']})  "
            f"rho={ed['rho']:.4f}  RMSE={ed['rmse']:.3f} (orig {orig['rmse']:.3f})  pres={pres:.4f}"
        )
    print("\n  Few-shot Ridge (199 MTR heads, alpha=100, 10 random draws on tune -> sealed):")
    for k, v in sorted(data["fit"]["few_shot_ridge_199_curve"].items(), key=lambda kv: int(kv[0])):
        print(f"    k={int(k):4d}  sealed r={v['sealed_r_mean']:.4f} +/- {v['sealed_r_sd']:.4f}  RMSE={v['sealed_rmse_mean']:.3f} +/- {v['sealed_rmse_sd']:.3f}")


def hashes(run_dir: Path) -> dict[str, Any]:
    files = {
        str(p.relative_to(run_dir)).replace("\\", "/"): sha256(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name not in ("FREEZE.json", "README.md")
    }
    return {
        "files": files,
        "modules": {m: sha256(ROOT / m) for m in MODULES if (ROOT / m).exists()},
        "model_bin_sha256": sha256(MODEL_DIR / "pytorch_model.bin"),
    }


def freeze(task: str) -> None:
    run_dir = RESULTS_DIR / f"chem_wsp_{task}_v1"
    write_json(
        run_dir / "FREEZE.json",
        {
            **hashes(run_dir),
            "parameters": {
                "task": task,
                "max_edits": MAX_EDITS,
                "max_check_evals": MAX_CHECK_EVALS,
                "bootstraps": BOOTSTRAPS,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
        },
    )
    print("Froze", run_dir / "FREEZE.json")


def verify(task: str) -> None:
    world = ChemWorld(task)
    run_dir = world.run_dir
    freeze_path = run_dir / "FREEZE.json"
    if freeze_path.exists():
        fz = json.loads(freeze_path.read_text(encoding="utf-8"))
        now = hashes(run_dir)
        changed = [k for sect in ("files", "modules") for k, v in fz[sect].items() if now[sect].get(k) != v]
        if changed:
            raise SystemExit(f"Changed since freeze: {changed}")
    # Zero row overlap AND zero scaffold overlap
    t_i, c_i, s_i = set(world.tune.indices.tolist()), set(world.check.indices.tolist()), set(world.sealed.indices.tolist())
    assert not (t_i & c_i or t_i & s_i or c_i & s_i), "Row overlap detected!"
    t_s, c_s, s_s = set(world.tune.scaffolds), set(world.check.scaffolds), set(world.sealed.scaffolds)
    assert not (t_s & c_s or t_s & s_s or c_s & s_s), "Scaffold overlap detected!"

    # Encoder edit sensitivity test
    enc_log = [{"name": "roberta.encoder.layer.2.output.dense.weight", "mode": "scale", "rows": [0, 384], "cols": [0, 464], "value": 1.1}]
    m_enc = replay(enc_log)
    p_enc, _ = predict_split(m_enc, world.sealed, world.target_head, use_cache=False)
    p_base = world.sealed.base_raw[:, world.target_head]
    diff_enc = float(np.abs(p_enc - p_base).max())
    assert diff_enc > 1e-2, f"Encoder edit did not meaningfully change predictions ({diff_enc})"

    # Replay determinism across all baseline logs
    for path in sorted((run_dir / "baselines").glob("*.json")):
        log = json.loads(path.read_text(encoding="utf-8"))["log"]
        a, b = replay(log), replay(log)
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())), f"Replay mismatch: {path.name}"

    print(
        f"VERIFIED [{task}]: zero row/scaffold overlap ({len(t_s)}/{len(c_s)}/{len(s_s)} scaffolds), "
        f"encoder edit max delta={diff_enc:.3f}, all baseline replays deterministic"
        + (", FREEZE hashes match." if freeze_path.exists() else " (not yet frozen).")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["setup", "baselines", "freeze", "verify"])
    ap.add_argument("task", choices=sorted(TASK_SPECS))
    args = ap.parse_args()
    {"setup": setup, "baselines": show_baselines, "freeze": freeze, "verify": verify}[args.command](args.task)


if __name__ == "__main__":
    main()
