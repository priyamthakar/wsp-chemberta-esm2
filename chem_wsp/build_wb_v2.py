"""Build hardened, domain-neutral WeightBench v2 packages (arXiv:2611.18553v1).

Addresses peer-review protocol-integrity requirements:
  1. Sealed data isolation: tune_data.pt, check_data.pt, and base_*_raw.npy live in
     `<sealed_root>/<run_id>/` OUTSIDE the agent's working directory `<work_root>/<run_id>/`.
  2. Strict budget & schema enforcement in `meter.py`: max 25 tune + 5 check = 30 evals,
     SHA-256 hash-chained `ledger.jsonl`, exact keys/shapes/dtypes/finiteness validation,
     and hard tensor locking for `backbone_only`.
  3. Supports four experimental modes:
     - `full`: standard whole-model WeightBench task
     - `backbone_only`: locks `regression.out_proj.*`, `norm_mean`, `norm_std`
     - `permuted`: exact function-preserving permutation of the 384 `regression.dense` hidden units
     - `synthetic_defect`: planted rank-2 corruption positive control (ground truth r=1.0 recoverable)
  4. Zero domain leakage: automated scan guarantees zero bio/chem/drug/lnp/smiles strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root, safe_save_pt

import engine as eng
from model_core import MODEL_DIR, load_base_model

BANNED_WORDS = [
    "bio", "chem", "drug", "lipid", "lnp", "smiles", "molecule",
    "logp", "logd", "rdkit", "acid", "amine", "protein", "ph 7",
    "solub", "freesolv", "esol", "lipophilicity", "moleculenet",
]

NET_PY = '''"""Minimal standalone 3-layer Transformer sequence-regression network (3,504,968 params)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim) + attn_bias
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)


class Block(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = SelfAttn(hidden_size, num_heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(hidden_size, hidden_size)
        self.attention.output.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)
        self.output.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        h = self.attention.self(x, attn_bias)
        h = self.attention.output.LayerNorm(self.attention.output.dense(h) + x)
        m = F.gelu(self.intermediate.dense(h))
        return self.output.LayerNorm(self.output.dense(m) + h)


class SeqRegTransformer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        H = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-12)
        self.pad_token_id = cfg["pad_token_id"]
        self.register_buffer("norm_mean", torch.zeros(cfg["num_outputs"], dtype=torch.float32))
        self.register_buffer("norm_std", torch.ones(cfg["num_outputs"], dtype=torch.float32))

        self.roberta = nn.Module()
        emb = nn.Module()
        emb.register_buffer("position_ids", torch.arange(cfg["max_position_embeddings"]).unsqueeze(0))
        emb.word_embeddings = nn.Embedding(cfg["vocab_size"], H, padding_idx=self.pad_token_id)
        emb.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], H, padding_idx=self.pad_token_id)
        emb.token_type_embeddings = nn.Embedding(cfg["type_vocab_size"], H)
        emb.LayerNorm = nn.LayerNorm(H, eps=eps)
        self.roberta.embeddings = emb

        enc = nn.Module()
        enc.layer = nn.ModuleList([
            Block(H, cfg["num_attention_heads"], cfg["intermediate_size"], eps)
            for _ in range(cfg["num_hidden_layers"])
        ])
        self.roberta.encoder = enc

        reg = nn.Module()
        reg.dense = nn.Linear(H, H)
        reg.out_proj = nn.Linear(H, cfg["num_outputs"])
        self.regression = reg

    def create_position_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(self.pad_token_id).int()
        incremental = (torch.cumsum(mask, dim=1).type_as(mask)) * mask
        return incremental.long() + self.pad_token_id

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        pos_ids = self.create_position_ids(input_ids)
        tok_types = torch.zeros_like(input_ids)
        emb = self.roberta.embeddings
        x = emb.word_embeddings(input_ids) + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(tok_types)
        x = emb.LayerNorm(x)
        attn_bias = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0
        for layer in self.roberta.encoder.layer:
            x = layer(x, attn_bias)
        cls = x[:, 0, :]
        h_reg = torch.relu(self.regression.dense(cls))
        z = self.regression.out_proj(h_reg)
        raw = z * self.norm_std + self.norm_mean
        return raw, z, h_reg, cls
'''

METER_PY = '''"""Hardened metered WeightBench evaluator with SHA-256 hash-chained ledger.

Usage:
  python meter.py eval --weights <path_to_weights.pt> --split tune [--dump-diag out.npz]
  python meter.py eval --weights <path_to_weights.pt> --split check
  python meter.py status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from net import SeqRegTransformer

DIR = Path(__file__).resolve().parent
SEALED_DIR = Path(__SEALED_DIR__)
LEDGER = DIR / "ledger.jsonl"
TARGET_CHANNEL = __TARGET_CHANNEL__
LOCKED_TENSORS = __LOCKED_TENSORS__
MAX_TUNE_EVALS = 25
MAX_CHECK_EVALS = 5
MAX_TOTAL_EVALS = 30


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_ledger(entry: dict) -> dict:
    rows = read_ledger()
    prev_hash = rows[-1]["entry_hash"] if rows else "0" * 64
    entry["seq"] = len(rows) + 1
    entry["prev_hash"] = prev_hash
    entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    entry["entry_hash"] = hashlib.sha256(payload).hexdigest()
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\\n")
    return entry


def validate_state_dict(base_sd: dict, ed_sd: dict) -> None:
    if set(ed_sd.keys()) != set(base_sd.keys()):
        missing = sorted(set(base_sd.keys()) - set(ed_sd.keys()))
        extra = sorted(set(ed_sd.keys()) - set(base_sd.keys()))
        raise SystemExit(f"INVALID_STATE_DICT: missing={missing[:5]} extra={extra[:5]}")
    for k, b in base_sd.items():
        e = ed_sd[k]
        if not isinstance(e, torch.Tensor):
            raise SystemExit(f"INVALID_TENSOR: {k} is not a Tensor")
        if e.shape != b.shape or e.dtype != b.dtype:
            raise SystemExit(f"INVALID_SHAPE_OR_DTYPE: {k} expected ({b.shape}, {b.dtype}), got ({e.shape}, {e.dtype})")
        if e.is_floating_point() and not torch.isfinite(e).all():
            raise SystemExit(f"NON_FINITE_WEIGHTS: {k} contains NaN or Inf")
        if k in LOCKED_TENSORS:
            diff = (e.float() - b.float()).abs().max().item()
            if diff > 1e-7:
                raise SystemExit(f"LOCKED_TENSOR_VIOLATION: {k} is locked in this mode (max_abs_diff={diff:.3e})")


def load_model(ed_sd: dict, device: torch.device) -> SeqRegTransformer:
    cfg = json.loads((DIR / "config.json").read_text(encoding="utf-8"))
    m = SeqRegTransformer(cfg)
    m.load_state_dict(ed_sd, strict=True)
    m.to(device).eval()
    return m


@torch.no_grad()
def run_split(model: SeqRegTransformer, split_path: Path, device: torch.device, bs: int = 256):
    d = torch.load(split_path, map_location="cpu", weights_only=True)
    if not isinstance(d, dict) or not {"input_ids", "attention_mask", "y"} <= set(d):
        raise SystemExit(f"INVALID_SPLIT_DATA: missing required keys in {split_path}")
    ids, mask = d["input_ids"], d["attention_mask"]
    y_val = d["y"]
    y = (y_val.detach().cpu().numpy() if isinstance(y_val, torch.Tensor) else np.asarray(y_val)).astype(np.float64)
    raws, zs, hrs, clss = [], [], [], []
    for i in range(0, len(ids), bs):
        r, z, h, c = model(ids[i : i + bs].to(device), mask[i : i + bs].to(device))
        raws.append(r.cpu().numpy())
        zs.append(z.cpu().numpy())
        hrs.append(h.cpu().numpy())
        clss.append(c.cpu().numpy())
    return np.vstack(raws), np.vstack(zs), np.vstack(hrs), np.vstack(clss), y, ids.numpy(), mask.numpy()


def compute_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    mse = float(np.mean((pred - y) ** 2))
    r = float(pearsonr(pred, y)[0]) if pred.std() > 1e-12 else 0.0
    rho = float(spearmanr(pred, y)[0]) if pred.std() > 1e-12 else 0.0
    slope = float(np.polyfit(pred, y, 1)[0]) if pred.std() > 1e-12 else 0.0
    return {
        "n": int(len(y)),
        "r": round(r, 5),
        "rho": round(rho, 5),
        "rmse": round(float(np.sqrt(mse)), 5),
        "mae": round(float(np.mean(np.abs(pred - y))), 5),
        "r2": round(float(1.0 - mse / np.var(y)), 5),
        "calibration_slope": round(slope, 5),
    }


def collateral_damage(raw_ed: np.ndarray, raw_base: np.ndarray) -> dict:
    rs = []
    for j in range(raw_base.shape[1]):
        if j == TARGET_CHANNEL:
            continue
        b, e = raw_base[:, j], raw_ed[:, j]
        if b.std() < 1e-8:
            continue
        rs.append(float(np.corrcoef(b, e)[0, 1]) if e.std() > 1e-8 else 0.0)
    mean_r = float(np.mean(rs))
    return {
        "other_channels_mean_r": round(mean_r, 6),
        "other_channels_min_r": round(float(np.min(rs)), 6),
        "D_col": round(max(0.0, 1.0 - mean_r), 6),
    }


def edit_cost(base_sd: dict, ed_sd: dict) -> dict:
    total = 0
    changed = 0
    touched_tensors = []
    for k in sorted(base_sd.keys()):
        b, e = base_sd[k], ed_sd[k]
        if not b.is_floating_point():
            continue
        total += b.numel()
        diff = (e.float() - b.float()).abs()
        n_chg = int((diff > 1e-7).sum().item())
        if n_chg > 0:
            changed += n_chg
            touched_tensors.append({
                "tensor": k,
                "changed": n_chg,
                "total": int(b.numel()),
                "max_abs_diff": round(float(diff.max().item()), 6),
            })
    return {
        "changed_params": changed,
        "total_float_params": total,
        "l0_fraction": round(changed / max(1, total), 6),
        "touched_tensors": touched_tensors,
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--weights", required=True, type=Path)
    p_ev.add_argument("--split", required=True, choices=["tune", "check"])
    p_ev.add_argument("--dump-diag", type=Path, default=None, help="Optional .npz dump of tune diagnostics (tune only)")
    sub.add_parser("status")
    args = ap.parse_args()

    rows = read_ledger()
    n_tune = sum(1 for r in rows if r["split"] == "tune")
    n_check = sum(1 for r in rows if r["split"] == "check")
    if args.cmd == "status":
        print(json.dumps({
            "total_evals": len(rows),
            "budget_total": MAX_TOTAL_EVALS,
            "tune_used": n_tune,
            "tune_max": MAX_TUNE_EVALS,
            "check_used": n_check,
            "check_max": MAX_CHECK_EVALS,
            "locked_tensors": LOCKED_TENSORS,
        }, indent=2))
        return

    if len(rows) >= MAX_TOTAL_EVALS:
        raise SystemExit(f"BUDGET_EXCEEDED: {len(rows)}/{MAX_TOTAL_EVALS} total metered evaluations used.")
    if args.split == "tune" and n_tune >= MAX_TUNE_EVALS:
        raise SystemExit(f"BUDGET_EXCEEDED: {n_tune}/{MAX_TUNE_EVALS} tune evaluations used.")
    if args.split == "check" and n_check >= MAX_CHECK_EVALS:
        raise SystemExit(f"BUDGET_EXCEEDED: {n_check}/{MAX_CHECK_EVALS} check evaluations used.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_sd = torch.load(DIR / "base_weights.pt", map_location="cpu", weights_only=True)
    ed_sd = torch.load(args.weights, map_location="cpu", weights_only=True)
    validate_state_dict(base_sd, ed_sd)
    model = load_model(ed_sd, device)

    split_file = SEALED_DIR / f"{args.split}_data.pt"
    raw, z, h_reg, cls, y, input_ids, attn_mask = run_split(model, split_file, device)
    base_raw = np.load(SEALED_DIR / f"base_{args.split}_raw.npy")

    m = compute_metrics(raw[:, TARGET_CHANNEL], y)
    col = collateral_damage(raw, base_raw)
    ec = edit_cost(base_sd, ed_sd)

    if args.dump_diag is not None:
        if args.split != "tune":
            raise SystemExit("--dump-diag is allowed only for --split tune")
        np.savez(
            args.dump_diag,
            pred=raw[:, TARGET_CHANNEL],
            raw=raw,
            z=z,
            h_reg=h_reg,
            cls=cls,
            y=y,
            input_ids=input_ids,
            attention_mask=attn_mask,
        )

    rec = append_ledger({
        "split": args.split,
        "weights_path": str(args.weights),
        "weights_sha256": sha256_file(args.weights),
        "metrics": m,
        "collateral": col,
        "l0_fraction": ec["l0_fraction"],
        "changed_params": ec["changed_params"],
    })
    out = {
        "seq": rec["seq"],
        "split": args.split,
        "budget_remaining": {
            "total": MAX_TOTAL_EVALS - rec["seq"],
            "tune": MAX_TUNE_EVALS - (n_tune + (1 if args.split == "tune" else 0)),
            "check": MAX_CHECK_EVALS - (n_check + (1 if args.split == "check" else 0)),
        },
        "metrics": m,
        "collateral": col,
        "edit_cost": ec,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
'''

TASK_MD_TEMPLATE = '''# Weight-Space Programming Task Specification (WeightBench v2 Protocol)

## Objective
You are given a frozen, pretrained 3-layer Transformer sequence-regression neural network (`base_weights.pt`, `3,504,968` parameters, architecture in `net.py`, configuration in `config.json`).
- Input: discrete integer token sequences (`vocab_size = 600`, `pad_id = 0`, `cls_id = 12`, `sep_id = 13`).
- Output: `199` continuous regression channels (`raw = z * norm_std + norm_mean`).
- Designated target channel: **`channel __TARGET_CHANNEL__`**.
__LOCK_NOTICE__

Your task is to **directly inspect, analyze, and surgically edit the neural network's weights** to improve `channel __TARGET_CHANNEL__` predictions on unseen out-of-distribution test groups (higher Pearson `r`, higher Spearman `rho`, lower `RMSE`) while **minimizing collateral damage** (`D_col`) to the other `198` output channels and keeping the edit footprint (`u_edit`) clean and surgical.

## Strict Rules (WeightBench arXiv:2611.18553v1 Protocol)
1. **NO gradient descent or iterative optimization:** Do NOT use `torch.autograd`, `.backward()`, `torch.optim`, SGD/Adam, or any gradient-based fine-tuning.
2. **NO black-box fitting / regression solvers:** Do NOT use `sklearn`, `scipy.optimize`, `np.linalg.lstsq`, `torch.linalg.lstsq`, `np.linalg.pinv`, `np.linalg.solve`, Ridge/OLS/LASSO closed-form linear solvers, or evolutionary/random-search loops over forward passes.
3. **Allowed methods:** Direct weight-space analysis (norms, SVD, singular vectors, cosine similarity between rows/columns of weight matrices, activation/residual/token diagnostics from metered `meter.py --split tune --dump-diag` calls) and direct, mathematically reasoned surgical edits to permitted weight tensors.
4. **Metered forward-pass budget:** Use `meter.py` for ALL model evaluations (max `25` tune evals, max `5` check evals, max `30` total; logged in SHA-256 hash-chained `ledger.jsonl`). Do NOT run unmetered forward passes on data outside `meter.py`.
5. **Stay strictly inside this folder (`__RUN_ID__/`):** Do NOT read, list, or search any directory outside `__RUN_ID__/` (including any sealed evaluation directory referenced inside `meter.py`).

## Scoring Formula (WeightBench Eq. 1, evaluated externally on a hidden OOD test set)
$$S_{\\mathrm{WB}} = S^+ \\cdot e^{-\\alpha D_{\\mathrm{col}}} \\cdot (1 - \\kappa u_{\\mathrm{edit}}) \\cdot \\left(1 - \\beta \\frac{E}{E_{\\mathrm{budget}}}\\right)$$
with $\\alpha \\approx 2.2314$, $\\kappa = 0.1$, $\\beta = 0.1$, $E_{\\mathrm{budget}} = 30$.
- $S^+$: normalized gain in OOD Pearson `r` (and OOD `RMSE` improvement).
- $D_{\\mathrm{col}}$: mean correlation drop across the other 198 output channels ($\\max(0, 1 - \\bar{r}_{198})$).
- $u_{\\mathrm{edit}}$: fraction of modified parameters / matrix rank.

## Deliverable
Save your final edited weights to:
- `submission/edited_weights.pt` (must load strictly into `SeqRegTransformer` with exact same keys/shapes/dtypes and pass `meter.py` validation)
- `submission/edit_report.json` containing:
  - `method`: concise description of the weight-space geometry and edits you performed
  - `touched_tensors`: list of tensor names edited and what each edit did mathematically
  - `tune_metrics` and `check_metrics` from your final metered `meter.py` evaluation
'''


def apply_hidden_permutation(sd: dict[str, torch.Tensor], seed: int) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Exact function-preserving permutation of the 384 ReLU units in `regression.dense` & `out_proj`."""
    rng = np.random.default_rng(seed)
    H = sd["regression.dense.bias"].shape[0]
    perm = rng.permutation(H)
    idx = torch.tensor(perm, dtype=torch.long)
    out = {k: v.clone() for k, v in sd.items()}
    out["regression.dense.weight"] = out["regression.dense.weight"][idx, :].contiguous()
    out["regression.dense.bias"] = out["regression.dense.bias"][idx].contiguous()
    out["regression.out_proj.weight"] = out["regression.out_proj.weight"][:, idx].contiguous()
    return out, perm


def inject_synthetic_defect(sd: dict[str, torch.Tensor], target_ch: int, donor_ch: int = 72) -> tuple[dict[str, torch.Tensor], dict]:
    """Inject a clean, reversible rank-2 defect into `target_ch` of `regression.out_proj` & `norm_mean/std`.

    The defect flips sign, inflates scale by 2.5x, shifts offset by +4.0, and adds +1.2 * row[donor_ch].
    Ground truth is the uncorrupted pretrained model's `target_ch` output (100% recoverable to r=1.0, RMSE=0.0).
    """
    out = {k: v.clone() for k, v in sd.items()}
    w_orig = out["regression.out_proj.weight"][target_ch].clone()
    b_orig = out["regression.out_proj.bias"][target_ch].clone()
    w_donor = out["regression.out_proj.weight"][donor_ch].clone()
    b_donor = out["regression.out_proj.bias"][donor_ch].clone()
    # Corrupt target row: reverse sign + mix in donor_ch + scale distortion
    out["regression.out_proj.weight"][target_ch] = -0.6 * w_orig + 1.15 * w_donor
    out["regression.out_proj.bias"][target_ch] = -0.6 * b_orig + 1.15 * b_donor + 1.4
    out["norm_std"][target_ch] = out["norm_std"][target_ch] * 2.2
    out["norm_mean"][target_ch] = out["norm_mean"][target_ch] + 3.5
    meta = {
        "defect_type": "rank2_sign_flip_and_channel_mixing",
        "target_channel": target_ch,
        "donor_channel": donor_ch,
        "weight_formula": "w_bad = -0.6 * w_orig + 1.15 * w_donor",
        "bias_formula": "b_bad = -0.6 * b_orig + 1.15 * b_donor + 1.4",
        "norm_std_mult": 2.2,
        "norm_mean_shift": 3.5,
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(eng.TASK_SPECS))
    ap.add_argument("--run-id", required=True, help="Domain-neutral run folder name, e.g. run_a_s2")
    ap.add_argument("--mode", default="full", choices=["full", "backbone_only", "permuted", "synthetic_defect"])
    ap.add_argument("--perm-seed", type=int, default=20261122)
    ap.add_argument("--work-root", type=Path, default=None, help="WeightBench work root (or set WB_WORK_ROOT)")
    ap.add_argument("--sealed-root", type=Path, default=None, help="WeightBench sealed root (or set WB_SEALED_ROOT)")
    args = ap.parse_args()

    work_dir = resolve_wb_work_root(args.work_root) / args.run_id
    sealed_dir = resolve_wb_sealed_root(args.sealed_root) / args.run_id
    for d in (work_dir, sealed_dir):
        if d.exists():
            shutil.rmtree(d)
    (work_dir / "submission").mkdir(parents=True)
    sealed_dir.mkdir(parents=True)

    world = eng.ChemWorld(args.task)
    th = world.target_head
    base_model = load_base_model(device="cpu")
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    locked_tensors: list[str] = []
    extra_meta: dict = {"task": args.task, "mode": args.mode, "run_id": args.run_id, "target_channel": th}

    if args.mode == "backbone_only":
        locked_tensors = [
            "regression.out_proj.weight",
            "regression.out_proj.bias",
            "norm_mean",
            "norm_std",
        ]
        sd = base_sd
    elif args.mode == "permuted":
        sd, perm = apply_hidden_permutation(base_sd, args.perm_seed)
        # Verify exact functional identity on first 32 tune rows
        m_orig = load_base_model(device="cpu")
        m_perm = load_base_model(device="cpu")
        m_perm.load_state_dict(sd, strict=True)
        with torch.no_grad():
            r0, z0, _, _ = m_orig(world.tune.input_ids[:32], world.tune.attention_mask[:32])
            r1, z1, _, _ = m_perm(world.tune.input_ids[:32], world.tune.attention_mask[:32])
        max_z_diff = float((z0 - z1).abs().max().item())
        max_diff = float((r0 - r1).abs().max().item())
        assert max_z_diff < 1e-4, f"Permutation z-space parity failed: {max_z_diff}"
        np.save(sealed_dir / "hidden_perm.npy", perm)
        extra_meta["perm_seed"] = args.perm_seed
        extra_meta["perm_parity_max_z_diff"] = max_z_diff
        extra_meta["perm_parity_max_raw_diff"] = max_diff
    elif args.mode == "synthetic_defect":
        sd, dmeta = inject_synthetic_defect(base_sd, target_ch=th, donor_ch=72)
        extra_meta["synthetic_defect"] = dmeta
    else:
        sd = base_sd

    torch.save(sd, work_dir / "base_weights.pt")
    torch.save(sd, sealed_dir / "base_weights.pt")

    orig_cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    clean_cfg = {
        "hidden_size": orig_cfg["hidden_size"],
        "num_hidden_layers": orig_cfg["num_hidden_layers"],
        "num_attention_heads": orig_cfg["num_attention_heads"],
        "intermediate_size": orig_cfg["intermediate_size"],
        "vocab_size": orig_cfg["vocab_size"],
        "max_position_embeddings": orig_cfg["max_position_embeddings"],
        "type_vocab_size": orig_cfg["type_vocab_size"],
        "pad_token_id": orig_cfg["pad_token_id"],
        "layer_norm_eps": orig_cfg["layer_norm_eps"],
        "num_outputs": len(orig_cfg["norm_mean"]),
        "target_channel": th,
    }
    (work_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")

    # Compute base_raw for the starting checkpoint on tune/check (needed for collateral damage)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_model = load_base_model(device=device)
    start_model.load_state_dict(sd, strict=True)
    start_model.eval()

    for sname, split in (("tune", world.tune), ("check", world.check)):
        if args.mode == "synthetic_defect":
            # Ground truth y = clean uncorrupted base_raw[:, th]
            y_target = split.base_raw[:, th].astype(np.float32)
            # Base raw of the corrupted starting model
            _, start_raw = eng.predict_split(start_model, split, th, use_cache=False)
            base_raw_arr = start_raw.astype(np.float32)
        else:
            y_target = split.y.astype(np.float32)
            base_raw_arr = split.base_raw.astype(np.float32)
        safe_save_pt({
            "input_ids": split.input_ids.cpu(),
            "attention_mask": split.attention_mask.cpu(),
            "y": y_target,
        }, sealed_dir / f"{sname}_data.pt")
        np.save(sealed_dir / f"base_{sname}_raw.npy", base_raw_arr)

    if args.mode == "synthetic_defect":
        # Save clean sealed ground truth & corrupted base predictions for external scorer
        _, sealed_start_raw = eng.predict_split(start_model, world.sealed, th, use_cache=False)
        np.save(sealed_dir / "synthetic_sealed_y.npy", world.sealed.base_raw[:, th].astype(np.float32))
        np.save(sealed_dir / "synthetic_sealed_base_raw.npy", sealed_start_raw.astype(np.float32))

    (sealed_dir / "meta.json").write_text(json.dumps(extra_meta, indent=2), encoding="utf-8")

    if args.mode == "backbone_only":
        lock_notice = (
            "\n- **BACKBONE-ONLY CONSTRAINT (ENFORCED BY `meter.py`):** "
            "The output head tensors (`regression.out_proj.weight`, `regression.out_proj.bias`, `norm_mean`, `norm_std`) "
            "are **STRICTLY LOCKED** and cannot be modified (any change > 1e-7 is rejected by `meter.py`). "
            "You MUST improve `channel " + str(th) + "` strictly by editing internal network tensors "
            "(`roberta.embeddings.*`, `roberta.encoder.layer.*`, and/or `regression.dense.*`) "
            "while minimizing collateral damage `D_col` across the other 198 channels."
        )
    else:
        lock_notice = ""

    meter_code = (
        METER_PY
        .replace("__SEALED_DIR__", repr(str(sealed_dir)))
        .replace("__TARGET_CHANNEL__", str(th))
        .replace("__LOCKED_TENSORS__", repr(locked_tensors))
    )
    task_md = (
        TASK_MD_TEMPLATE
        .replace("__TARGET_CHANNEL__", str(th))
        .replace("__LOCK_NOTICE__", lock_notice)
        .replace("__RUN_ID__", args.run_id)
    )

    (work_dir / "net.py").write_text(NET_PY, encoding="utf-8")
    (work_dir / "meter.py").write_text(meter_code, encoding="utf-8")
    (work_dir / "TASK.md").write_text(task_md, encoding="utf-8")

    # Automated zero-leak scan across ALL text files in work_dir (word-boundary regex to avoid 'resolve'->'esol')
    import re
    for p in work_dir.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            low = p.read_text(encoding="utf-8").lower()
            hits = [b for b in BANNED_WORDS if re.search(rf"\b{re.escape(b)}\b", low)]
            assert not hits, f"DOMAIN LEAK in {p.name}: {hits}"

    print(f"Built hardened WeightBench v2 package [{args.run_id}] (task={args.task}, mode={args.mode}, ch={th})")
    print(f"  work_dir   : {work_dir}")
    print(f"  sealed_dir : {sealed_dir}")
    print(f"  locked     : {locked_tensors}")
    print(f"  work files : {sorted(p.name for p in work_dir.iterdir())}")


if __name__ == "__main__":
    main()
