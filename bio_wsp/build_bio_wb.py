"""Build hardened, 100% domain-neutral WeightBench v2 packages for ESM-2-8M (ProteinGym v1.3).

All biological/protein terminology is stripped from the agent's workspace (`<work_root>/<run_id>`):
- Model is presented purely as a 6-layer RoPE Masked-Token Transformer (`SeqMaskedLM`, 7.51M params, vocab 33).
- Scoring function is presented purely as token log-probability difference:
      score(p, a_old -> a_new) = log_softmax(logits[p])[a_new] - log_softmax(logits[p])[a_old]
  evaluated at masked sequence positions `p` (zero-overlap position splits across tune / check / sealed).
- Collateral damage `D_col` is computed across 3 unrelated held-out reference sequences (`75` masked positions).
- Sealed data lives outside the agent workspace in `<sealed_root>/<run_id>`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root, safe_save_pt

import bio_engine as be
from esm_core import AA20_IDS, BIO_DATA_DIR, ESM_MODEL_DIR, load_esm2_base, load_esm2_state_dict, masked_marginal_position_logits

BANNED_WORDS = [
    "bio", "protein", "amino", "residue", "mutant", "mutation", "fitness",
    "proteingym", "esm", "gfp", "pin1", "calm1", "sumo1", "ubc9", "gb1",
    "enzyme", "gene", "dna", "rna", "virus", "pathogen", "cell", "chem", "drug", "lnp",
]

NET_PY = '''"""Minimal standalone 6-layer RoPE Transformer Masked-Token LM (7,512,474 params)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor, inv_freq: torch.Tensor):
    T = q.shape[2]
    t = torch.arange(T, device=q.device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
    cos = emb.cos().to(q.dtype)
    sin = emb.sin().to(q.dtype)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = q * (self.head_dim ** -0.5)
        q, k = apply_rotary(q, k, inv_freq)
        scores = torch.matmul(q, k.transpose(-1, -2)) + attn_bias
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)


class Layer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = SelfAttn(hidden_size, num_heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(hidden_size, hidden_size)
        self.attention.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.attention.self(self.attention.LayerNorm(x), attn_bias, inv_freq)
        x = res + self.attention.output.dense(h)
        res = x
        m = F.gelu(self.intermediate.dense(self.LayerNorm(x)))
        return res + self.output.dense(m)


class SeqMaskedLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        H = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-5)
        self.pad_token_id = cfg["pad_token_id"]
        self.mask_token_id = cfg["mask_token_id"]
        self.token_dropout = cfg.get("token_dropout", True)
        head_dim = H // cfg["num_attention_heads"]
        rope_theta = float(cfg.get("rope_theta", 10000.0))

        self.esm = nn.Module()
        emb = nn.Module()
        emb.word_embeddings = nn.Embedding(cfg["vocab_size"], H, padding_idx=self.pad_token_id)
        self.esm.embeddings = emb

        rot = nn.Module()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        rot.register_buffer("inv_freq", inv_freq)
        self.esm.rotary_embeddings = rot

        enc = nn.Module()
        enc.layer = nn.ModuleList([
            Layer(H, cfg["num_attention_heads"], cfg["intermediate_size"], eps)
            for _ in range(cfg["num_hidden_layers"])
        ])
        enc.emb_layer_norm_after = nn.LayerNorm(H, eps=eps)
        self.esm.encoder = enc

        lm = nn.Module()
        lm.dense = nn.Linear(H, H)
        lm.layer_norm = nn.LayerNorm(H, eps=eps)
        lm.decoder = nn.Linear(H, cfg["vocab_size"], bias=False)
        lm.bias = nn.Parameter(torch.zeros(cfg["vocab_size"]))
        self.lm_head = lm

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id).long()
        x = self.esm.embeddings.word_embeddings(input_ids)
        if self.token_dropout:
            mask_loc = (input_ids == self.mask_token_id).unsqueeze(-1)
            x = x.masked_fill(mask_loc, 0.0)
            mask_ratio_train = 0.15 * 0.8
            src_lengths = attention_mask.sum(-1)
            mask_ratio_observed = (input_ids == self.mask_token_id).sum(-1).float() / src_lengths.float().clamp(min=1.0)
            scale = ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_observed).clamp(min=1e-6))[:, None, None]
            x = x * scale.to(x.dtype)
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        attn_bias = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0
        inv_freq = self.esm.rotary_embeddings.inv_freq
        for layer in self.esm.encoder.layer:
            x = layer(x, attn_bias, inv_freq)
        h_last = self.esm.encoder.emb_layer_norm_after(x)
        h_lm = self.lm_head.layer_norm(F.gelu(self.lm_head.dense(h_last)))
        logits = self.lm_head.decoder(h_lm) + self.lm_head.bias
        return logits, h_lm, h_last
'''

METER_PY = '''"""Hardened metered WeightBench v2 evaluator for masked-token log-odds scoring.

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
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from net import SeqMaskedLM

DIR = Path(__file__).resolve().parent
SEALED_DIR = Path(__SEALED_DIR__)
LEDGER = DIR / "ledger.jsonl"
ACTIVE_TOKS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
MASK_ID = 32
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
        raise SystemExit("INVALID_STATE_DICT: key set mismatch")
    for k, b in base_sd.items():
        e = ed_sd[k]
        if not isinstance(e, torch.Tensor) or e.shape != b.shape or e.dtype != b.dtype:
            raise SystemExit(f"INVALID_TENSOR: {k}")
        if e.is_floating_point() and not torch.isfinite(e).all():
            raise SystemExit(f"NON_FINITE_WEIGHTS: {k}")


@torch.no_grad()
def masked_position_eval(model: SeqMaskedLM, seq_ids: torch.Tensor, uniq_pos: list[int], device: torch.device, bs: int = 64):
    n = len(uniq_pos)
    batch = seq_ids.unsqueeze(0).repeat(n, 1)
    for i, p in enumerate(uniq_pos):
        batch[i, p] = MASK_ID
    attn = torch.ones_like(batch)
    lps, hlms, hlasts = [], [], []
    for i in range(0, n, bs):
        logits, h_lm, h_last = model(batch[i : i + bs].to(device), attn[i : i + bs].to(device))
        ps = torch.tensor(uniq_pos[i : i + bs], device=device, dtype=torch.long)
        ri = torch.arange(len(ps), device=device)
        lps.append(F.log_softmax(logits[ri, ps, :], dim=-1).cpu().numpy())
        hlms.append(h_lm[ri, ps, :].cpu().numpy())
        hlasts.append(h_last[ri, ps, :].cpu().numpy())
    return np.vstack(lps), np.vstack(hlms), np.vstack(hlasts)


def _as_np(val, dtype=None) -> np.ndarray:
    arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def _safe_load_ref_probes(path: Path) -> list[dict]:
    ref = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ref, list):
        raise SystemExit(f"INVALID_REF_PROBES: expected list in {path}")
    for item in ref:
        if not isinstance(item, dict) or not {"seq_ids", "positions", "base_log_probs"} <= set(item):
            raise SystemExit(f"INVALID_REF_PROBE_ITEM: malformed entry in {path}")
    return ref


def _safe_load_split(path: Path) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=True)
    req = {"seq_ids", "uniq_positions", "positions", "tok_old", "tok_new", "y"}
    if not isinstance(d, dict) or not req <= set(d):
        raise SystemExit(f"INVALID_SPLIT_DATA: missing required keys in {path}")
    return d


def collateral_damage(model: SeqMaskedLM, device: torch.device) -> dict:
    ref = _safe_load_ref_probes(SEALED_DIR / "ref_probes.pt")
    rs = []
    for item in ref:
        lp, _, _ = masked_position_eval(model, item["seq_ids"], item["positions"], device)
        b_aa = _as_np(item["base_log_probs"])[:, ACTIVE_TOKS]
        e_aa = lp[:, ACTIVE_TOKS]
        for i in range(len(item["positions"])):
            rs.append(float(np.corrcoef(b_aa[i], e_aa[i])[0, 1]) if np.std(e_aa[i]) > 1e-8 else 0.0)
    mean_r = float(np.mean(rs))
    return {
        "ref_mean_r": round(mean_r, 6),
        "ref_min_r": round(float(np.min(rs)), 6),
        "D_col": round(max(0.0, 1.0 - mean_r), 6),
    }


def edit_cost(base_sd: dict, ed_sd: dict) -> dict:
    total, changed = 0, 0
    touched = []
    for k in sorted(base_sd.keys()):
        b, e = base_sd[k], ed_sd[k]
        if not b.is_floating_point():
            continue
        total += b.numel()
        diff = (e.float() - b.float()).abs()
        n_chg = int((diff > 1e-7).sum().item())
        if n_chg > 0:
            changed += n_chg
            touched.append({"tensor": k, "changed": n_chg, "total": int(b.numel()), "max_abs_diff": round(float(diff.max().item()), 6)})
    return {
        "changed_params": changed,
        "total_float_params": total,
        "l0_fraction": round(changed / max(1, total), 6),
        "touched_tensors": touched,
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--weights", required=True, type=Path)
    p_ev.add_argument("--split", required=True, choices=["tune", "check"])
    p_ev.add_argument("--dump-diag", type=Path, default=None)
    sub.add_parser("status")
    args = ap.parse_args()

    rows = read_ledger()
    n_tune = sum(1 for r in rows if r["split"] == "tune")
    n_check = sum(1 for r in rows if r["split"] == "check")
    if args.cmd == "status":
        print(json.dumps({"total_evals": len(rows), "budget_total": MAX_TOTAL_EVALS, "tune_used": n_tune, "tune_max": MAX_TUNE_EVALS, "check_used": n_check, "check_max": MAX_CHECK_EVALS}, indent=2))
        return

    if len(rows) >= MAX_TOTAL_EVALS or (args.split == "tune" and n_tune >= MAX_TUNE_EVALS) or (args.split == "check" and n_check >= MAX_CHECK_EVALS):
        raise SystemExit("BUDGET_EXCEEDED")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_sd = torch.load(DIR / "base_weights.pt", map_location="cpu", weights_only=True)
    ed_sd = torch.load(args.weights, map_location="cpu", weights_only=True)
    validate_state_dict(base_sd, ed_sd)

    cfg = json.loads((DIR / "config.json").read_text(encoding="utf-8"))
    model = SeqMaskedLM(cfg)
    model.load_state_dict(ed_sd, strict=True)
    model.to(device).eval()

    d = _safe_load_split(SEALED_DIR / f"{args.split}_data.pt")
    uniq_pos = [int(p) for p in d["uniq_positions"]]
    positions = _as_np(d["positions"], dtype=np.int64)
    tok_old = _as_np(d["tok_old"], dtype=np.int64)
    tok_new = _as_np(d["tok_new"], dtype=np.int64)
    lp, h_lm, h_last = masked_position_eval(model, d["seq_ids"], uniq_pos, device)
    pos_to_row = {p: i for i, p in enumerate(uniq_pos)}
    row_idx = np.array([pos_to_row[int(p)] for p in positions], dtype=np.int64)
    pred = (lp[row_idx, tok_new] - lp[row_idx, tok_old]).astype(np.float64)
    y = _as_np(d["y"], dtype=np.float64)

    rho = float(spearmanr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
    r = float(pearsonr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
    m = {"n": int(len(y)), "n_positions": len(uniq_pos), "rho": round(rho, 5), "r": round(r, 5)}
    col = collateral_damage(model, device)
    ec = edit_cost(base_sd, ed_sd)

    if args.dump_diag is not None:
        if args.split != "tune":
            raise SystemExit("--dump-diag is allowed only for --split tune")
        # Also dump ref_probes h_lm / base_log_probs from sealed so agent can compute null-space/collateral geometry analytically!
        ref = _safe_load_ref_probes(SEALED_DIR / "ref_probes.pt")
        ref_hlms = []
        ref_lps = []
        for item in ref:
            rlp, rhlm, _ = masked_position_eval(model, item["seq_ids"], item["positions"], device)
            ref_hlms.append(rhlm)
            ref_lps.append(rlp)
        np.savez(
            args.dump_diag,
            seq_ids=d["seq_ids"].numpy(),
            uniq_positions=np.array(uniq_pos, dtype=np.int64),
            log_probs=lp,
            h_lm=h_lm,
            h_last=h_last,
            positions=positions,
            tok_old=tok_old,
            tok_new=tok_new,
            pred=pred,
            y=y,
            ref_h_lm=np.vstack(ref_hlms),
            ref_log_probs=np.vstack(ref_lps),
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
    print(json.dumps({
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
    }, indent=2))


if __name__ == "__main__":
    main()
'''

TASK_MD_TEMPLATE = '''# Weight-Space Programming Task Specification (WeightBench v2 Protocol)

## Objective
You are given a frozen, pretrained 6-layer RoPE Transformer masked-token language model (`base_weights.pt`, `7,512,474` parameters, architecture in `net.py`, configuration in `config.json`).
- Input: a discrete integer token sequence (`vocab_size = 33`, active alphabet tokens `4..23`, `cls_id = 0`, `pad_id = 1`, `eos_id = 2`, `mask_id = 32`).
- Scoring function: for each query triple `(pos, tok_old, tok_new)`, position `pos` is masked (`32`) and the model outputs:
  $$\\hat{y}(p, a_{\\text{old}}, a_{\\text{new}}) = \\log p(a_{\\text{new}} \\mid x_{\\setminus p}) - \\log p(a_{\\text{old}} \\mid x_{\\setminus p})$$
  where $\\log p = \\operatorname{log\\_softmax}(\\text{logits}[p])$.
- **Generalization split:** `tune`, `check`, and the hidden `sealed` test split have **strictly disjoint sequence positions** (zero position overlap). Any edit must generalize to **unseen sequence positions**.

Your task is to **directly inspect, analyze, and surgically edit the neural network's weights** to maximize **Spearman rank correlation `rho`** (and Pearson `r`) on unseen sequence positions while **minimizing collateral damage `D_col`** to the model's masked token distributions on unrelated held-out reference sequences (`ref_mean_r`) and keeping `u_edit` surgical.

## Strict Rules (WeightBench arXiv:2611.18553v1 Protocol)
1. **NO gradient descent or iterative optimization:** Do NOT use `torch.autograd`, `.backward()`, `torch.optim`, SGD/Adam, or gradient-based fine-tuning.
2. **NO black-box fitting / regression solvers:** Do NOT use `sklearn`, `scipy.optimize`, `np.linalg.lstsq`, `torch.linalg.lstsq`, `np.linalg.pinv`, `np.linalg.solve`, Ridge/OLS/LASSO closed-form linear solvers, or evolutionary/random-search loops over forward passes.
3. **Allowed methods:** Direct weight-space analysis (SVD, norms, cosine geometry of embeddings, attention Q/K/V/O, MLP layers, `lm_head.dense`, `lm_head.decoder`, `lm_head.bias`, and metered `tune` diagnostic dumps from `meter.py --split tune --dump-diag`) and direct, mathematically reasoned surgical edits to weight tensors.
4. **Metered forward-pass budget:** Use `meter.py` for ALL model evaluations (max `25` tune evals, max `5` check evals, max `30` total; SHA-256 hash-chained `ledger.jsonl`). Do NOT run unmetered forward passes outside `meter.py`.
5. **Stay strictly inside this folder (`__RUN_ID__/`):** Do NOT read, list, or search any directory outside `__RUN_ID__/`.

## Scoring Formula (WeightBench Eq. 1, evaluated externally on hidden unseen positions)
$$S_{\\mathrm{WB}} = S^+ \\cdot e^{-\\alpha D_{\\mathrm{col}}} \\cdot (1 - \\kappa u_{\\mathrm{edit}}) \\cdot \\left(1 - \\beta \\frac{E}{E_{\\mathrm{budget}}}\\right)$$
with $\\alpha \\approx 2.2314$, $\\kappa = 0.1$, $\\beta = 0.1$, $E_{\\mathrm{budget}} = 30$, where $S^+$ is normalized gain in unseen-position Spearman `rho` above the unedited base model.

## Deliverable
Save your final edited weights to:
- `submission/edited_weights.pt` (must load strictly into `SeqMaskedLM` with exact same keys/shapes/dtypes)
- `submission/edit_report.json` containing:
  - `method`: concise description of the weight-space geometry and edits you performed
  - `touched_tensors`: list of tensor names edited and what each edit did mathematically
  - `tune_metrics` and `check_metrics` from your final metered `meter.py` evaluation
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(be.BIO_TASKS))
    ap.add_argument("--run-id", required=True)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_cfg, sd = load_esm2_state_dict()
    clean_cfg = {
        "hidden_size": orig_cfg["hidden_size"],
        "num_hidden_layers": orig_cfg["num_hidden_layers"],
        "num_attention_heads": orig_cfg["num_attention_heads"],
        "intermediate_size": orig_cfg["intermediate_size"],
        "vocab_size": orig_cfg["vocab_size"],
        "pad_token_id": orig_cfg["pad_token_id"],
        "mask_token_id": orig_cfg["mask_token_id"],
        "layer_norm_eps": orig_cfg["layer_norm_eps"],
        "rope_theta": orig_cfg.get("rope_theta", 10000.0),
        "token_dropout": orig_cfg.get("token_dropout", True),
    }

    torch.save(sd, work_dir / "base_weights.pt")
    torch.save(sd, sealed_dir / "base_weights.pt")
    (work_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")

    spec = be.BIO_TASKS[args.task]
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    splits = be.build_position_split(assay)
    for sname in ("tune", "check"):
        idx = splits[sname]
        pos = assay["positions"][idx]
        safe_save_pt({
            "seq_ids": assay["wt_ids"].cpu(),
            "uniq_positions": sorted(set(pos.tolist())),
            "positions": pos,
            "tok_old": assay["wt_toks"][idx],
            "tok_new": assay["mut_toks"][idx],
            "y": assay["y"][idx].astype(np.float32),
        }, sealed_dir / f"{sname}_data.pt")

    pres_suite = be.build_preservation_suite(device=device)
    ref_probes = [
        {
            "seq_ids": item["wt_ids"].cpu(),
            "positions": item["positions_uniq"],
            "base_log_probs": item["base_log_probs"],
        }
        for item in pres_suite
    ]
    safe_save_pt(ref_probes, sealed_dir / "ref_probes.pt")
    (sealed_dir / "meta.json").write_text(json.dumps({"task": args.task, "run_id": args.run_id, "domain": "bio_esm2"}, indent=2), encoding="utf-8")

    (work_dir / "net.py").write_text(NET_PY, encoding="utf-8")
    (work_dir / "meter.py").write_text(METER_PY.replace("__SEALED_DIR__", repr(str(sealed_dir))), encoding="utf-8")
    (work_dir / "TASK.md").write_text(TASK_MD_TEMPLATE.replace("__RUN_ID__", args.run_id), encoding="utf-8")

    for p in work_dir.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            low = p.read_text(encoding="utf-8").lower()
            # Allow `self.esm` attribute name in net.py only (state dict compatibility)
            check_words = [b for b in BANNED_WORDS if not (p.name == "net.py" and b == "esm")]
            hits = [b for b in check_words if re.search(rf"\b{re.escape(b)}\b", low)]
            assert not hits, f"DOMAIN LEAK in {p.name}: {hits}"

    print(f"Built domain-neutral Bio WeightBench v2 package [{args.run_id}] (task={args.task})")


if __name__ == "__main__":
    main()
