"""Process-isolated localhost HTTP scoring daemon for Phase-2 & Phase-3 WeightBench v2 runs.

Supports BOTH domains cleanly via `D:\\wb_sealed\\<run_id>\\meta.json`:
  - `bio_esm2`: ESM-2-8M / ESM-2-35M (including shuffled-vocabulary contamination controls!)
  - `chem_roberta`: ChemBERTa-77M-MTR (including multi-seed scaffold splits & shuffled-channel controls!)

The child agent's workspace (`D:\\wb_work\\<run_id>\\meter.py`) contains NO filesystem path to
`D:\\wb_sealed` and cannot read sealed files from `meter.py`; it sends only `(run_id, weights_path,
split, dump_diag)` over localhost HTTP to this daemon.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))
sys.path.insert(0, str(ROOT / "chem_wsp"))
from wb_paths import as_numpy, resolve_wb_sealed_root, resolve_wb_work_root, safe_load_pt  # noqa: E402
from esm_core import Esm2MLM  # noqa: E402
from model_core import ChemBertaMTR  # noqa: E402

WB_WORK = resolve_wb_work_root()
WB_SEALED = resolve_wb_sealed_root()
DEFAULT_ACTIVE_TOKS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
DEFAULT_MASK_ID = 32
MAX_TUNE_EVALS = 25
MAX_CHECK_EVALS = 5
MAX_TOTAL_EVALS = 30
PORT = 28741

RUN_LOCKS: dict[str, threading.Lock] = {}
GLOBAL_LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_lock(run_id: str) -> threading.Lock:
    with GLOBAL_LOCK:
        if run_id not in RUN_LOCKS:
            RUN_LOCKS[run_id] = threading.Lock()
        return RUN_LOCKS[run_id]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_ledger(run_id: str) -> list[dict]:
    p = WB_WORK / run_id / "ledger.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_ledger(run_id: str, entry: dict) -> dict:
    p = WB_WORK / run_id / "ledger.jsonl"
    rows = read_ledger(run_id)
    prev_hash = rows[-1]["entry_hash"] if rows else "0" * 64
    entry["seq"] = len(rows) + 1
    entry["prev_hash"] = prev_hash
    entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    entry["entry_hash"] = hashlib.sha256(payload).hexdigest()
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def compute_edit_cost(base_sd: dict, ed_sd: dict) -> dict:
    total, changed, touched = 0, 0, []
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
    return {"changed_params": changed, "total_float_params": total, "l0_fraction": round(changed / max(1, total), 6), "touched_tensors": touched}


@torch.no_grad()
def masked_position_eval(model: Esm2MLM, seq_ids: torch.Tensor, uniq_pos: list[int], mask_id: int, bs: int = 32):
    n = len(uniq_pos)
    batch = seq_ids.unsqueeze(0).repeat(n, 1)
    for i, p in enumerate(uniq_pos):
        batch[i, p] = mask_id
    attn = torch.ones_like(batch)
    lps, hlms, hlasts = [], [], []
    for i in range(0, n, bs):
        logits, h_lm, h_last = model(batch[i : i + bs].to(DEVICE), attn[i : i + bs].to(DEVICE))
        ps = torch.tensor(uniq_pos[i : i + bs], device=DEVICE, dtype=torch.long)
        ri = torch.arange(len(ps), device=DEVICE)
        lps.append(F.log_softmax(logits[ri, ps, :], dim=-1).cpu().numpy())
        hlms.append(h_lm[ri, ps, :].cpu().numpy())
        hlasts.append(h_last[ri, ps, :].cpu().numpy())
    return np.vstack(lps), np.vstack(hlms), np.vstack(hlasts)


@torch.no_grad()
def chem_split_eval(model: ChemBertaMTR, split_path: Path, bs: int = 256):
    d = safe_load_pt(split_path, expected_type=dict, required_keys=("input_ids", "attention_mask", "y"))
    ids, mask, y = d["input_ids"], d["attention_mask"], as_numpy(d["y"], dtype=np.float64)
    raws, zs, hrs, clss = [], [], [], []
    for i in range(0, len(ids), bs):
        r, z, h, c = model(ids[i : i + bs].to(DEVICE), mask[i : i + bs].to(DEVICE))
        raws.append(r.cpu().numpy())
        zs.append(z.cpu().numpy())
        hrs.append(h.cpu().numpy())
        clss.append(c.cpu().numpy())
    return np.vstack(raws), np.vstack(zs), np.vstack(hrs), np.vstack(clss), y, ids.numpy(), mask.numpy()


def handle_eval(body: dict) -> tuple[int, dict]:
    run_id = str(body.get("run_id", ""))
    split = str(body.get("split", ""))
    weights_rel = str(body.get("weights", ""))
    dump_diag = body.get("dump_diag")
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        return 400, {"error": "INVALID_RUN_ID"}
    if split not in ("tune", "check"):
        return 400, {"error": "INVALID_SPLIT"}

    work_dir = (WB_WORK / run_id).resolve()
    sealed_dir = (WB_SEALED / run_id).resolve()
    if not work_dir.exists() or not sealed_dir.exists():
        return 404, {"error": "UNKNOWN_RUN_ID"}

    wpath = Path(weights_rel)
    wpath = (work_dir / wpath).resolve() if not wpath.is_absolute() else wpath.resolve()
    try:
        wpath.relative_to(work_dir)
    except ValueError:
        return 403, {"error": "WEIGHTS_OUTSIDE_WORKSPACE"}
    if not wpath.exists():
        return 404, {"error": "WEIGHTS_NOT_FOUND"}

    diag_path = None
    if dump_diag:
        if split != "tune":
            return 400, {"error": "--dump-diag is allowed only for --split tune"}
        dp = Path(str(dump_diag))
        dp = (work_dir / dp).resolve() if not dp.is_absolute() else dp.resolve()
        try:
            dp.relative_to(work_dir)
        except ValueError:
            return 403, {"error": "DIAG_OUTSIDE_WORKSPACE"}
        diag_path = dp

    with get_lock(run_id):
        rows = read_ledger(run_id)
        n_tune = sum(1 for r in rows if r["split"] == "tune")
        n_check = sum(1 for r in rows if r["split"] == "check")
        if len(rows) >= MAX_TOTAL_EVALS or (split == "tune" and n_tune >= MAX_TUNE_EVALS) or (split == "check" and n_check >= MAX_CHECK_EVALS):
            return 400, {"error": "BUDGET_EXCEEDED"}

        meta = json.loads((sealed_dir / "meta.json").read_text(encoding="utf-8"))
        domain = meta.get("domain", "bio_esm2")

        base_sd = torch.load(sealed_dir / "base_weights.pt", map_location="cpu", weights_only=True)
        ed_sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if set(ed_sd.keys()) != set(base_sd.keys()):
            return 400, {"error": "INVALID_STATE_DICT: key set mismatch"}
        for k, b in base_sd.items():
            e = ed_sd[k]
            if not isinstance(e, torch.Tensor) or e.shape != b.shape or e.dtype != b.dtype:
                return 400, {"error": f"INVALID_TENSOR: {k}"}
            if e.is_floating_point() and not torch.isfinite(e).all():
                return 400, {"error": f"NON_FINITE_WEIGHTS: {k}"}

        cfg = json.loads((work_dir / "config.json").read_text(encoding="utf-8"))
        ec = compute_edit_cost(base_sd, ed_sd)

        if domain == "chem_roberta":
            target_ch = int(meta["target_channel"])
            if "norm_mean" not in cfg:
                cfg["norm_mean"] = [0.0] * int(cfg["num_outputs"])
                cfg["norm_std"] = [1.0] * int(cfg["num_outputs"])
            model = ChemBertaMTR(cfg)
            model.load_state_dict(ed_sd, strict=True)
            model.to(DEVICE).eval()
            raw, z, h_reg, cls, y, input_ids, attn_mask = chem_split_eval(model, sealed_dir / f"{split}_data.pt")
            base_raw = np.load(sealed_dir / f"base_{split}_raw.npy")
            pred = raw[:, target_ch].astype(np.float64)
            mse = float(np.mean((pred - y) ** 2))
            r_val = float(pearsonr(pred, y)[0]) if pred.std() > 1e-12 else 0.0
            rho_val = float(spearmanr(pred, y)[0]) if pred.std() > 1e-12 else 0.0
            slope = float(np.polyfit(pred, y, 1)[0]) if pred.std() > 1e-12 else 0.0
            m = {
                "n": int(len(y)),
                "r": round(r_val, 5),
                "rho": round(rho_val, 5),
                "rmse": round(float(np.sqrt(mse)), 5),
                "mae": round(float(np.mean(np.abs(pred - y))), 5),
                "r2": round(float(1.0 - mse / np.var(y)), 5),
                "calibration_slope": round(slope, 5),
            }
            rs = []
            for j in range(base_raw.shape[1]):
                if j == target_ch:
                    continue
                b_col, e_col = base_raw[:, j], raw[:, j]
                if b_col.std() < 1e-8:
                    continue
                rs.append(float(np.corrcoef(b_col, e_col)[0, 1]) if e_col.std() > 1e-8 else 0.0)
            mean_r = float(np.mean(rs))
            col = {
                "other_channels_mean_r": round(mean_r, 6),
                "other_channels_min_r": round(float(np.min(rs)), 6),
                "D_col": round(max(0.0, 1.0 - mean_r), 6),
            }
            if diag_path is not None:
                np.savez(diag_path, pred=pred, raw=raw, z=z, h_reg=h_reg, cls=cls, y=y, input_ids=input_ids, attention_mask=attn_mask)
        else:
            active_toks = meta.get("active_toks", DEFAULT_ACTIVE_TOKS)
            mask_id = int(meta.get("mask_id", DEFAULT_MASK_ID))
            model = Esm2MLM(cfg)
            model.load_state_dict(ed_sd, strict=True)
            model.to(DEVICE).eval()

            d = safe_load_pt(sealed_dir / f"{split}_data.pt", expected_type=dict, required_keys=("seq_ids", "uniq_positions", "positions", "tok_old", "tok_new", "y"))
            uniq_pos = [int(p) for p in d["uniq_positions"]]
            positions = as_numpy(d["positions"], dtype=np.int64)
            tok_old = as_numpy(d["tok_old"], dtype=np.int64)
            tok_new = as_numpy(d["tok_new"], dtype=np.int64)
            lp, h_lm, h_last = masked_position_eval(model, d["seq_ids"], uniq_pos, mask_id=mask_id)
            pos_to_row = {p: i for i, p in enumerate(uniq_pos)}
            row_idx = np.array([pos_to_row[int(p)] for p in positions], dtype=np.int64)
            pred = (lp[row_idx, tok_new] - lp[row_idx, tok_old]).astype(np.float64)
            y = as_numpy(d["y"], dtype=np.float64)
            rho = float(spearmanr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
            r_val = float(pearsonr(pred, y)[0]) if np.std(pred) > 1e-12 else 0.0
            m = {"n": int(len(y)), "n_positions": len(uniq_pos), "rho": round(rho, 5), "r": round(r_val, 5)}

            ref = safe_load_pt(sealed_dir / "ref_probes.pt", expected_type=list, required_keys=("seq_ids", "positions", "base_log_probs"))
            rs, ref_hlms, ref_lps = [], [], []
            for item in ref:
                rlp, rhlm, _ = masked_position_eval(model, item["seq_ids"], item["positions"], mask_id=mask_id)
                ref_hlms.append(rhlm)
                ref_lps.append(rlp)
                b_aa = as_numpy(item["base_log_probs"])[:, active_toks]
                e_aa = rlp[:, active_toks]
                for i in range(len(item["positions"])):
                    rs.append(float(np.corrcoef(b_aa[i], e_aa[i])[0, 1]) if np.std(e_aa[i]) > 1e-8 else 0.0)
            mean_r = float(np.mean(rs))
            col = {"ref_mean_r": round(mean_r, 6), "ref_min_r": round(float(np.min(rs)), 6), "D_col": round(max(0.0, 1.0 - mean_r), 6)}

            if diag_path is not None:
                np.savez(
                    diag_path,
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

        rec = append_ledger(run_id, {
            "split": split,
            "weights_path": str(weights_rel),
            "weights_sha256": sha256_file(wpath),
            "metrics": m,
            "collateral": col,
            "l0_fraction": ec["l0_fraction"],
            "changed_params": ec["changed_params"],
        })
        return 200, {
            "seq": rec["seq"],
            "split": split,
            "budget_remaining": {
                "total": MAX_TOTAL_EVALS - rec["seq"],
                "tune": MAX_TUNE_EVALS - (n_tune + (1 if split == "tune" else 0)),
                "check": MAX_CHECK_EVALS - (n_check + (1 if split == "check" else 0)),
            },
            "metrics": m,
            "collateral": col,
            "edit_cost": ec,
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: dict):
        raw = json.dumps(obj, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "version": 2, "device": str(DEVICE), "domains": ["bio_esm2", "chem_roberta"]})
            return
        self._send(404, {"error": "NOT_FOUND"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/status":
            run_id = str(body.get("run_id", ""))
            rows = read_ledger(run_id)
            n_tune = sum(1 for r in rows if r["split"] == "tune")
            n_check = sum(1 for r in rows if r["split"] == "check")
            self._send(200, {"total_evals": len(rows), "budget_total": MAX_TOTAL_EVALS, "tune_used": n_tune, "tune_max": MAX_TUNE_EVALS, "check_used": n_check, "check_max": MAX_CHECK_EVALS})
            return
        if self.path == "/eval":
            try:
                code, res = handle_eval(body)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                code, res = 500, {"error": f"{type(exc).__name__}: {exc}"}
            self._send(code, res)
            return
        self._send(404, {"error": "NOT_FOUND"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"meter_daemon listening on 127.0.0.1:{PORT} (device={DEVICE})", flush=True)
    srv.serve_forever()
