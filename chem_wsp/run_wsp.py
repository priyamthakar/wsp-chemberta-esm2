"""Weight-Space Programming (WSP) controller & scorer for DeepChem/ChemBERTa-77M-MTR.

Supports two distinct scientific WSP regimes on strict Bemis-Murcko scaffold splits:
  1. zeroshot : ZERO experimental labels! Pure physical-chemistry reasoning over the 199 pretrained
                RDKit descriptor heads + 3-layer RoBERTa weights + unlabeled probe SMILES.
                Supports `--decoy` (anonymizes head names to head_0..head_198 as semantic control).
  2. feedback : Whole-transformer WSP with tune-set residual diagnostics (functional groups, SMILES
                tokens, 199 MTR heads, 384 reg.dense units) and metered check evaluations (max 5).

Commands:
  run   --task <task> --regime <zeroshot|feedback> --model <route> [--effort <high|xhigh>]
        [--sessions 3] [--smoke] [--decoy] [--suffix _tag]
  score <run_dir> [--reloc-draws 50]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from rdkit import Chem, RDLogger

import engine as eng
from model_core import (
    MODEL_DIR,
    RESULTS_DIR,
    ExactChemBertaTokenizer,
    batched_predict,
    editable_tensors,
    load_base_model,
    save_hf_checkpoint,
)

RDLogger.DisableLog("rdApp.*")

ROUTER_HELPERS = Path.home() / ".claude" / "tools"
if str(ROUTER_HELPERS) not in sys.path:
    sys.path.insert(0, str(ROUTER_HELPERS))
try:
    import ninerouter as router
except ImportError:
    router = None  # Optional: only required when running live LLM gateway sessions

MAX_REQUESTS = 80
MAX_REPLIES = 24
MAX_REQUESTS_PER_REPLY = 8
MAX_SLICE_VALUES = 200
MAX_REPLY_TOKENS = 8000
TIMEOUT_SECONDS = 300

PROBE_SMILES_DEFAULT = [
    ("ethanol", "CCO"),
    ("benzoic_acid", "O=C(O)c1ccccc1"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("naphthalene", "c1ccc2ccccc2c1"),
    ("chlorobenzene", "Clc1ccccc1"),
    ("aniline", "Nc1ccccc1"),
    ("triethylamine", "CCN(CC)CC"),
    ("pyridine", "c1ccncc1"),
    ("phenol", "Oc1ccccc1"),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12"),
    ("diclofenac", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ("sulfanilamide", "Nc1ccc(S(N)(=O)=O)cc1"),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
]


def rounded(obj: Any, places: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, places) if np.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return round(v, places) if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): rounded(v, places) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(x, places) for x in obj]
    return obj


# ----- gateway call -----

def gateway_query(route: str, messages: list[dict[str, str]], effort: str | None = None) -> dict[str, Any]:
    if router is None:
        raise RuntimeError(
            f"ninerouter helper is not installed (expected under {ROUTER_HELPERS}); "
            "live LLM gateway calls require ninerouter."
        )
    body: dict[str, Any] = {
        "model": route,
        "messages": messages,
        "max_tokens": MAX_REPLY_TOKENS,
        "stream": False,
    }
    if effort:
        body["reasoning_effort"] = effort
    req = Request(
        router.URL,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": "Bearer " + router.key()},
    )
    try:
        with urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
    except HTTPError as err:
        raise RuntimeError(f"Gateway returned HTTP {err.code}") from None
    except (URLError, TimeoutError):
        raise RuntimeError("Gateway connection failed") from None
    meta = json.loads(raw)
    return {
        "id": meta.get("id"),
        "returned_model": meta.get("model"),
        "usage": meta.get("usage"),
        "content": router.reply_text(raw).strip(),
    }


def patient_query(route: str, messages: list[dict[str, str]], effort: str | None = None, attempts: int = 4, wait: int = 30) -> dict[str, Any]:
    for i in range(attempts):
        try:
            return gateway_query(route, messages, effort=effort)
        except (RuntimeError, ValueError, KeyError, TypeError) as err:
            if i + 1 == attempts:
                raise RuntimeError(f"Gateway failed {attempts} times: {err}") from None
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ----- prompts -----

def system_prompt(world: eng.ChemWorld, regime: str, decoy: bool) -> str:
    th = world.target_head
    if regime == "zeroshot":
        return (
            "You are performing zero-shot Weight-Space Programming on a frozen pretrained chemistry transformer "
            "(DeepChem/ChemBERTa-77M-MTR, 3.5M parameters, 3-layer RoBERTa pretrained on 77M PubChem SMILES to predict "
            "199 physicochemical RDKit descriptors).\n"
            f"Target endpoint: {world.spec['description']}\n"
            f"Target units: {world.spec['units']}.\n"
            f"The model's prediction is read from output head[{th}] = z[{th}] * norm_std[{th}] + norm_mean[{th}].\n"
            "You have ZERO experimental training labels. You cannot train the model or run arbitrary code. "
            "You can inspect the model's tensors, search its 199 pretrained descriptor heads, run unlabeled probe SMILES "
            "through the current model to verify physical-chemistry behavior (e.g., neutral vs. acidic vs. basic molecules), "
            "and directly edit weights via `combine_heads` (compiles a linear combination of pretrained heads directly into "
            f"regression.out_proj[{th}] + norm_mean/norm_std) or low-level `edit` on any of the 59 tensors.\n"
            "Success is evaluated on unseen Bemis-Murcko drug scaffolds by Pearson r, Spearman rho, and RMSE — while preserving "
            "the other 198 pretrained descriptor heads.\n"
            'A controller reads your message as ONE JSON object. To act, send {"requests":[<1 to 8 requests>]}. '
            'When finished, send {"answer":{"summary":<string, <=1200 chars>}}. Output ONLY one valid JSON object.'
        )
    return (
        "You are performing Weight-Space Programming on a frozen pretrained chemistry transformer "
        "(DeepChem/ChemBERTa-77M-MTR, 3.5M parameters, 3-layer RoBERTa pretrained on 77M PubChem SMILES to predict "
        "199 physicochemical RDKit descriptors).\n"
        f"Target endpoint: {world.spec['description']}\n"
        f"Target units: {world.spec['units']}.\n"
        f"The model's prediction is read from output head[{th}] = z[{th}] * norm_std[{th}] + norm_mean[{th}].\n"
        "Your goal: directly edit the weights (regression head AND/OR transformer encoder layers, embeddings, LayerNorms) "
        "to improve held-out prediction (higher Pearson r, higher Spearman rho, lower RMSE) on UNSEEN Bemis-Murcko drug scaffolds, "
        "while preserving the other 198 pretrained descriptor heads as much as possible.\n"
        "You cannot train the model or execute code. Gains must generalize to unseen scaffolds, so avoid overfitting tune/check rows.\n"
        'A controller reads your message as ONE JSON object. To act, send {"requests":[<1 to 8 requests>]}. '
        'When finished, send {"answer":{"summary":<string, <=1200 chars>}}. Output ONLY one valid JSON object.'
    )


def task_card(world: eng.ChemWorld, regime: str, decoy: bool) -> dict[str, Any]:
    th = world.target_head
    ops: dict[str, Any] = {
        "inventory": {"example": {"op": "inventory"}, "returns": "All 59 editable tensor names, shapes, norms, target_head, and working state."},
        "heads": {
            "example": {"op": "heads", "query": "COO"},
            "returns": "Search or list the 199 pretrained MTR heads (index, name, norm_mean, norm_std, r vs RDKit). Omit query or pass top=30.",
        },
        "tensor": {
            "example": {"op": "tensor", "name": "regression.out_proj.weight", "rows": [th, th + 1], "cols": [0, 40]},
            "returns": f"Slice of any tensor (2-D view; at most {MAX_SLICE_VALUES} values).",
        },
        "tensor_summary": {
            "example": {"op": "tensor_summary", "name": "roberta.encoder.layer.2.output.dense.weight", "by": "row", "stat": "l2", "top": 12},
            "returns": "Per-row or per-col norms/stats and top indices of any tensor.",
        },
        "probe_unlabeled": {
            "example": {"op": "probe_unlabeled", "smiles": ["CCO", "O=C(O)c1ccccc1", "CCN(CC)CC"], "show_heads": [th, 72, 122]},
            "returns": "Run up to 20 arbitrary SMILES (or omit `smiles` for 16 standard chemistry probes) through the current model and return raw predictions for target_head plus optional extra heads. NO experimental labels.",
        },
        "combine_heads": {
            "example": {"op": "combine_heads", "terms": [{"head": th, "coef": 1.0}, {"head": 122, "coef": -1.5}], "intercept": 0.0},
            "returns": f"Compiles raw_new = intercept + sum_k coef_k * raw_head[k] directly into exact tensor edits on regression.out_proj[{th}] + norm_mean/norm_std (uses 1 edit from budget; preserves all other 198 heads!).",
        },
        "edit": {
            "example": {"op": "edit", "name": "roberta.embeddings.word_embeddings.weight", "mode": "scale", "rows": [19, 20], "cols": [0, 384], "value": 0.95},
            "returns": "Direct bounded edit (mode: scale, add, set, zero) on any of the 59 tensors. rows/cols are [start, end) on 2-D view.",
        },
        "undo": {"example": {"op": "undo"}, "returns": "Revert the last edit action (still counts against edit budget)."},
        "reset": {"example": {"op": "reset"}, "returns": "Reset working weights to the original frozen ChemBERTa-77M-MTR checkpoint."},
    }
    if regime == "feedback":
        ops["evaluate"] = {
            "example": {"op": "evaluate", "rows": "tune"},
            "returns": "Metrics (r, rho, rmse, mae, r2, calibration_slope) + 198-head preservation on tune (unlimited) or check (max 5 evals).",
        }
        ops["residuals"] = {
            "example": {"op": "residuals", "top": 15},
            "returns": "On tune rows: residual (y - pred) breakdown by 12 chemical functional groups, top correlated pretrained MTR heads, top reg.dense hidden units, and top SMILES tokens.",
        }
        ops["rows"] = {
            "example": {"op": "rows", "order": "worst", "limit": 12},
            "returns": "Inspect up to 20 tune molecules (order: worst, best, or ids=[...]) with SMILES, label, prediction, and residual.",
        }
    return {
        "task": world.task,
        "regime": regime,
        "decoy_semantics": decoy,
        "target_head": th,
        "limits": {
            "requests": MAX_REQUESTS,
            "requests_per_reply": MAX_REQUESTS_PER_REPLY,
            "replies": MAX_REPLIES,
            "edits": eng.MAX_EDITS,
            "check_evaluations": eng.MAX_CHECK_EVALS if regime == "feedback" else 0,
        },
        "data_info": (
            "ZERO labeled rows visible. Evaluate your chemical hypotheses via probe_unlabeled and weight inspection."
            if regime == "zeroshot"
            else f"{len(world.tune.y)} tune molecules ({len(set(world.tune.scaffolds))} scaffolds, visible) and "
                 f"{len(world.check.y)} check molecules ({len(set(world.check.scaffolds))} scaffolds, max {eng.MAX_CHECK_EVALS} evals). "
                 f"Sealed test set has unseen Bemis-Murcko scaffolds."
        ),
        "start_here": {"op": "inventory"},
        "operations": ops,
        "answer_format": {"answer": {"summary": "what you edited, the physical-chemistry rationale, and expected OOD effect"}},
    }


class ChemWSPSession:
    def __init__(self, world: eng.ChemWorld, regime: str, decoy: bool = False):
        self.world = world
        self.regime = regime
        self.decoy = decoy
        self.tok = ExactChemBertaTokenizer(MODEL_DIR)
        self.model = load_base_model()
        # Each action in self.actions is a list of atomic tensor edit entries (so combine_heads undoes atomically)
        self.actions: list[list[dict[str, Any]]] = []
        self.calls = 0
        self.edits_used = 0
        self.check_evals = 0
        self.encoder_dirty = False
        self._tune_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # raw, z, h_reg

        # Precompute functional-group masks & token counts on tune rows (only used in feedback regime)
        self._fg_masks: dict[str, np.ndarray] = {}
        self._tok_counts: np.ndarray | None = None
        if regime == "feedback":
            mols = [Chem.MolFromSmiles(s) for s in world.tune.smiles]
            for fg_name, smarts in eng.FUNCTIONAL_GROUPS:
                pat = Chem.MolFromSmarts(smarts)
                self._fg_masks[fg_name] = np.array([bool(m and m.HasSubstructMatch(pat)) for m in mols], dtype=bool)
            # Token occurrence matrix for common SMILES chars (ids 15..60)
            ids_np = world.tune.input_ids.numpy()
            self._tok_ids = list(range(15, 61))
            self._tok_counts = np.column_stack([(ids_np == tid).sum(axis=1) for tid in self._tok_ids]).astype(np.float64)

        self.orig_metrics = {
            "tune": eng.compute_metrics(world.tune.base_raw[:, world.target_head], world.tune.y),
            "check": eng.compute_metrics(world.check.base_raw[:, world.target_head], world.check.y),
        }

    def flat_log(self) -> list[dict[str, Any]]:
        return [e for act in self.actions for e in act]

    def rebuild(self) -> None:
        log = self.flat_log()
        self.model = eng.replay(log)
        self.encoder_dirty = eng.touches_encoder(log)
        self._tune_cache = None

    def _run_split(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        split = self.world.tune if name == "tune" else self.world.check
        if name == "tune" and self._tune_cache is not None:
            return self._tune_cache
        raw, z, h_reg, _ = batched_predict(
            self.model,
            split.input_ids,
            split.attention_mask,
            cached_cls=None if self.encoder_dirty else split.base_cls,
        )
        if name == "tune":
            self._tune_cache = (raw, z, h_reg)
        return raw, z, h_reg

    def _head_label(self, h_idx: int) -> str:
        if self.decoy:
            return f"head_{h_idx}"
        return self.world.heads[h_idx]["name"]

    def _eval_summary(self, which: str) -> dict[str, Any]:
        split = self.world.tune if which == "tune" else self.world.check
        raw, _, _ = self._run_split(which)
        pred = raw[:, self.world.target_head]
        return {
            "edited": eng.compute_metrics(pred, split.y),
            "original_raw": self.orig_metrics[which],
            "preservation": eng.preservation_score(raw, split.base_raw, self.world.target_head),
        }

    def request(self, body: Any) -> dict[str, Any]:
        self.calls += 1
        if not isinstance(body, dict) or not isinstance(body.get("op"), str):
            raise ValueError('Each request must be a JSON object with an "op" string')
        op = body["op"]

        if op == "inventory":
            ts = editable_tensors(self.model)
            t_info = [
                {
                    "name": k,
                    "shape": list(eng.two_d(v).shape),
                    "l2": float(v.float().norm().item()),
                    "mean_abs": float(v.float().abs().mean().item()),
                }
                for k, v in ts.items()
            ]
            # Key SMILES token IDs for word_embeddings inspection
            key_toks = {t: self.tok.vocab[t] for t in ["c", "C", "(", ")", "O", "=", "N", "n", "F", "S", "s", "o", "P", "I", "B", "-", "#"] if t in self.tok.vocab}
            return rounded({
                "model": "DeepChem/ChemBERTa-77M-MTR (3-layer RoBERTa, H=384, 12 heads, FFN=464, 199 MTR outputs)",
                "target_head": self.world.target_head,
                "target_head_name": self._head_label(self.world.target_head),
                "total_tensors": len(t_info),
                "key_smiles_token_ids": key_toks,
                "tensors": t_info,
                "working_state": {
                    "actions_in_log": len(self.actions),
                    "edits_used": self.edits_used,
                    "edits_left": eng.MAX_EDITS - self.edits_used,
                    "encoder_edited": self.encoder_dirty,
                },
            })

        if op == "heads":
            q = str(body.get("query", "")).strip().lower()
            top = min(int(body.get("top", 40)), 199)
            rows = []
            for h in self.world.heads:
                nm = self._head_label(h["head"])
                if q and q not in nm.lower() and q != str(h["head"]):
                    continue
                rows.append({
                    "head": h["head"],
                    "name": nm,
                    "r_vs_rdkit": h["r"],
                    "norm_mean": float(self.model.norm_mean[h["head"]].item()),
                    "norm_std": float(self.model.norm_std[h["head"]].item()),
                })
            return rounded({"matched": len(rows), "heads": rows[:top]})

        if op == "tensor":
            ts = editable_tensors(self.model)
            name = body.get("name")
            if name not in ts:
                raise ValueError(f"Unknown tensor {name!r}")
            mat = eng.two_d(ts[name])
            shape = list(mat.shape)
            r0, r1 = body.get("rows", [0, min(shape[0], 10)])
            c0, c1 = body.get("cols", [0, min(shape[1], 20)])
            if not (0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]):
                raise ValueError(f"Slice out of bounds for shape {shape}")
            if (r1 - r0) * (c1 - c0) > MAX_SLICE_VALUES:
                raise ValueError(f"Slice exceeds {MAX_SLICE_VALUES} values")
            vals = mat[r0:r1, c0:c1].detach().cpu().numpy().tolist()
            return rounded({"name": name, "shape": shape, "rows": [r0, r1], "cols": [c0, c1], "values": vals})

        if op == "tensor_summary":
            ts = editable_tensors(self.model)
            name = body.get("name")
            if name not in ts:
                raise ValueError(f"Unknown tensor {name!r}")
            mat = eng.two_d(ts[name]).detach().cpu().float().numpy()
            by = body.get("by", "row")
            stat = body.get("stat", "l2")
            top = min(int(body.get("top", 15)), 40)
            axis = 1 if by == "row" else 0
            if stat == "l2":
                vals = np.linalg.norm(mat, axis=axis)
            elif stat == "mean_abs":
                vals = np.mean(np.abs(mat), axis=axis)
            elif stat == "max_abs":
                vals = np.max(np.abs(mat), axis=axis)
            elif stat == "mean":
                vals = np.mean(mat, axis=axis)
            else:
                raise ValueError("stat must be l2, mean_abs, max_abs, or mean")
            order = np.argsort(-np.abs(vals))[:top]
            top_items = [{"index": int(i), "value": float(vals[i])} for i in order]
            if name == "regression.out_proj.weight" and by == "row":
                for it in top_items:
                    it["head_name"] = self._head_label(it["index"])
            elif name == "roberta.embeddings.word_embeddings.weight" and by == "row":
                for it in top_items:
                    it["token"] = self.tok.id_to_tok.get(it["index"], "?")
            qs = np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist()
            return rounded({"name": name, "shape": list(mat.shape), "by": by, "stat": stat, "quantiles": qs, "top": top_items})

        if op == "probe_unlabeled":
            smis_in = body.get("smiles")
            if smis_in is None:
                labels = [n for n, _ in PROBE_SMILES_DEFAULT]
                smis = [s for _, s in PROBE_SMILES_DEFAULT]
            elif isinstance(smis_in, list) and 1 <= len(smis_in) <= 20 and all(isinstance(s, str) for s in smis_in):
                labels = [f"mol_{i}" for i in range(len(smis_in))]
                smis = smis_in
            else:
                raise ValueError("smiles must be a list of 1 to 20 SMILES strings (or omitted for 16 standard probes)")
            show_heads = body.get("show_heads", [self.world.target_head])
            if not isinstance(show_heads, list) or len(show_heads) > 8 or not all(isinstance(h, int) and 0 <= h < 199 for h in show_heads):
                raise ValueError("show_heads must be a list of up to 8 valid head indices (0..198)")
            ids, mask = self.tok.batch_encode(smis)
            raw, _, _, _ = batched_predict(self.model, ids, mask, cached_cls=None)
            out_rows = []
            for i, (lbl, s) in enumerate(zip(labels, smis)):
                entry = {"label": lbl, "smiles": s, "target_pred": float(raw[i, self.world.target_head])}
                if len(show_heads) > 1 or show_heads[0] != self.world.target_head:
                    entry["heads"] = {f"{h}:{self._head_label(h)}": float(raw[i, h]) for h in show_heads}
                out_rows.append(entry)
            return rounded({"probes": out_rows})

        if op == "combine_heads":
            if self.edits_used >= eng.MAX_EDITS:
                raise ValueError("Edit budget used")
            entries = eng.compile_combine_heads(
                self.model,
                self.world.target_head,
                body.get("terms"),
                float(body.get("intercept", 0.0)),
            )
            before = self._eval_summary("tune") if self.regime == "feedback" else None
            for e in entries:
                eng.apply_edit(self.model, e)
            self.actions.append(entries)
            self.edits_used += 1
            self._tune_cache = None
            res: dict[str, Any] = {
                "ok": True,
                "compiled_tensor_edits": len(entries),
                "edits_used": self.edits_used,
                "edits_left": eng.MAX_EDITS - self.edits_used,
            }
            if self.regime == "feedback":
                after = self._eval_summary("tune")
                res["tune_before"] = before
                res["tune_after"] = after
            return rounded(res)

        if op == "edit":
            if self.edits_used >= eng.MAX_EDITS:
                raise ValueError("Edit budget used")
            entry = eng.check_edit(self.model, body)
            before = self._eval_summary("tune") if self.regime == "feedback" else None
            eng.apply_edit(self.model, entry)
            self.actions.append([entry])
            self.edits_used += 1
            self.encoder_dirty = self.encoder_dirty or entry["name"].startswith("roberta.")
            self._tune_cache = None
            # Sanity finite check
            if self.regime == "feedback":
                after = self._eval_summary("tune")
                if not all(np.isfinite(list(after["edited"].values()))):
                    self.actions.pop()
                    self.rebuild()
                    raise ValueError("Edit caused non-finite predictions and was reverted")
                return rounded({
                    "ok": True,
                    "edits_used": self.edits_used,
                    "edits_left": eng.MAX_EDITS - self.edits_used,
                    "tune_before": before,
                    "tune_after": after,
                })
            # Zeroshot finite check on standard probes
            ids, mask = self.tok.batch_encode([s for _, s in PROBE_SMILES_DEFAULT[:4]])
            raw_p, _, _, _ = batched_predict(self.model, ids, mask, cached_cls=None)
            if not np.isfinite(raw_p[:, self.world.target_head]).all():
                self.actions.pop()
                self.rebuild()
                raise ValueError("Edit caused non-finite predictions and was reverted")
            return rounded({
                "ok": True,
                "edits_used": self.edits_used,
                "edits_left": eng.MAX_EDITS - self.edits_used,
            })

        if op == "undo":
            if not self.actions:
                raise ValueError("Nothing to undo")
            self.actions.pop()
            self.rebuild()
            out = {"ok": True, "actions_in_log": len(self.actions)}
            if self.regime == "feedback":
                out["tune"] = self._eval_summary("tune")
            return rounded(out)

        if op == "reset":
            self.actions.clear()
            self.rebuild()
            out = {"ok": True, "actions_in_log": 0}
            if self.regime == "feedback":
                out["tune"] = self._eval_summary("tune")
            return rounded(out)

        # Feedback-only operations
        if self.regime != "feedback":
            raise ValueError(f"Operation {op!r} is not available in zeroshot regime")

        if op == "evaluate":
            which = body.get("rows")
            if which not in ("tune", "check"):
                raise ValueError('evaluate needs {"op":"evaluate","rows":"tune" or "check"}')
            if which == "check":
                if self.check_evals >= eng.MAX_CHECK_EVALS:
                    raise ValueError(f"All {eng.MAX_CHECK_EVALS} check evaluations are used")
                self.check_evals += 1
            ev = self._eval_summary(which)
            return rounded({
                "rows": which,
                **ev,
                "actions_in_log": len(self.actions),
                "check_evaluations_left": eng.MAX_CHECK_EVALS - self.check_evals,
            })

        if op == "residuals":
            top = min(int(body.get("top", 15)), 30)
            raw, z, h_reg = self._run_split("tune")
            pred = raw[:, self.world.target_head]
            y = self.world.tune.y
            res = y - pred
            res_z = (res - res.mean()) / (res.std() + 1e-12)

            fg_rows = []
            for fg_name, mask in self._fg_masks.items():
                cnt = int(mask.sum())
                if cnt >= 5:
                    fg_rows.append({
                        "group": fg_name,
                        "count": cnt,
                        "mean_residual_y_minus_pred": float(res[mask].mean()),
                        "mae": float(np.abs(res[mask]).mean()),
                    })
            fg_rows.sort(key=lambda d: -abs(d["mean_residual_y_minus_pred"]) * np.sqrt(d["count"]))

            # Correlation with 199 MTR heads
            head_corrs = []
            for j in range(199):
                col = z[:, j]
                if col.std() > 1e-8:
                    c = float(np.mean(res_z * ((col - col.mean()) / col.std())))
                    head_corrs.append({"head": j, "name": self._head_label(j), "corr_with_residual": c})
            head_corrs.sort(key=lambda d: -abs(d["corr_with_residual"]))

            # Correlation with 384 reg.dense units
            w_out = self.model.regression.out_proj.weight[self.world.target_head].detach().cpu().numpy()
            unit_corrs = []
            for u in range(h_reg.shape[1]):
                col = h_reg[:, u]
                if col.std() > 1e-8:
                    c = float(np.mean(res_z * ((col - col.mean()) / col.std())))
                    unit_corrs.append({"unit": u, "corr_with_residual": c, "out_proj_weight": float(w_out[u])})
            unit_corrs.sort(key=lambda d: -abs(d["corr_with_residual"]))

            # Correlation with SMILES token counts
            tok_corrs = []
            assert self._tok_counts is not None
            for k, tid in enumerate(self._tok_ids):
                col = self._tok_counts[:, k]
                if col.std() > 1e-8:
                    c = float(np.mean(res_z * ((col - col.mean()) / col.std())))
                    tok_corrs.append({"token_id": tid, "token": self.tok.id_to_tok.get(tid, "?"), "corr_with_residual": c})
            tok_corrs.sort(key=lambda d: -abs(d["corr_with_residual"]))

            return rounded({
                "n_tune": int(len(y)),
                "mean_residual": float(res.mean()),
                "rmse": float(np.sqrt(np.mean(res ** 2))),
                "functional_groups": fg_rows,
                "mtr_heads_top": head_corrs[:top],
                "reg_dense_units_top": unit_corrs[:top],
                "smiles_tokens_top": tok_corrs[:top],
            })

        if op == "rows":
            raw, _, _ = self._run_split("tune")
            pred = raw[:, self.world.target_head]
            y = self.world.tune.y
            res = y - pred
            ids_req = body.get("ids")
            limit = min(int(body.get("limit", 12)), 20)
            if isinstance(ids_req, list):
                chosen = [int(i) for i in ids_req[:20] if 0 <= int(i) < len(y)]
            else:
                order = body.get("order", "worst")
                if order == "best":
                    chosen = np.argsort(np.abs(res))[:limit].tolist()
                else:
                    chosen = np.argsort(-np.abs(res))[:limit].tolist()
            out_rows = [
                {"id": int(i), "smiles": self.world.tune.smiles[i], "y": float(y[i]), "pred": float(pred[i]), "residual": float(res[i])}
                for i in chosen
            ]
            return rounded({"rows": out_rows})

        raise ValueError(f"Unknown op {op!r}")


# ----- JSON parser & session loop -----

def parse_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: locate first { ... last }
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        obj = json.loads(s[i : j + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Reply is not a valid JSON object")


def run_single_session(
    world: eng.ChemWorld,
    route: str,
    regime: str,
    label: str,
    effort: str | None = None,
    decoy: bool = False,
    gpu_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    lock_ctx = gpu_lock if gpu_lock is not None else nullcontext()
    with lock_ctx:
        session = ChemWSPSession(world, regime=regime, decoy=decoy)
    messages = [
        {"role": "system", "content": system_prompt(world, regime, decoy)},
        {"role": "user", "content": json.dumps(task_card(world, regime, decoy), allow_nan=False)},
    ]
    record: dict[str, Any] = {
        "label": label,
        "task": world.task,
        "regime": regime,
        "decoy": decoy,
        "requested_model": route,
        "reasoning_effort": effort,
        "responses": [],
        "answer": None,
        "operation_errors": 0,
        "reply_errors": 0,
        "operations": 0,
        "operation_counts": {},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    t0 = time.time()
    for turn in range(MAX_REPLIES):
        try:
            resp = patient_query(route, messages, effort=effort)
        except RuntimeError as err:
            record["fatal_error"] = str(err)
            break
        content = resp["content"]
        record["responses"].append({
            "turn": turn,
            "id": resp["id"],
            "returned_model": resp["returned_model"],
            "usage": resp["usage"],
            "content": content,
        })
        messages.append({"role": "assistant", "content": content})
        try:
            parsed = parse_json_object(content)
        except Exception as err:
            record["reply_errors"] += 1
            messages.append({"role": "user", "content": json.dumps({"error": f"Invalid JSON ({err}). Send ONLY one JSON object."})})
            continue

        if "answer" in parsed and isinstance(parsed["answer"], dict):
            record["answer"] = parsed["answer"]
            break

        reqs = parsed.get("requests")
        if not isinstance(reqs, list) or not (1 <= len(reqs) <= MAX_REQUESTS_PER_REPLY):
            record["reply_errors"] += 1
            messages.append({
                "role": "user",
                "content": json.dumps({"error": f'Send {{"requests":[1..{MAX_REQUESTS_PER_REPLY} ops]}} or {{"answer":{{"summary":"..."}}}}.'}),
            })
            continue

        if session.calls + len(reqs) > MAX_REQUESTS:
            reqs = reqs[: max(0, MAX_REQUESTS - session.calls)]
            if not reqs:
                messages.append({"role": "user", "content": json.dumps({"error": "Request budget exhausted. Send final answer now."})})
                continue

        results = []
        for req in reqs:
            op = req.get("op") if isinstance(req, dict) else None
            try:
                with lock_ctx:
                    out = session.request(req)
                record["operations"] += 1
                record["operation_counts"][str(op)] = record["operation_counts"].get(str(op), 0) + 1
                results.append({"op": op, "result": out})
            except Exception as err:
                record["operation_errors"] += 1
                results.append({"op": op, "error": str(err)})

        messages.append({
            "role": "user",
            "content": json.dumps({
                "results": results,
                "budget_left": {
                    "requests": MAX_REQUESTS - session.calls,
                    "replies": MAX_REPLIES - turn - 1,
                    "edits": eng.MAX_EDITS - session.edits_used,
                    "check_evaluations": (eng.MAX_CHECK_EVALS - session.check_evals) if regime == "feedback" else 0,
                },
            }, allow_nan=False),
        })

    record["elapsed_seconds"] = round(time.time() - t0, 2)
    record["edit_log"] = session.flat_log()
    record["actions_count"] = len(session.actions)
    record["edits_used"] = session.edits_used
    record["check_evals_used"] = session.check_evals
    record["touches_encoder"] = eng.touches_encoder(record["edit_log"])
    # Save exact state_dict checksum of submitted model for replay verification
    sd_hash = eng.hashlib.sha256()
    with lock_ctx:
        state_dict = session.model.state_dict()
        for k in sorted(state_dict.keys()):
            sd_hash.update(k.encode())
            sd_hash.update(state_dict[k].detach().cpu().numpy().tobytes())
    record["submitted_weights_sha256"] = sd_hash.hexdigest()
    return record


# ----- random relocation control -----

def relocation_seed(session_stem: str, base_seed: int = eng.BOOTSTRAP_SEED) -> int:
    """Derive a process-independent deterministic integer seed via SHA-256."""
    digest = hashlib.sha256(session_stem.encode("utf-8")).digest()
    return int(base_seed + (int.from_bytes(digest[:8], "big") % 10000))

def relocate_log(log: list[dict[str, Any]], rng: np.random.Generator) -> list[dict[str, Any]]:
    base = load_base_model(device="cpu")
    ts = editable_tensors(base)
    out = []
    for e in log:
        name = e["name"]
        shape = eng.two_d(ts[name]).shape
        rh = e["rows"][1] - e["rows"][0]
        cw = e["cols"][1] - e["cols"][0]
        ne = dict(e)
        if name == "regression.out_proj.weight" and rh == 1 and cw == shape[1] and isinstance(e.get("value"), list):
            # Permute the 384-d weight vector across columns inside the target head so relocation tests unit placement
            vals = list(e["value"])
            perm = rng.permutation(len(vals))
            ne["value"] = [vals[i] for i in perm]
        elif name in ("regression.out_proj.bias", "norm_mean", "norm_std"):
            # Keep scalar head bias/norm fixed when testing weight placement
            pass
        else:
            r0 = int(rng.integers(0, max(1, shape[0] - rh + 1))) if rh < shape[0] else 0
            c0 = int(rng.integers(0, max(1, shape[1] - cw + 1))) if cw < shape[1] else 0
            ne["rows"] = [r0, r0 + rh]
            ne["cols"] = [c0, c0 + cw]
        out.append(ne)
    return out


# ----- scoring & checkpoint export -----

def score_run(run_dir: Path, reloc_draws: int = 0) -> None:
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    world = eng.ChemWorld(meta["task"])
    sessions_dir = run_dir / "sessions"
    ckpts_dir = run_dir / "checkpoints"
    ckpts_dir.mkdir(exist_ok=True)

    scored_sessions: dict[str, Any] = {}
    for path in sorted(sessions_dir.glob("s*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        log = rec.get("edit_log", [])
        # Verify exact replay matches submitted_weights_sha256
        m_rep = eng.replay(log)
        h = eng.hashlib.sha256()
        for k in sorted(m_rep.state_dict().keys()):
            h.update(k.encode())
            h.update(m_rep.state_dict()[k].detach().cpu().numpy().tobytes())
        replay_ok = (h.hexdigest() == rec.get("submitted_weights_sha256"))
        assert replay_ok, f"Replay SHA256 mismatch on {path.name}!"

        ev = eng.evaluate_log(world, log, with_bootstrap=True)

        # Save native HF checkpoint + 40-row parity npz for independent HF reload check
        ckpt_out = ckpts_dir / path.stem
        save_hf_checkpoint(m_rep, ckpt_out)
        p_sealed, _ = eng.predict_split(m_rep, world.sealed, world.target_head, use_cache=not eng.touches_encoder(log))
        np.savez(
            ckpt_out / "parity_40.npz",
            smiles=np.array(world.sealed.smiles[:40], dtype=object),
            pred=p_sealed[:40],
            target_head=np.int64(world.target_head),
        )

        # Optional random relocation control (only when log non-empty and not purely norm_mean/std)
        reloc_summary = None
        if reloc_draws > 0 and log:
            reloc_seed = relocation_seed(path.stem, eng.BOOTSTRAP_SEED)
            rng = np.random.default_rng(reloc_seed)
            r_rel, rmse_rel = [], []
            for _ in range(reloc_draws):
                rl = relocate_log(log, rng)
                mr = eng.replay(rl)
                pr, _ = eng.predict_split(mr, world.sealed, world.target_head, use_cache=not eng.touches_encoder(rl))
                mm = eng.compute_metrics(pr, world.sealed.y)
                r_rel.append(mm["r"])
                rmse_rel.append(mm["rmse"])
            real_r = ev["sealed"]["edited"]["r"]
            reloc_summary = {
                "seed": reloc_seed,
                "draws": reloc_draws,
                "relocated_r_mean": float(np.mean(r_rel)),
                "relocated_r_p95": float(np.percentile(r_rel, 95)),
                "relocated_rmse_mean": float(np.mean(rmse_rel)),
                "beats_p95": bool(real_r > float(np.percentile(r_rel, 95))),
            }

        scored_sessions[path.stem] = {
            "label": rec["label"],
            "replay_exact": replay_ok,
            "actions_count": rec.get("actions_count", 0),
            "edits_used": rec.get("edits_used", 0),
            "operations": rec.get("operations", 0),
            "touches_encoder": rec.get("touches_encoder", False),
            "answer_summary": (rec.get("answer") or {}).get("summary"),
            "eval": ev,
            "relocation_control": reloc_summary,
        }
        ed = ev["sealed"]["edited"]
        orig = ev["sealed"]["original_sign_aligned"]
        b = ev["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
        pres = ev["sealed"]["preservation"]["mean_r_vs_base"]
        print(
            f"  [{path.stem}] replay={replay_ok} enc={rec.get('touches_encoder')} edits={rec.get('edits_used')} "
            f"sealed r={ed['r']:.4f} (orig {orig['r']:.4f}, dr={b['delta_r']['point']:+.4f} {rounded(b['delta_r']['ci95'], 4)}) "
            f"rho={ed['rho']:.4f} RMSE={ed['rmse']:.3f} (orig {orig['rmse']:.3f}) pres={pres:.4f} "
            f"PASS={ev['sealed_bootstrap_vs_sign_aligned']['improves_r_and_rmse']}"
        )

    out_path = run_dir / "scored.json"
    out_path.write_text(json.dumps({"meta": meta, "sessions": scored_sessions}, indent=2, allow_nan=False), encoding="utf-8")
    print("Wrote", out_path)


def cmd_run(args: argparse.Namespace) -> None:
    world = eng.ChemWorld(args.task)
    slug = args.model.replace("/", "_").replace(".", "_").replace("-", "_")
    tag = f"{args.task}_{args.regime}_{slug}"
    if args.effort:
        tag += f"_{args.effort}"
    if args.decoy:
        tag += "_decoy"
    if args.smoke:
        tag += "_smoke"
    if args.suffix:
        tag += args.suffix
    run_dir = RESULTS_DIR / f"run_{tag}"
    if run_dir.exists():
        raise SystemExit(f"Run dir already exists (refusing to overwrite): {run_dir}")
    (run_dir / "sessions").mkdir(parents=True)

    meta = {
        "task": args.task,
        "regime": args.regime,
        "model": args.model,
        "effort": args.effort,
        "decoy": bool(args.decoy),
        "smoke": bool(args.smoke),
        "counted": not bool(args.smoke),
        "sessions": 1 if args.smoke else args.sessions,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    n_sess = meta["sessions"]
    if args.workers < 1:
        raise SystemExit(f"--workers must be >= 1 (got {args.workers})")
    print(f"Starting {n_sess} session(s) in {run_dir} ...")
    # Serialize GPU forward calls via a lock if running >1 worker concurrently
    gpu_lock = threading.Lock()

    def worker(i: int) -> tuple[int, dict[str, Any]]:
        lbl = f"{tag}_s{i}"
        rec = run_single_session(
            world,
            args.model,
            args.regime,
            lbl,
            effort=args.effort,
            decoy=args.decoy,
            gpu_lock=gpu_lock,
        )
        out = run_dir / "sessions" / f"s{i}.json"
        out.write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf-8")
        print(f"  Finished s{i}: ops={rec['operations']}, edits={rec['edits_used']}, enc={rec['touches_encoder']}, time={rec['elapsed_seconds']}s")
        return i, rec

    if args.workers <= 1 or n_sess == 1:
        for i in range(1, n_sess + 1):
            worker(i)
    else:
        with ThreadPoolExecutor(max_workers=min(args.workers, n_sess)) as pool:
            list(pool.map(worker, range(1, n_sess + 1)))

    print(f"Run complete: {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--task", required=True, choices=sorted(eng.TASK_SPECS))
    p_run.add_argument("--regime", required=True, choices=["zeroshot", "feedback"])
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--effort", default=None)
    p_run.add_argument("--sessions", type=int, default=3)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--decoy", action="store_true")
    p_run.add_argument("--smoke", action="store_true")
    p_run.add_argument("--suffix", default="")

    p_score = sub.add_parser("score")
    p_score.add_argument("run_dir", type=Path)
    p_score.add_argument("--reloc-draws", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        score_run(args.run_dir, reloc_draws=args.reloc_draws)


if __name__ == "__main__":
    main()
