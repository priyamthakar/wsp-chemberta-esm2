"""Backbone-only Weight-Space Programming runner for ChemBERTa-77M-MTR.

Leaves the frozen `engine.py` and `run_wsp.py` completely unchanged.
Locks `regression.out_proj.*`, `norm_mean`, and `norm_std` so the LLM editor MUST
improve the target prediction strictly by editing internal transformer/embedding/dense
weights (`roberta.*` and `regression.dense.*`), directly testing deep weight-space
programming and the accuracy-vs-preservation trade-off on the other 198 pretrained heads.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

import engine as eng
import run_wsp as rw
from model_core import RESULTS_DIR, editable_tensors

LOCKED_TENSORS = {
    "regression.out_proj.weight",
    "regression.out_proj.bias",
    "norm_mean",
    "norm_std",
}


class BackboneSession(rw.ChemWSPSession):
    def __init__(self, world: eng.ChemWorld, allow_reg_dense: bool = True):
        super().__init__(world, regime="feedback", decoy=False)
        self.locked = set(LOCKED_TENSORS)
        if not allow_reg_dense:
            self.locked.update({"regression.dense.weight", "regression.dense.bias"})

    def request(self, body: Any) -> dict[str, Any]:
        if isinstance(body, dict):
            op = body.get("op")
            if op == "combine_heads":
                raise ValueError(
                    "combine_heads is disabled in backbone_only mode because regression.out_proj/norm_* are locked. "
                    "Use `edit` on transformer tensors (roberta.embeddings.*, roberta.encoder.layer.*, or regression.dense.*)."
                )
            if op == "edit" and body.get("name") in self.locked:
                raise ValueError(
                    f"Tensor {body.get('name')!r} is LOCKED in backbone_only mode. "
                    "Edit internal transformer layers, SMILES word_embeddings, LayerNorms, or regression.dense instead."
                )
        out = super().request(body)
        if isinstance(body, dict) and body.get("op") == "inventory":
            out["locked_tensors"] = sorted(self.locked)
            out["editable_tensors_only"] = [t["name"] for t in out["tensors"] if t["name"] not in self.locked]
        return out


def backbone_system_prompt(world: eng.ChemWorld, allow_reg_dense: bool) -> str:
    th = world.target_head
    scope_desc = (
        "roberta.embeddings.*, roberta.encoder.layer.{0,1,2}.*, and regression.dense.*"
        if allow_reg_dense
        else "ONLY roberta.embeddings.* and roberta.encoder.layer.{0,1,2}.* (the RoBERTa transformer itself)"
    )
    return (
        "You are performing BACKBONE-ONLY Weight-Space Programming on a frozen pretrained chemistry transformer "
        "(DeepChem/ChemBERTa-77M-MTR, 3.5M parameters, 3-layer RoBERTa pretrained on 77M PubChem SMILES to predict "
        "199 RDKit descriptors).\n"
        f"Target endpoint: {world.spec['description']}\n"
        f"Target units: {world.spec['units']}.\n"
        f"The output projection (`regression.out_proj`, `norm_mean`, `norm_std`) is LOCKED. "
        f"You CANNOT use `combine_heads` or edit `regression.out_proj`. You MUST edit internal weights: {scope_desc}.\n"
        "Your goal: surgically edit internal transformer/embedding/dense weights to improve held-out prediction "
        "(higher Pearson r, higher Spearman rho, lower RMSE) on UNSEEN Bemis-Murcko drug scaffolds while keeping "
        "preservation of the other 198 pretrained RDKit heads as high as possible.\n"
        "Tip: you can inspect SMILES token embeddings (e.g., O=19, N=23, ==22, (=17, )=18, F=27, S=34), Layer-2 MLP "
        "neurons, attention output projections, LayerNorms, or `regression.dense` rows that feed into high-residual "
        "`reg_dense_units_top` from `residuals`.\n"
        "You cannot train the model or execute code. Gains must generalize to unseen scaffolds.\n"
        'Send ONLY one valid JSON object per reply: {"requests":[1..8 ops]} or {"answer":{"summary":"..."}}.'
    )


def run_backbone_session(
    world: eng.ChemWorld,
    route: str,
    label: str,
    effort: str | None = None,
    allow_reg_dense: bool = True,
    gpu_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    lock_ctx = gpu_lock if gpu_lock is not None else nullcontext()
    with lock_ctx:
        session = BackboneSession(world, allow_reg_dense=allow_reg_dense)
    card = rw.task_card(world, regime="feedback", decoy=False)
    card["scope"] = "backbone_only" if allow_reg_dense else "encoder_strict"
    card["locked_tensors"] = sorted(session.locked)
    card["operations"].pop("combine_heads", None)
    messages = [
        {"role": "system", "content": backbone_system_prompt(world, allow_reg_dense)},
        {"role": "user", "content": json.dumps(card, allow_nan=False)},
    ]
    record: dict[str, Any] = {
        "label": label,
        "task": world.task,
        "regime": "feedback",
        "scope": card["scope"],
        "decoy": False,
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
    for turn in range(rw.MAX_REPLIES):
        try:
            resp = rw.patient_query(route, messages, effort=effort)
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
            parsed = rw.parse_json_object(content)
        except Exception as err:
            record["reply_errors"] += 1
            messages.append({"role": "user", "content": json.dumps({"error": f"Invalid JSON ({err}). Send ONLY one JSON object."})})
            continue
        if "answer" in parsed and isinstance(parsed["answer"], dict):
            record["answer"] = parsed["answer"]
            break
        reqs = parsed.get("requests")
        if not isinstance(reqs, list) or not (1 <= len(reqs) <= rw.MAX_REQUESTS_PER_REPLY):
            record["reply_errors"] += 1
            messages.append({"role": "user", "content": json.dumps({"error": f'Send {{"requests":[1..{rw.MAX_REQUESTS_PER_REPLY} ops]}} or {{"answer":{{"summary":"..."}}}}.'})})
            continue
        if session.calls + len(reqs) > rw.MAX_REQUESTS:
            reqs = reqs[: max(0, rw.MAX_REQUESTS - session.calls)]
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
                    "requests": rw.MAX_REQUESTS - session.calls,
                    "replies": rw.MAX_REPLIES - turn - 1,
                    "edits": eng.MAX_EDITS - session.edits_used,
                    "check_evaluations": eng.MAX_CHECK_EVALS - session.check_evals,
                },
            }, allow_nan=False),
        })

    record["elapsed_seconds"] = round(time.time() - t0, 2)
    record["edit_log"] = session.flat_log()
    record["actions_count"] = len(session.actions)
    record["edits_used"] = session.edits_used
    record["check_evals_used"] = session.check_evals
    record["touches_encoder"] = eng.touches_encoder(record["edit_log"])
    sd_hash = eng.hashlib.sha256()
    with lock_ctx:
        state_dict = session.model.state_dict()
        for k in sorted(state_dict.keys()):
            sd_hash.update(k.encode())
            sd_hash.update(state_dict[k].detach().cpu().numpy().tobytes())
    record["submitted_weights_sha256"] = sd_hash.hexdigest()
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(eng.TASK_SPECS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--strict-encoder", action="store_true", help="Also lock regression.dense.* so ONLY roberta.* can be edited")
    ap.add_argument("--suffix", default="_counted_v1")
    args = ap.parse_args()

    world = eng.ChemWorld(args.task)
    slug = args.model.replace("/", "_").replace(".", "_").replace("-", "_")
    scope = "encoder_strict" if args.strict_encoder else "backbone_only"
    tag = f"{args.task}_{scope}_{slug}"
    if args.effort:
        tag += f"_{args.effort}"
    tag += args.suffix
    run_dir = RESULTS_DIR / f"run_{tag}"
    if run_dir.exists():
        raise SystemExit(f"Run dir already exists: {run_dir}")
    (run_dir / "sessions").mkdir(parents=True)

    meta = {
        "task": args.task,
        "regime": "feedback",
        "scope": scope,
        "model": args.model,
        "effort": args.effort,
        "decoy": False,
        "smoke": False,
        "counted": True,
        "sessions": args.sessions,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.workers < 1:
        raise SystemExit(f"--workers must be >= 1 (got {args.workers})")
    print(f"Starting {args.sessions} {scope} session(s) in {run_dir} ...")
    gpu_lock = threading.Lock()

    def worker(i: int) -> None:
        lbl = f"{tag}_s{i}"
        rec = run_backbone_session(
            world,
            args.model,
            lbl,
            effort=args.effort,
            allow_reg_dense=not args.strict_encoder,
            gpu_lock=gpu_lock,
        )
        out = run_dir / "sessions" / f"s{i}.json"
        out.write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf-8")
        print(f"  Finished s{i}: ops={rec['operations']}, edits={rec['edits_used']}, enc={rec['touches_encoder']}, time={rec['elapsed_seconds']}s")

    if args.workers <= 1 or args.sessions == 1:
        for i in range(1, args.sessions + 1):
            worker(i)
    else:
        with ThreadPoolExecutor(max_workers=min(args.workers, args.sessions)) as pool:
            list(pool.map(worker, range(1, args.sessions + 1)))
    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
