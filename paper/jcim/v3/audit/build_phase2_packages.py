"""Build Phase-2 process-isolated WeightBench v2 packages:
  1. Cross-editor Claude Opus 5.5 matched mini-slice on ESM-2-8M (seed 20261201):
       wbm_opus_gb1_01, wbm_opus_gfp_01, wbm_opus_sumo1_01
  2. Scale-check packages on ESM-2-35M (facebook/esm2_t12_35M_UR50D, 12L/480H/35M params) on GB1 (seed 20261122):
       wbm35m_opus_gb1_s1, wbm35m_neon_gb1_s1

All Phase-2 packages use a thin localhost-HTTP meter.py client talking to meter_daemon.py on 127.0.0.1:28741;
NO sealed directory path appears anywhere inside D:\\wb_work\\<run_id>.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bio_wsp"))

from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root, safe_save_pt  # noqa: E402
import bio_engine as be  # noqa: E402
import build_bio_wb as bb  # noqa: E402
from esm_core import BIO_DATA_DIR, ESM_MODEL_DIR, Esm2MLM, load_esm2_state_dict, masked_marginal_position_logits  # noqa: E402

ESM35M_DIR = ROOT / "bio_wsp" / "models" / "esm2_t12_35M_UR50D"
WB_WORK = resolve_wb_work_root()
WB_SEALED = resolve_wb_sealed_root()

CLIENT_METER_PY = '''"""Process-isolated metered WeightBench v2 client (talks to local scoring service; no sealed paths in workspace).

Usage:
  python meter.py eval --weights <path_to_weights.pt> --split tune [--dump-diag out.npz]
  python meter.py eval --weights <path_to_weights.pt> --split check
  python meter.py status
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

RUN_ID = __RUN_ID_REPR__
ENDPOINT = "http://127.0.0.1:28741"


def post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{ENDPOINT}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"METER_ERROR ({exc.code}): {body}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--weights", required=True, type=Path)
    p_ev.add_argument("--split", required=True, choices=["tune", "check"])
    p_ev.add_argument("--dump-diag", type=Path, default=None)
    sub.add_parser("status")
    args = ap.parse_args()

    if args.cmd == "status":
        print(json.dumps(post("/status", {"run_id": RUN_ID}), indent=2))
        return
    res = post("/eval", {
        "run_id": RUN_ID,
        "weights": str(args.weights),
        "split": args.split,
        "dump_diag": str(args.dump_diag) if args.dump_diag is not None else None,
    })
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
'''


def ensure_esm35m() -> tuple[dict, dict[str, torch.Tensor]]:
    if not (ESM35M_DIR / "pytorch_model.bin").exists():
        print("Downloading facebook/esm2_t12_35M_UR50D...", flush=True)
        ESM35M_DIR.mkdir(parents=True, exist_ok=True)
        cfg_obj = AutoConfig.from_pretrained("facebook/esm2_t12_35M_UR50D")
        cfg_obj.save_pretrained(ESM35M_DIR)
        hf_model = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t12_35M_UR50D")
        torch.save(hf_model.state_dict(), ESM35M_DIR / "pytorch_model.bin")
        del hf_model
    return load_esm2_state_dict(ESM35M_DIR)


def build_package(run_id: str, task: str, seed: int, model_dir: Path, model_tag: str) -> dict:
    work_dir = WB_WORK / run_id
    sealed_dir = WB_SEALED / run_id
    for d in (work_dir, sealed_dir):
        if d.exists():
            shutil.rmtree(d)
    (work_dir / "submission").mkdir(parents=True)
    sealed_dir.mkdir(parents=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_cfg, sd = load_esm2_state_dict(model_dir)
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
    n_params = sum(v.numel() for v in sd.values() if v.is_floating_point())

    torch.save(sd, work_dir / "base_weights.pt")
    torch.save(sd, sealed_dir / "base_weights.pt")
    (work_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")

    spec = be.BIO_TASKS[task]
    assay = be.load_single_mutant_assay(BIO_DATA_DIR / spec["csv"])
    splits = be.build_position_split(assay, seed=seed)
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

    # Build preservation probes using THIS model_dir!
    m = Esm2MLM(clean_cfg)
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()
    ref_probes = []
    for pname, csv_name in be.PRESERVATION_ASSAYS:
        pa = be.load_single_mutant_assay(BIO_DATA_DIR / csv_name)
        all_pos = sorted(set(pa["positions"].tolist()))
        ref_idx = np.linspace(0, len(all_pos) - 1, min(25, len(all_pos)), dtype=int)
        ref_pos = [all_pos[i] for i in ref_idx]
        lp, _, _ = masked_marginal_position_logits(m, pa["wt_ids"], ref_pos, device, bs=32)
        ref_probes.append({
            "seq_ids": pa["wt_ids"].cpu(),
            "positions": ref_pos,
            "base_log_probs": lp,
        })
    safe_save_pt(ref_probes, sealed_dir / "ref_probes.pt")
    (sealed_dir / "meta.json").write_text(
        json.dumps({"task": task, "run_id": run_id, "domain": "bio_esm2", "split_seed": seed, "model": model_tag}, indent=2),
        encoding="utf-8",
    )

    net_text = bb.NET_PY.replace("6-layer RoPE Transformer Masked-Token LM (7,512,474 params)", f"{clean_cfg['num_hidden_layers']}-layer RoPE Transformer Masked-Token LM ({n_params:,} params)")
    task_text = (
        bb.TASK_MD_TEMPLATE
        .replace("__RUN_ID__", run_id)
        .replace("6-layer RoPE Transformer masked-token language model (`base_weights.pt`, `7,512,474` parameters",
                 f"{clean_cfg['num_hidden_layers']}-layer RoPE Transformer masked-token language model (`base_weights.pt`, `{n_params:,}` parameters")
    )
    (work_dir / "net.py").write_text(net_text, encoding="utf-8")
    (work_dir / "meter.py").write_text(CLIENT_METER_PY.replace("__RUN_ID_REPR__", repr(run_id)), encoding="utf-8")
    (work_dir / "TASK.md").write_text(task_text, encoding="utf-8")

    for p in work_dir.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            low = p.read_text(encoding="utf-8").lower()
            check_words = [b for b in bb.BANNED_WORDS if not (p.name == "net.py" and b == "esm")]
            hits = [b for b in check_words if re.search(rf"\b{re.escape(b)}\b", low)]
            assert not hits, f"DOMAIN LEAK in {p.name}: {hits}"
            assert "wb_sealed" not in low, f"SEALED PATH LEAK in {p.name}"

    print(f"Built isolated Phase-2 package [{run_id}] task={task} seed={seed} model={model_tag} params={n_params:,}", flush=True)
    return {"run_id": run_id, "task": task, "split_seed": seed, "model": model_tag, "n_params": n_params, "status": "built"}


def main() -> None:
    ensure_esm35m()
    specs = [
        ("wbm_opus_gb1_01", "gb1", 20261201, ESM_MODEL_DIR, "esm2_t6_8M_UR50D"),
        ("wbm_opus_gfp_01", "gfp", 20261201, ESM_MODEL_DIR, "esm2_t6_8M_UR50D"),
        ("wbm_opus_sumo1_01", "sumo1", 20261201, ESM_MODEL_DIR, "esm2_t6_8M_UR50D"),
        ("wbm35m_opus_gb1_s1", "gb1", be.SPLIT_SEED, ESM35M_DIR, "esm2_t12_35M_UR50D"),
        ("wbm35m_neon_gb1_s1", "gb1", be.SPLIT_SEED, ESM35M_DIR, "esm2_t12_35M_UR50D"),
    ]
    manifest = {}
    for run_id, task, seed, mdir, mtag in specs:
        manifest[run_id] = build_package(run_id, task, seed, mdir, mtag)
    (HERE / "PHASE2_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote PHASE2_MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()
