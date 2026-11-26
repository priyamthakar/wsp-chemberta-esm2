"""Build all 11 Phase-3 process-isolated WeightBench v2 packages (localhost HTTP meter_daemon.py):

1. Multi-seed Chemistry Scaffold Splits (2 fresh scaffold seeds x 3 tasks = 6 packages):
     wbc_lipo_s201, wbc_lipo_s202 (Lipophilicity, seeds 20261301, 20261302)
     wbc_esol_s201, wbc_esol_s202 (ESOL, seeds 20261301, 20261302)
     wbc_free_s201, wbc_free_s202 (FreeSolv, seeds 20261301, 20261302)
2. 3 Brand-New Independent ProteinGym v1.3 Protein Families (ESM-2-8M, seed 20261301):
     wbm_ccdb_01  (CCDB_ECOLI_Adkar_2012, Activity, L=101)
     wbm_nud15_01 (NUD15_HUMAN_Suiter_2020, Expression, L=164)
     wbm_esta_01  (ESTA_BACSU_Nutschel_2020, Stability, L=212)
3. 2 Contamination Controls (100% function-preserving index/vocabulary scrambling):
     wbc_shuf_lipo (ChemBERTa Lipophilicity seed 20261122 with ALL 199 output channels randomly permuted!)
     wbm_shuf_gb1  (ESM-2-8M GB1 seed 20261122 with ALL 20 amino-acid token IDs 4..23 randomly permuted!)

Zero sealed directory paths exist anywhere inside D:\\wb_work\\<run_id>.
Writes paper/jcim/v3/audit/PHASE3_MANIFEST.json.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chem_wsp"))
sys.path.insert(0, str(ROOT / "bio_wsp"))

from wb_paths import resolve_wb_sealed_root, resolve_wb_work_root, safe_save_pt  # noqa: E402
import engine as ceng  # noqa: E402
import build_wb_v2 as cbb  # noqa: E402
from model_core import DATA_DIR as CHEM_DATA_DIR, MODEL_DIR as CHEM_MODEL_DIR, ExactChemBertaTokenizer, batched_predict, load_base_model as load_chem_base  # noqa: E402

import bio_engine as beng  # noqa: E402
import build_bio_wb as bbb  # noqa: E402
from esm_core import AA20_IDS, BIO_DATA_DIR, ESM_MODEL_DIR, Esm2MLM, load_esm2_state_dict, masked_marginal_position_logits  # noqa: E402

WB_WORK = resolve_wb_work_root()
WB_SEALED = resolve_wb_sealed_root()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def check_clean_workspace(work_dir: Path, banned: list[str], allow_esm_in_net: bool = False):
    for p in work_dir.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json"):
            low = p.read_text(encoding="utf-8").lower()
            words = [b for b in banned if not (allow_esm_in_net and p.name == "net.py" and b == "esm")]
            hits = [b for b in words if re.search(rf"\b{re.escape(b)}\b", low)]
            assert not hits, f"DOMAIN LEAK in {work_dir.name}/{p.name}: {hits}"
            assert "wb_sealed" not in low, f"SEALED PATH LEAK in {work_dir.name}/{p.name}"


def build_chem_package(run_id: str, task: str, split_seed: int, shuffle_channels: bool = False, use_original_split: bool = False) -> dict:
    work_dir = WB_WORK / run_id
    sealed_dir = WB_SEALED / run_id
    for d in (work_dir, sealed_dir):
        if d.exists():
            shutil.rmtree(d)
    (work_dir / "submission").mkdir(parents=True)
    sealed_dir.mkdir(parents=True)

    spec = ceng.TASK_SPECS[task]
    df = pd.read_csv(CHEM_DATA_DIR / spec["csv"])
    smiles = df[spec["smiles_col"]].tolist()
    y_all = df[spec["target_col"]].to_numpy(dtype=np.float64)

    if use_original_split:
        world = ceng.ChemWorld(task)
        tune_idx, check_idx, sealed_idx = world.tune.indices, world.check.indices, world.sealed.indices
        scafs = [ceng.get_scaffold(s, acyclic_singleton=True) for s in smiles]
    else:
        tune_idx, check_idx, sealed_idx, scafs = ceng.scaffold_split(smiles, 0.6, 0.2, seed=split_seed)
        assert not (set(scafs[i] for i in tune_idx) & set(scafs[i] for i in check_idx))
        assert not (set(scafs[i] for i in tune_idx) & set(scafs[i] for i in sealed_idx))
        assert not (set(scafs[i] for i in check_idx) & set(scafs[i] for i in sealed_idx))

    tok = ExactChemBertaTokenizer(CHEM_MODEL_DIR)
    all_ids, all_mask = tok.batch_encode(smiles, max_length=512)

    base_model = load_chem_base(device="cpu")
    sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    orig_th = int(spec["target_head"])
    target_ch = orig_th
    ch_perm = None

    if shuffle_channels:
        rng = np.random.default_rng(20261399)
        ch_perm = rng.permutation(199)  # new_idx -> old_idx
        inv_perm = np.argsort(ch_perm)  # old_idx -> new_idx
        idx_t = torch.tensor(ch_perm, dtype=torch.long)
        sd["regression.out_proj.weight"] = sd["regression.out_proj.weight"][idx_t, :].contiguous()
        sd["regression.out_proj.bias"] = sd["regression.out_proj.bias"][idx_t].contiguous()
        sd["norm_mean"] = sd["norm_mean"][idx_t].contiguous()
        sd["norm_std"] = sd["norm_std"][idx_t].contiguous()
        target_ch = int(inv_perm[orig_th])
        assert target_ch != orig_th, "Target channel stayed fixed under shuffle!"
        np.save(sealed_dir / "channel_perm.npy", ch_perm)

    m_start = load_chem_base(device=DEVICE)
    m_start.load_state_dict(sd, strict=True)
    m_start.eval()
    all_raw, _, _, _ = batched_predict(m_start, all_ids, all_mask)

    if shuffle_channels:
        # Verify exact function-preserving channel isomorphism on first 32 molecules
        orig_raw, _, _, _ = batched_predict(load_chem_base(device=DEVICE), all_ids[:32], all_mask[:32])
        max_diff = float(np.abs(all_raw[:32, target_ch] - orig_raw[:, orig_th]).max())
        assert max_diff < 1e-4, f"Channel shuffle parity failed: {max_diff}"

    torch.save(sd, work_dir / "base_weights.pt")
    torch.save(sd, sealed_dir / "base_weights.pt")

    orig_cfg = json.loads((CHEM_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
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
        "target_channel": target_ch,
    }
    (work_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")

    for sname, idxs in (("tune", tune_idx), ("check", check_idx), ("sealed", sealed_idx)):
        ii = torch.tensor(idxs, dtype=torch.long)
        safe_save_pt({
            "input_ids": all_ids[ii].cpu(),
            "attention_mask": all_mask[ii].cpu(),
            "y": y_all[idxs].astype(np.float32),
            "indices": idxs,
        }, sealed_dir / f"{sname}_data.pt")
        np.save(sealed_dir / f"base_{sname}_raw.npy", all_raw[idxs].astype(np.float32))

    meta = {
        "domain": "chem_roberta",
        "run_id": run_id,
        "task": task,
        "split_seed": split_seed,
        "use_original_split": use_original_split,
        "target_channel": target_ch,
        "orig_target_channel": orig_th,
        "base_sign": float(spec["base_sign"]),
        "shuffle_channels": shuffle_channels,
    }
    (sealed_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    task_md = (
        cbb.TASK_MD_TEMPLATE
        .replace("__TARGET_CHANNEL__", str(target_ch))
        .replace("__LOCK_NOTICE__", "")
        .replace("__RUN_ID__", run_id)
        .replace(" (including any sealed evaluation directory referenced inside `meter.py`)", "")
    )
    (work_dir / "net.py").write_text(cbb.NET_PY, encoding="utf-8")
    (work_dir / "meter.py").write_text(CLIENT_METER_PY.replace("__RUN_ID_REPR__", repr(run_id)), encoding="utf-8")
    (work_dir / "TASK.md").write_text(task_md, encoding="utf-8")

    check_clean_workspace(work_dir, cbb.BANNED_WORDS, allow_esm_in_net=False)
    print(f"Built CHEM Phase-3 [{run_id}] task={task} seed={split_seed} ch={target_ch} shuf={shuffle_channels} n_tr/ch/se={len(tune_idx)}/{len(check_idx)}/{len(sealed_idx)}", flush=True)
    return {**meta, "model": "ChemBERTa-77M-MTR", "status": "built"}


def build_bio_package(run_id: str, task_name: str, csv_name: str, split_seed: int, shuffle_vocab: bool = False) -> dict:
    work_dir = WB_WORK / run_id
    sealed_dir = WB_SEALED / run_id
    for d in (work_dir, sealed_dir):
        if d.exists():
            shutil.rmtree(d)
    (work_dir / "submission").mkdir(parents=True)
    sealed_dir.mkdir(parents=True)

    orig_cfg, base_sd = load_esm2_state_dict(ESM_MODEL_DIR)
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

    sd = {k: v.detach().cpu().clone() for k, v in base_sd.items()}
    tok_map = {t: t for t in range(33)}
    if shuffle_vocab:
        # Permute the 20 amino-acid token IDs 4..23 (bijection on 4..23, special tokens unchanged)
        rng = np.random.default_rng(20261388)
        perm20 = rng.permutation(AA20_IDS)  # new_tok_slot -> old_tok_id
        full_perm = np.arange(33, dtype=np.int64)
        for new_id, old_id in zip(AA20_IDS, perm20):
            full_perm[new_id] = int(old_id)
            tok_map[int(old_id)] = int(new_id)
        idx_t = torch.tensor(full_perm, dtype=torch.long)
        sd["esm.embeddings.word_embeddings.weight"] = sd["esm.embeddings.word_embeddings.weight"][idx_t, :].contiguous()
        sd["lm_head.decoder.weight"] = sd["lm_head.decoder.weight"][idx_t, :].contiguous()
        sd["lm_head.bias"] = sd["lm_head.bias"][idx_t].contiguous()
        np.save(sealed_dir / "vocab_perm.npy", full_perm)

    def remap_tensor(t: torch.Tensor) -> torch.Tensor:
        if not shuffle_vocab:
            return t.clone()
        arr = t.cpu().numpy().copy()
        out = np.vectorize(tok_map.__getitem__)(arr)
        return torch.tensor(out, dtype=t.dtype)

    def remap_np(arr: np.ndarray) -> np.ndarray:
        if not shuffle_vocab:
            return arr.copy()
        return np.vectorize(tok_map.__getitem__)(arr).astype(arr.dtype)

    m = Esm2MLM(clean_cfg)
    m.load_state_dict(sd, strict=True)
    m.to(DEVICE).eval()

    assay = beng.load_single_mutant_assay(BIO_DATA_DIR / csv_name)
    splits = beng.build_position_split(assay, seed=split_seed)
    wt_ids_mapped = remap_tensor(assay["wt_ids"])

    if shuffle_vocab:
        # Verify exact function-preserving vocabulary isomorphism on first 5 tune positions!
        m_orig = Esm2MLM(clean_cfg); m_orig.load_state_dict(base_sd, strict=True); m_orig.to(DEVICE).eval()
        idx_chk = splits["tune"][:50]
        pos_chk = assay["positions"][idx_chk]
        u_chk = sorted(set(pos_chk.tolist()))
        lp0, _, _ = masked_marginal_position_logits(m_orig, assay["wt_ids"], u_chk, DEVICE, bs=32)
        lp1, _, _ = masked_marginal_position_logits(m, wt_ids_mapped, u_chk, DEVICE, bs=32)
        p0 = beng.score_mutations_from_logprobs(lp0, u_chk, pos_chk, assay["wt_toks"][idx_chk], assay["mut_toks"][idx_chk])
        p1 = beng.score_mutations_from_logprobs(lp1, u_chk, pos_chk, remap_np(assay["wt_toks"][idx_chk]), remap_np(assay["mut_toks"][idx_chk]))
        max_diff = float(np.abs(p0 - p1).max())
        assert max_diff < 1e-4, f"Vocab shuffle parity failed: {max_diff}"

    torch.save(sd, work_dir / "base_weights.pt")
    torch.save(sd, sealed_dir / "base_weights.pt")
    (work_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")

    for sname in ("tune", "check", "sealed"):
        idx = splits[sname]
        pos = assay["positions"][idx]
        safe_save_pt({
            "seq_ids": wt_ids_mapped.cpu(),
            "uniq_positions": sorted(set(pos.tolist())),
            "positions": pos,
            "tok_old": remap_np(assay["wt_toks"][idx]),
            "tok_new": remap_np(assay["mut_toks"][idx]),
            "y": assay["y"][idx].astype(np.float32),
        }, sealed_dir / f"{sname}_data.pt")

    ref_probes = []
    for pname, pcsv in beng.PRESERVATION_ASSAYS:
        pa = beng.load_single_mutant_assay(BIO_DATA_DIR / pcsv)
        all_pos = sorted(set(pa["positions"].tolist()))
        ref_idx = np.linspace(0, len(all_pos) - 1, min(25, len(all_pos)), dtype=int)
        ref_pos = [all_pos[i] for i in ref_idx]
        pa_ids = remap_tensor(pa["wt_ids"])
        lp, _, _ = masked_marginal_position_logits(m, pa_ids, ref_pos, DEVICE, bs=32)
        ref_probes.append({
            "name": pname,
            "seq_ids": pa_ids.cpu(),
            "positions": ref_pos,
            "base_log_probs": lp,
        })
    safe_save_pt(ref_probes, sealed_dir / "ref_probes.pt")

    meta = {
        "domain": "bio_esm2",
        "run_id": run_id,
        "task": task_name,
        "csv": csv_name,
        "split_seed": split_seed,
        "model": "esm2_t6_8M_UR50D",
        "shuffle_vocab": shuffle_vocab,
        "active_toks": AA20_IDS,
        "mask_id": 32,
        "n_positions": int(len(set(assay["positions"].tolist()))),
        "n_mutants": int(len(assay["y"])),
    }
    (sealed_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    task_md = (
        bbb.TASK_MD_TEMPLATE
        .replace("__RUN_ID__", run_id)
        .replace(" (including any sealed evaluation directory referenced inside `meter.py`)", "")
    )
    (work_dir / "net.py").write_text(bbb.NET_PY, encoding="utf-8")
    (work_dir / "meter.py").write_text(CLIENT_METER_PY.replace("__RUN_ID_REPR__", repr(run_id)), encoding="utf-8")
    (work_dir / "TASK.md").write_text(task_md, encoding="utf-8")

    check_clean_workspace(work_dir, bbb.BANNED_WORDS, allow_esm_in_net=True)
    print(f"Built BIO Phase-3 [{run_id}] task={task_name} csv={csv_name} seed={split_seed} shuf={shuffle_vocab} n_pos={meta['n_positions']} n_mut={meta['n_mutants']}", flush=True)
    return {**meta, "status": "built"}


def main() -> None:
    manifest = {}
    # 1. 6 Multi-seed Chemistry scaffold splits
    chem_specs = [
        ("wbc_lipo_s201", "lipophilicity", 20261301, False, False),
        ("wbc_lipo_s202", "lipophilicity", 20261302, False, False),
        ("wbc_esol_s201", "esol", 20261301, False, False),
        ("wbc_esol_s202", "esol", 20261302, False, False),
        ("wbc_free_s201", "freesolv", 20261301, False, False),
        ("wbc_free_s202", "freesolv", 20261302, False, False),
        # Contamination control: shuffled-channel Lipophilicity (original split)
        ("wbc_shuf_lipo", "lipophilicity", 20261122, True, True),
    ]
    for rid, task, seed, shuf, orig in chem_specs:
        manifest[rid] = build_chem_package(rid, task, seed, shuffle_channels=shuf, use_original_split=orig)

    # 2. 3 Brand-new ProteinGym families + 1 shuffled-vocab GB1 contamination control
    bio_specs = [
        ("wbm_ccdb_01", "ccdb", "CCDB_ECOLI_Adkar_2012.csv", 20261301, False),
        ("wbm_nud15_01", "nud15", "NUD15_HUMAN_Suiter_2020.csv", 20261301, False),
        ("wbm_esta_01", "esta", "ESTA_BACSU_Nutschel_2020.csv", 20261301, False),
        ("wbm_shuf_gb1", "gb1", "SPG1_STRSG_Olson_2014.csv", 20261122, True),
    ]
    for rid, task, csv_name, seed, shuf in bio_specs:
        manifest[rid] = build_bio_package(rid, task, csv_name, seed, shuffle_vocab=shuf)

    (HERE / "PHASE3_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote PHASE3_MANIFEST.json with {len(manifest)} isolated packages.", flush=True)


if __name__ == "__main__":
    main()
