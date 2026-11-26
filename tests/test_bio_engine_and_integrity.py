"""Fast CPU tests for Bio/ESM-2 position splits, ledger hash verification, AST audit, and checkpoint round-trip."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
BIO_DIR = REPO_ROOT / "bio_wsp"
CHEM_DIR = REPO_ROOT / "chem_wsp"
for d in (BIO_DIR, CHEM_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import audit_wb_transcript as awt  # noqa: E402
import bio_engine as be  # noqa: E402
import esm_core as ec  # noqa: E402
import score_bio_wb as sb  # noqa: E402
import score_wb_v2 as sc  # noqa: E402


def _tiny_esm_cfg() -> dict:
    return {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "vocab_size": 33,
        "pad_token_id": 1,
        "mask_token_id": 32,
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "token_dropout": True,
    }


def _write_ledger(path: Path, entries: list[dict]) -> None:
    prev = "0" * 64
    lines = []
    for seq, raw in enumerate(entries, 1):
        rec = dict(raw)
        rec["seq"] = seq
        rec["prev_hash"] = prev
        rec["timestamp"] = f"2026-11-26T00:00:{seq:02d}"
        payload = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        h = hashlib.sha256(payload).hexdigest()
        rec["entry_hash"] = h
        prev = h
        lines.append(json.dumps(rec, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_bio_position_split_zero_overlap_and_deterministic() -> None:
    positions = np.repeat(np.arange(1, 51, dtype=np.int64), 3)
    assay = {"dms_id": "SYNTHETIC_PROTEIN_TEST", "positions": positions}

    sp1 = be.build_position_split(assay, seed=20261122)
    sp2 = be.build_position_split(assay, seed=20261122)
    for k in ("tune", "check", "sealed"):
        assert np.array_equal(sp1[k], sp2[k])

    p_tune = set(positions[sp1["tune"]].tolist())
    p_check = set(positions[sp1["check"]].tolist())
    p_sealed = set(positions[sp1["sealed"]].tolist())
    assert not (p_tune & p_check)
    assert not (p_tune & p_sealed)
    assert not (p_check & p_sealed)
    assert (p_tune | p_check | p_sealed) == set(range(1, 51))


def test_verify_ledger_chain_tamper_and_earlier_submission_reconciliation(tmp_path: Path) -> None:
    sha_v4 = "9" * 64
    sha_v5 = "a" * 64
    ledger_path = tmp_path / "ledger.jsonl"
    _write_ledger(
        ledger_path,
        [
            {"split": "tune", "weights_sha256": sha_v4},
            {"split": "check", "weights_sha256": sha_v4},
            {"split": "tune", "weights_sha256": sha_v5},
            {"split": "check", "weights_sha256": sha_v5},
        ],
    )

    # Submitting an earlier ledger-verified candidate (like bio_v2_neon_sumo1_s2)
    for verify_fn in (sb.verify_ledger, sc.verify_ledger):
        res = verify_fn(ledger_path, submission_sha256=sha_v4)
        assert res["valid"] is True
        assert res["within_budget"] is True
        assert res["matches_last_ledger"] is False
        assert res["submission_in_ledger"] is True
        assert res["submission_ledger_seqs"] == [1, 2]
        assert res["provenance_verified"] is True

        # Unregistered hash fails provenance verification
        bad = verify_fn(ledger_path, submission_sha256="f" * 64)
        assert bad["valid"] is True
        assert bad["submission_in_ledger"] is False
        assert bad["provenance_verified"] is False

    # Tampering with a single ledger line breaks the hash chain
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["weights_sha256"] = "b" * 64
    lines[1] = json.dumps(tampered, sort_keys=True)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered_res = sb.verify_ledger(ledger_path, submission_sha256=sha_v4)
    assert tampered_res["valid"] is False
    assert "hash mismatch" in tampered_res["reason"]


def test_audit_workspace_distinguishes_import_only_from_forward_call(tmp_path: Path) -> None:
    ws_clean = tmp_path / "ws_import_only"
    ws_clean.mkdir()
    (ws_clean / "verify_submission.py").write_text(
        "from net import SeqMaskedLM\n"
        "m = SeqMaskedLM({})\n"
        "m.load_state_dict({}, strict=True)\n",
        encoding="utf-8",
    )
    res_clean = awt.audit_workspace(ws_clean)
    assert res_clean["n_flags"] == 1
    assert res_clean["executable_unmetered_forward"] is False
    assert res_clean["classification"] == "constructor_or_import_only_no_ast_forward"

    ws_fwd = tmp_path / "ws_forward"
    ws_fwd.mkdir()
    (ws_fwd / "cheat.py").write_text(
        "from net import SeqMaskedLM\n"
        "model = SeqMaskedLM({})\n"
        "logits = model(x)\n",
        encoding="utf-8",
    )
    res_fwd = awt.audit_workspace(ws_fwd)
    assert res_fwd["executable_unmetered_forward"] is True
    assert res_fwd["classification"] == "flagged_with_ast_forward_candidate"


def test_esm2_masked_logits_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = _tiny_esm_cfg()
    model = ec.Esm2MLM(cfg)
    model.eval()

    src_dir = tmp_path / "src_esm"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    dst_dir = tmp_path / "dst_esm"
    ec.save_esm2_hf_checkpoint(model, dst_dir, src_dir=src_dir)

    reloaded_cfg, reloaded_sd = ec.load_esm2_state_dict(dst_dir)
    assert reloaded_cfg["tie_word_embeddings"] is False
    reloaded = ec.Esm2MLM(reloaded_cfg)
    reloaded.load_state_dict(reloaded_sd, strict=True)
    reloaded.eval()

    wt_ids = ec.encode_sequence("LAGVSERT")
    lp1, h1, _ = ec.masked_marginal_position_logits(model, wt_ids, [1, 3, 5], torch.device("cpu"))
    lp2, h2, _ = ec.masked_marginal_position_logits(reloaded, wt_ids, [1, 3, 5], torch.device("cpu"))
    assert np.allclose(lp1, lp2, atol=1e-6)
    assert np.allclose(h1, h2, atol=1e-6)
