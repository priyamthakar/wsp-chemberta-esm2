"""Tests for portable path resolution, weights_only=True serialization safety, and repo static guards."""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import wb_paths as wp  # noqa: E402


class _MaliciousPayload:
    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_path_resolution_precedence_and_missing_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WB_WORK_ROOT", raising=False)
    monkeypatch.delenv("WB_SEALED_ROOT", raising=False)

    # Repo-relative default when neither CLI nor env is provided
    assert wp.resolve_wb_work_root() == wp.REPO_ROOT / "wb_work"
    assert wp.resolve_wb_sealed_root() == wp.REPO_ROOT / "wb_sealed"

    # Env var overrides default
    env_work = tmp_path / "env_work"
    env_sealed = tmp_path / "env_sealed"
    monkeypatch.setenv("WB_WORK_ROOT", str(env_work))
    monkeypatch.setenv("WB_SEALED_ROOT", str(env_sealed))
    assert wp.resolve_wb_work_root() == env_work
    assert wp.resolve_wb_sealed_root() == env_sealed

    # Explicit CLI overrides env var
    cli_work = tmp_path / "cli_work"
    cli_sealed = tmp_path / "cli_sealed"
    assert wp.resolve_wb_work_root(cli_work) == cli_work
    assert wp.resolve_wb_sealed_root(cli_sealed) == cli_sealed

    # Clear actionable error when required path is missing
    with pytest.raises(FileNotFoundError, match="WB_WORK_ROOT"):
        wp.require_path(tmp_path / "does_not_exist", "work dir", hint="set WB_WORK_ROOT")


def test_safe_save_and_load_pt_roundtrip_and_rejects_pickle_exploit(tmp_path: Path) -> None:
    # 1. Round-trip numpy arrays + tensors + Python primitives strictly with weights_only=True
    split_payload = {
        "seq_ids": torch.tensor([0, 4, 5, 2], dtype=torch.long),
        "uniq_positions": [1, 2],
        "positions": np.array([1, 2], dtype=np.int64),
        "tok_old": np.array([4, 5], dtype=np.int64),
        "tok_new": np.array([6, 7], dtype=np.int64),
        "y": np.array([0.25, -0.5], dtype=np.float32),
    }
    split_path = tmp_path / "tune_data.pt"
    wp.safe_save_pt(split_payload, split_path)

    loaded = wp.safe_load_pt(split_path, expected_type=dict, required_keys=("seq_ids", "positions", "y"))
    assert isinstance(loaded["positions"], torch.Tensor)
    assert np.array_equal(wp.as_numpy(loaded["positions"], dtype=np.int64), np.array([1, 2], dtype=np.int64))
    assert np.allclose(wp.as_numpy(loaded["y"], dtype=np.float64), np.array([0.25, -0.5]))

    # 2. Missing required key raises ValueError
    with pytest.raises(ValueError, match="Missing required keys"):
        wp.safe_load_pt(split_path, expected_type=dict, required_keys=("nonexistent_key",))

    # 3. Malicious pickle payload must be rejected under weights_only=True
    tampered = tmp_path / "tampered.pt"
    with tampered.open("wb") as f:
        pickle.dump({"exploit": _MaliciousPayload()}, f, protocol=2)
    with pytest.raises(Exception):
        wp.safe_load_pt(tampered, expected_type=dict)


def test_resolve_edited_weights_prefers_work_root_then_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_fb = tmp_path / "fallback.bin"
    fake_fb.write_bytes(b"fb")
    monkeypatch.setitem(wp.RESULT_CHECKPOINT_FALLBACKS, "wb_test_run", fake_fb)

    # Without work_root submission, falls back to preserved result checkpoint
    assert wp.resolve_edited_weights("wb_test_run", work_root=tmp_path / "empty_work") == fake_fb

    # When work_root submission exists, prefers work_root
    sub = tmp_path / "work" / "wb_test_run" / "submission" / "edited_weights.pt"
    sub.parent.mkdir(parents=True)
    sub.write_bytes(b"sub")
    assert wp.resolve_edited_weights("wb_test_run", work_root=tmp_path / "work") == sub


def test_no_hardcoded_wb_paths_or_unsafe_weights_only_in_active_source() -> None:
    skip = {
        ".git", "__pycache__", ".pytest_cache", "archive", "archive_2026-11-22",
        "data", "models", "results", "wb_v2", "wb_work", "wb_sealed",
        "wb_final_test", "wb_final_b", "wb_final_c", "ORIGINAL", "tests", "scripts",
    }
    path_pat = re.compile(r'["\']D:(?:/|\\\\)wb_(?:work|sealed)')
    unsafe_pat = re.compile(r"weights_only\s*=\s*False")
    bad_paths = []
    bad_loads = []
    for p in sorted(REPO_ROOT.rglob("*.py")):
        if any(part in skip for part in p.parts) or "results" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if path_pat.search(line):
                bad_paths.append(f"{p.relative_to(REPO_ROOT)}:{lineno}")
            if unsafe_pat.search(line):
                bad_loads.append(f"{p.relative_to(REPO_ROOT)}:{lineno}")
    assert not bad_paths, f"Hardcoded machine paths remain: {bad_paths}"
    assert not bad_loads, f"Unsafe weights_only=False calls remain: {bad_loads}"


def test_sumo1_s2_scored_provenance_reconciled() -> None:
    scored = REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_sumo1_s2" / "scored.json"
    if not scored.exists():
        pytest.skip("Historical result file not present in minimal checkout")
    data = json.loads(scored.read_text(encoding="utf-8"))
    led = data["ledger"]
    assert led["valid"] is True
    assert led["within_budget"] is True
    assert led["submission_in_ledger"] is True
    assert led["submission_ledger_seqs"] == [11, 12]
    assert led["provenance_verified"] is True
