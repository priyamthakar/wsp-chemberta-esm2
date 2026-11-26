"""Shared path resolution and safe weights-only serialization helpers for LNPDB-WSP.

Resolves WeightBench workspace (`work_root`) and sealed evaluation (`sealed_root`)
directories from:
  1. Explicit CLI argument (`--work-root` / `--sealed-root`)
  2. Environment variable (`WB_WORK_ROOT` / `WB_SEALED_ROOT`)
  3. Repository-relative default (`<repo_root>/wb_work` / `<repo_root>/wb_sealed`)

Provides safe `.pt` save/load helpers that store pure `torch.Tensor` and Python
primitive structures and always deserialize with `torch.load(..., weights_only=True)`.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent

RESULT_CHECKPOINT_FALLBACKS: dict[str, Path] = {
    # Phase-1 ChemBERTa retained runs
    "wb_t1_b": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_t1" / "checkpoint" / "pytorch_model.bin",
    "wb_c1_s2": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c1_s2" / "checkpoint" / "pytorch_model.bin",
    "wb_c1_s3": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c1_s3" / "checkpoint" / "pytorch_model.bin",
    "wb_t2_b": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_t2" / "checkpoint" / "pytorch_model.bin",
    "wb_c2_s2": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c2_s2" / "checkpoint" / "pytorch_model.bin",
    "wb_c2_s3": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c2_s3" / "checkpoint" / "pytorch_model.bin",
    "wb_t3_b": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_t3" / "checkpoint" / "pytorch_model.bin",
    "wb_c3_s2": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c3_s2" / "checkpoint" / "pytorch_model.bin",
    "wb_c3_s3": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_c3_s3" / "checkpoint" / "pytorch_model.bin",
    "wb_t4_b": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_t4" / "checkpoint" / "pytorch_model.bin",
    "wb_p2_s1": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_p2_s1" / "checkpoint" / "pytorch_model.bin",
    "wb_p3_s1": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_p3_s1" / "checkpoint" / "pytorch_model.bin",
    "wb_syn_s1": REPO_ROOT / "chem_wsp" / "results" / "wb_v2_neon_syn_s1" / "checkpoint" / "pytorch_model.bin",
    # Phase-1 Bio ESM-2 retained runs
    "wb_b1_s1": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_gb1_s1" / "checkpoint" / "pytorch_model.bin",
    "wb_b1_s2": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_gb1_s2" / "checkpoint" / "pytorch_model.bin",
    "wb_b2_s1": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_sumo1_s1" / "checkpoint" / "pytorch_model.bin",
    "wb_b2_s2": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_sumo1_s2" / "checkpoint" / "pytorch_model.bin",
    "wb_b3_s1": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_gfp_s1" / "checkpoint" / "pytorch_model.bin",
    "wb_b3_s2": REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_gfp_s2" / "checkpoint" / "pytorch_model.bin",
}


def resolve_edited_weights(run_id: str, work_root: Path | str | None = None) -> Path:
    """Locate `edited_weights.pt` in `work_root/<run_id>/submission/` or fall back to preserved result checkpoints."""
    root = resolve_wb_work_root(work_root)
    primary = root / run_id / "submission" / "edited_weights.pt"
    if primary.exists():
        return primary
    fallback = RESULT_CHECKPOINT_FALLBACKS.get(run_id)
    if fallback is not None and fallback.exists():
        return fallback
    return require_path(
        primary,
        f"edited weights for {run_id}",
        hint="pass --work-root or set WB_WORK_ROOT (or provide saved checkpoints under chem_wsp/results or bio_wsp/results)",
    )


def resolve_wb_work_root(cli_path: Path | str | None = None) -> Path:
    """Resolve the WeightBench workspace root without machine-specific paths."""
    if cli_path is not None:
        return Path(cli_path).expanduser()
    env = os.environ.get("WB_WORK_ROOT")
    if env:
        return Path(env).expanduser()
    return REPO_ROOT / "wb_work"


def resolve_wb_sealed_root(cli_path: Path | str | None = None) -> Path:
    """Resolve the WeightBench sealed directory root without machine-specific paths."""
    if cli_path is not None:
        return Path(cli_path).expanduser()
    env = os.environ.get("WB_SEALED_ROOT")
    if env:
        return Path(env).expanduser()
    return REPO_ROOT / "wb_sealed"


def require_path(path: Path, label: str, hint: str | None = None) -> Path:
    """Verify `path` exists or raise a clear, actionable FileNotFoundError."""
    p = Path(path)
    if not p.exists():
        msg = f"Missing {label}: {p}"
        if hint:
            msg += f" ({hint})"
        raise FileNotFoundError(msg)
    return p


def to_safe_pt(obj: Any) -> Any:
    """Convert nested structures containing numpy arrays/scalars to pure Tensor/primitive objects."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(obj))
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_safe_pt(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_safe_pt(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_safe_pt(v) for v in obj)
    return obj


def safe_save_pt(obj: Any, path: Path | str) -> None:
    """Save `obj` as a weights_only=True compatible `.pt` archive (tensors + Python primitives only)."""
    torch.save(to_safe_pt(obj), path)


def safe_load_pt(
    path: Path | str,
    *,
    expected_type: type | tuple[type, ...] = dict,
    required_keys: Iterable[str] = (),
) -> Any:
    """Load a `.pt` file strictly with `weights_only=True` and validate its top-level structure."""
    p = require_path(Path(path), "PyTorch artifact")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(obj, expected_type):
        raise ValueError(f"Unexpected payload type in {p}: expected {expected_type}, got {type(obj).__name__}")
    req = tuple(required_keys)
    if req:
        if isinstance(obj, dict):
            missing = [k for k in req if k not in obj]
            if missing:
                raise ValueError(f"Missing required keys {missing} in {p}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if not isinstance(item, dict):
                    raise ValueError(f"Expected dict at index {idx} in {p}, got {type(item).__name__}")
                missing = [k for k in req if k not in item]
                if missing:
                    raise ValueError(f"Missing required keys {missing} at index {idx} in {p}")
    return obj


def as_numpy(val: Any, dtype: Any = None) -> np.ndarray:
    """Convert a Tensor, ndarray, or sequence into a numpy array."""
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    return arr.astype(dtype, copy=False) if dtype is not None else arr
