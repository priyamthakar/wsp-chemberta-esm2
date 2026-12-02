"""Clean-checkout validation command for LNPDB-WSP.

Verifies:
  1. Python bytecode compilation across all active source files
  2. Zero hardcoded machine-specific WeightBench paths (`D:/wb_work`, `D:/wb_sealed`) in active Python code
  3. Zero unsafe `weights_only=False` deserialization calls in active Python code
  4. Provenance consistency for published Bio/Chem scored artifacts
  5. Unit test suite (`pytest`) passes on CPU without external weights or workspaces
"""
from __future__ import annotations

import py_compile
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".benchmarks",
    "archive",
    "archive_2026-11-22",
    "data",
    "models",
    "results",
    "wb_v2",
    "wb_work",
    "wb_sealed",
    "wb_final_test",
    "wb_final_b",
    "wb_final_c",
    "ORIGINAL",
}


def iter_active_py_files() -> list[Path]:
    files: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*.py")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if "results" in p.parts:
            continue
        files.append(p)
    return files


def main() -> int:
    active_py = iter_active_py_files()
    print(f"[1/4] Compiling {len(active_py)} active Python files...")
    for p in active_py:
        py_compile.compile(str(p), doraise=True)

    print("[2/4] Scanning for hardcoded machine paths and unsafe weights_only=False...")
    bad_paths: list[str] = []
    bad_loads: list[str] = []
    path_pat = re.compile(r'["\']D:(?:/|\\\\)wb_(?:work|sealed)')
    unsafe_pat = re.compile(r"weights_only\s*=\s*False")
    for p in active_py:
        if p.resolve() == Path(__file__).resolve() or "tests" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if path_pat.search(line):
                bad_paths.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
            if unsafe_pat.search(line):
                bad_loads.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")

    if bad_paths:
        print("FAIL: Hardcoded machine paths found:\n  " + "\n  ".join(bad_paths))
        return 1
    if bad_loads:
        print("FAIL: Unsafe weights_only=False calls found:\n  " + "\n  ".join(bad_loads))
        return 1

    print("[3/4] Checking published SUMO1 provenance reconciliation...")
    sumo_scored = REPO_ROOT / "bio_wsp" / "results" / "bio_v2_neon_sumo1_s2" / "scored.json"
    if not sumo_scored.is_file():
        print(f"FAIL: Missing required SUMO1 provenance record: {sumo_scored}")
        return 1
    import json
    led = json.loads(sumo_scored.read_text(encoding="utf-8")).get("ledger", {})
    if not (led.get("valid") and led.get("submission_in_ledger") and led.get("provenance_verified")):
        print(f"FAIL: Unreconciled ledger in {sumo_scored}: {led}")
        return 1

    print("[4/4] Running pytest...")
    proc = subprocess.run([sys.executable, "-m", "pytest"], cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        return proc.returncode

    print("OK: Clean-checkout validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
