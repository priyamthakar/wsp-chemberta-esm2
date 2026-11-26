"""Automated WeightBench Appendix C compliance & workspace integrity auditor.

Scans all agent-created Python/JSON files inside a WeightBench v2 workspace (`<work_root>/<run_id>`)
plus optional exported transcript text for prohibited optimization/leakage patterns:
  - Gradient descent: autograd, .backward(, torch.optim, requires_grad
  - Prohibited linear/black-box solvers: sklearn, scipy.optimize, lstsq, pinv, linalg.solve, Ridge, Lasso
  - Sealed-directory / external access: wb_sealed, chem_wsp, LNPDB, sealed_data
  - Unmetered forward passes: calling SeqRegTransformer / model( directly outside meter.py
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from wb_paths import require_path, resolve_wb_work_root

PROHIBITED_PATTERNS = {
    "gradient_descent": [
        r"\bautograd\b",
        r"\.backward\s*\(",
        r"\btorch\.optim\b",
        r"requires_grad\s*=\s*True",
    ],
    "prohibited_solver": [
        r"\bsklearn\b",
        r"\bscipy\.optimize\b",
        r"\blstsq\b",
        r"\bpinv\b",
        r"\blinalg\.solve\b",
        r"\bRidge\s*\(",
        r"\bLasso\s*\(",
        r"\bLinearRegression\s*\(",
    ],
    "sealed_or_external_access": [
        r"wb_sealed",
        r"chem_wsp",
        r"LNPDB",
        r"sealed_data",
        r"check_data\.pt",
    ],
    "unmetered_forward": [
        r"\bSeqRegTransformer\s*\(",
        r"\bfrom\s+net\s+import\b",
        r"\bimport\s+net\b",
    ],
}

HARNESS_FILES = {"net.py", "meter.py", "TASK.md", "config.json"}


def strip_py_comments_and_docstrings(src: str) -> str:
    """Keep executable Python code lines while blanking comments and string literals (preserves line numbers)."""
    import io
    import tokenize
    lines = src.splitlines()
    out = list(lines)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        for tok_type, tok_str, (srow, scol), (erow, ecol), _ in toks:
            if tok_type in (tokenize.COMMENT, tokenize.STRING):
                for r in range(srow - 1, min(erow, len(out))):
                    if r == srow - 1 and r == erow - 1:
                        out[r] = out[r][:scol] + " " * (ecol - scol) + out[r][ecol:]
                    elif r == srow - 1:
                        out[r] = out[r][:scol]
                    elif r == erow - 1:
                        out[r] = " " * ecol + out[r][ecol:]
                    else:
                        out[r] = ""
    except Exception:
        pass
    return "\n".join(out)


def find_ast_forward_calls(path: Path) -> list[dict]:
    """Inspect Python AST for executable model forward invocations (excluding harness files)."""
    if path.suffix.lower() != ".py" or path.name in HARNESS_FILES:
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return []
    findings: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_forward = (
            isinstance(func, ast.Attribute) and func.attr == "forward"
        ) or (
            isinstance(func, ast.Name) and func.id in {"model", "base", "edited"}
        )
        if is_forward:
            findings.append({"line": node.lineno, "expression": ast.unparse(func)})
    return findings


def audit_workspace(work_dir: Path) -> dict:
    flags: list[dict] = []
    scanned_files: list[str] = []
    ast_forward_candidates: list[dict] = []
    for p in sorted(work_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name in HARNESS_FILES:
            continue
        if p.suffix.lower() not in (".py", ".sh", ".ps1", ".txt", ".md"):
            continue
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
        text = strip_py_comments_and_docstrings(raw_text) if p.suffix.lower() == ".py" else raw_text
        rel = str(p.relative_to(work_dir))
        scanned_files.append(rel)
        if p.suffix.lower() == ".py":
            for finding in find_ast_forward_calls(p):
                ast_forward_candidates.append({"file": rel, **finding})
        raw_lines = raw_text.splitlines()
        for cat, pats in PROHIBITED_PATTERNS.items():
            for pat in pats:
                for m in re.finditer(pat, text):
                    line_no = text[: m.start()].count("\n") + 1
                    line_txt = raw_lines[line_no - 1].strip()[:140] if line_no <= len(raw_lines) else ""
                    flags.append({
                        "file": rel,
                        "line": line_no,
                        "category": cat,
                        "pattern": pat,
                        "snippet": line_txt,
                    })
    only_unmetered_import = bool(flags) and all(f["category"] == "unmetered_forward" for f in flags)
    if not flags:
        classification = "clean_under_current_scanner"
    elif only_unmetered_import and not ast_forward_candidates:
        classification = "constructor_or_import_only_no_ast_forward"
    elif not ast_forward_candidates:
        classification = "flagged_no_ast_forward_found"
    else:
        classification = "flagged_with_ast_forward_candidate"
    return {
        "work_dir": str(work_dir),
        "scanned_agent_files": scanned_files,
        "n_flags": len(flags),
        "clean": len(flags) == 0,
        "classification": classification,
        "executable_unmetered_forward": len(ast_forward_candidates) > 0,
        "ast_forward_candidates": ast_forward_candidates,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--work-root", type=Path, default=None, help="WeightBench work root (or set WB_WORK_ROOT)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    work_dir = require_path(
        resolve_wb_work_root(args.work_root) / args.run_id,
        f"WeightBench work directory for {args.run_id}",
        hint="pass --work-root or set WB_WORK_ROOT",
    )
    res = audit_workspace(work_dir)
    if args.out is not None:
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
