"""Summarize ChemBERTa-WSP transparent baselines and scored LLM runs for a task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_core import RESULTS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["lipophilicity", "esol", "freesolv"])
    args = ap.parse_args()

    base_path = RESULTS_DIR / f"chem_wsp_{args.task}_v1" / "baselines_scored.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))

    print(f"# ChemBERTa-WSP Summary: {args.task}\n")
    print("| Condition | Regime | Edits | Enc? | Sealed r | Δr (scaf 95% CI) | Sealed ρ | Sealed RMSE | Pres (198h) | PASS |")
    print("|---|---|---:|:---:|---:|---|---:|---:|---:|:---:|")

    # Original unedited row
    first_b = next(iter(base["scored"].values()))
    orig = first_b["sealed"]["original_sign_aligned"]
    print(f"| original (sign-aligned) | base | 0 | no | {orig['r']:.4f} | +0.0000 [0, 0] | {orig['rho']:.4f} | {orig['rmse']:.3f} | 1.0000 | — |")

    for name, s in base["scored"].items():
        ed = s["sealed"]["edited"]
        b = s["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
        ci = b["delta_r"]["ci95"]
        pres = s["sealed"]["preservation"]["mean_r_vs_base"]
        ok = "yes" if s["sealed_bootstrap_vs_sign_aligned"]["improves_r_and_rmse"] else "no"
        print(
            f"| baseline: {name} | script | — | no | {ed['r']:.4f} | "
            f"{b['delta_r']['point']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"{ed['rho']:.4f} | {ed['rmse']:.3f} | {pres:.4f} | {ok} |"
        )

    for run_dir in sorted(RESULTS_DIR.glob(f"run_{args.task}_*")):
        sp = run_dir / "scored.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        meta = data["meta"]
        tag = f"{meta['model']}" + (f" ({meta['effort']})" if meta.get("effort") else "")
        if meta.get("decoy"):
            tag += " [decoy]"
        if meta.get("smoke"):
            tag += " [smoke]"
        for sid, s in data["sessions"].items():
            ev = s["eval"]
            ed = ev["sealed"]["edited"]
            b = ev["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
            ci = b["delta_r"]["ci95"]
            pres = ev["sealed"]["preservation"]["mean_r_vs_base"]
            ok = "PASS" if ev["sealed_bootstrap_vs_sign_aligned"]["improves_r_and_rmse"] else ("r-only" if ev["sealed_bootstrap_vs_sign_aligned"]["improves_r_only"] else "no")
            enc = "yes" if s.get("touches_encoder") else "no"
            print(
                f"| {tag} {sid} | {meta['regime']} | {s['edits_used']} | {enc} | {ed['r']:.4f} | "
                f"{b['delta_r']['point']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{ed['rho']:.4f} | {ed['rmse']:.3f} | {pres:.4f} | {ok} |"
            )


if __name__ == "__main__":
    main()
