"""Generate ChemBERTa-WSP live results ledger deterministically from frozen baselines & scored Sol runs."""
from __future__ import annotations

import json
from pathlib import Path
import time

from model_core import RESULTS_DIR, ROOT

TASKS = ["lipophilicity", "esol", "freesolv"]


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def build_report() -> str:
    lines: list[str] = [
        "# ChemBERTa-WSP Results Ledger (Live, Generated from Scored Artifacts)",
        "",
        f"Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`  ",
        "Foundation model: `DeepChem/ChemBERTa-77M-MTR` (3,504,968 params, 3-layer RoBERTa, 199 pretrained RDKit heads)  ",
        "Editor model: `cx/gpt-6.2-sol` (counted runs only in primary tables; exploratory smoke runs separated)  ",
        "Hardware: local RTX 3050 4 GB GPU (`$0` cloud GPU spend). Parity vs HuggingFace `AutoModel`: `8.48e-7` GPU / `100%` bitwise tokenizer match across 5,970 molecules.",
        "",
    ]

    total_counted = 0
    total_completed = 0
    total_gateway_503 = 0
    total_pass_r = 0
    total_pass_both = 0

    for task in TASKS:
        base_dir = RESULTS_DIR / f"chem_wsp_{task}_v1"
        if not (base_dir / "baselines_scored.json").exists():
            continue
        split = json.loads((base_dir / "split.json").read_text(encoding="utf-8"))
        base = json.loads((base_dir / "baselines_scored.json").read_text(encoding="utf-8"))
        cnts = split["counts"]
        lines.append(f"## Benchmark: `{task}`")
        lines.append("")
        lines.append(
            f"- **Split (strict zero-overlap Bemis-Murcko scaffolds):** "
            f"tune `{cnts['tune']}` ({cnts['tune_scaffolds']} scaffolds) / "
            f"check `{cnts['check']}` ({cnts['check_scaffolds']} scaffolds) / "
            f"sealed `{cnts['sealed']}` ({cnts['sealed_scaffolds']} scaffolds)."
        )
        lines.append(f"- **Target head:** `head[{split['spec']['target_head']}]` (`{split['spec']['units']}`).")
        lines.append("")
        lines.append("| Condition | Regime | Edits | Enc? | Sealed $r$ | $\\Delta r$ (scaffold 95% CI) | Sealed $\\rho$ | Sealed RMSE | Pres (198h) | Reloc p95 | Status / Rule |")
        lines.append("|---|---|---:|:---:|---:|---|---:|---:|---:|:---:|:---:|")

        first_b = next(iter(base["scored"].values()))
        orig = first_b["sealed"]["original_sign_aligned"]
        lines.append(
            f"| Original (sign-aligned) | base | 0 | no | {orig['r']:.4f} | +0.0000 | {orig['rho']:.4f} | {orig['rmse']:.3f} | 1.0000 | — | — |"
        )
        for bname, s in base["scored"].items():
            ed = s["sealed"]["edited"]
            b = s["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
            pres = s["sealed"]["preservation"]["mean_r_vs_base"]
            pr = b["delta_r"]["ci95"][0] > 1e-4
            pb = pr and (b["delta_rmse"]["ci95"][1] < -1e-4)
            ok = "PASS" if pb else ("r-only" if pr else "no")
            lines.append(
                f"| baseline: `{bname}` | script | — | no | {ed['r']:.4f} | "
                f"{b['delta_r']['point']:+.4f} {fmt_ci(b['delta_r']['ci95'])} | "
                f"{ed['rho']:.4f} | {ed['rmse']:.3f} | {pres:.4f} | — | {ok} |"
            )

        sol_runs = sorted(RESULTS_DIR.glob(f"run_{task}_*cx_gpt_6_2_sol*"))
        smoke_rows: list[str] = []
        for run_dir in sol_runs:
            sp = run_dir / "scored.json"
            if not sp.exists():
                continue
            data = json.loads(sp.read_text(encoding="utf-8"))
            meta = data["meta"]
            is_counted = bool(meta.get("counted", not meta.get("smoke", False)))
            reg_lbl = meta["regime"]
            if meta.get("scope") and meta.get("scope") != "all":
                reg_lbl += f" ({meta['scope']})"
            if meta.get("decoy"):
                reg_lbl += " [decoy]"
            eff = meta.get("effort") or "default"
            # Suffix tag if multiple counted runs exist
            run_tag = ""
            if "_counted_v2" in run_dir.name:
                run_tag = " v2"
            elif "_counted_v3" in run_dir.name:
                run_tag = " v3"
            for sid, s in data["sessions"].items():
                sess_path = run_dir / "sessions" / f"{sid}.json"
                fatal = None
                if sess_path.exists():
                    fatal = json.loads(sess_path.read_text(encoding="utf-8")).get("fatal_error")
                ev = s["eval"]
                ed = ev["sealed"]["edited"]
                b = ev["sealed_bootstrap_vs_sign_aligned"]["scaffold_cluster_paired"]
                pres = ev["sealed"]["preservation"]["mean_r_vs_base"]
                rc = s.get("relocation_control")
                reloc_s = "True" if (rc and rc.get("beats_p95")) else ("False" if rc else "—")
                pass_r = bool(b["delta_r"]["ci95"][0] > 1e-4)
                pass_both = bool(pass_r and (b["delta_rmse"]["ci95"][1] < -1e-4))
                if fatal:
                    ok = "`HTTP 503`"
                else:
                    ok = "**PASS**" if pass_both else ("r-only" if pass_r else "no")
                enc = "yes" if s.get("touches_encoder") else "no"
                row = (
                    f"| `sol` ({eff}{run_tag}) `{sid}` | {reg_lbl} | {s['edits_used']} | {enc} | {ed['r']:.4f} | "
                    f"{b['delta_r']['point']:+.4f} {fmt_ci(b['delta_r']['ci95'])} | "
                    f"{ed['rho']:.4f} | {ed['rmse']:.3f} | {pres:.4f} | {reloc_s} | {ok} |"
                )
                if is_counted:
                    lines.append(row)
                    total_counted += 1
                    if fatal:
                        total_gateway_503 += 1
                    else:
                        total_completed += 1
                        if pass_r:
                            total_pass_r += 1
                        if pass_both:
                            total_pass_both += 1
                else:
                    smoke_rows.append(row)

        lines.append("")
        curve = base["fit"]["few_shot_ridge_199_curve"]
        c_parts = [f"k={k}: r={v['sealed_r_mean']:.3f} / RMSE={v['sealed_rmse_mean']:.2f}" for k, v in sorted(curve.items(), key=lambda kv: int(kv[0]))]
        lines.append("- **Few-shot Ridge (199 MTR heads, sealed):** " + "; ".join(c_parts) + ".")
        if smoke_rows:
            lines.append("- **Uncounted exploratory smoke sessions (excluded from counted totals):**")
            lines.append("")
            lines.append("| Condition | Regime | Edits | Enc? | Sealed $r$ | $\\Delta r$ (scaffold 95% CI) | Sealed $\\rho$ | Sealed RMSE | Pres (198h) | Reloc p95 | Status / Rule |")
            lines.append("|---|---|---:|:---:|---:|---|---:|---:|---:|:---:|:---:|")
            lines.extend(smoke_rows)
        lines.append("")

    summary_block = [
        "## Cross-Benchmark Counted Totals (`cx/gpt-6.2-sol`)",
        "",
        f"- **Total counted sessions logged:** `{total_counted}` (`{total_completed}` completed cleanly; `{total_gateway_503}` interrupted by gateway HTTP 503 cooldown — all preserved transparently)",
        f"- **Strictly improved sealed $r$ (95% scaffold-cluster CI > 0):** `{total_pass_r} / {total_completed}` completed (`{total_pass_r} / {total_counted}` all)",
        f"- **Strictly improved BOTH sealed $r$ AND sealed RMSE (`PASS`):** `{total_pass_both} / {total_completed}` completed (`{total_pass_both} / {total_counted}` all)",
        "",
    ]
    final_lines = lines[:7] + summary_block + lines[7:]
    return "\n".join(final_lines) + "\n"


def main() -> None:
    out_path = ROOT / "CHEM_WSP_RESULTS.md"
    text = build_report()
    out_path.write_text(text, encoding="utf-8")
    print(f"Updated {out_path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
