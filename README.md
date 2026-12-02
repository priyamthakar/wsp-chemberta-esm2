# Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2

When using the development workspace, run the commands below from its `github_release/` directory. The editable CBC sources are under `paper/cbc/`.

Code, scored evaluation summaries, statistical comparators, unified multi-endpoint ChemBERTa checkpoints, and manuscript materials for:

> **Evaluation of Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2 for Out-of-Distribution Molecular and Protein Property Prediction**  
> *Prepared for Computational Biology and Chemistry (Elsevier)*

## Overview

This repository provides a reproducible dual-domain evaluation of **zero-gradient weight-space programming (WSP)** across **56 metered trajectories of Gemini 4 Neon** spanning:

- **Small-molecule property prediction (`ChemBERTa-77M-MTR`, 3.50M params):** Nine Bemis–Murcko scaffold splits across MoleculeNet **Lipophilicity**, **ESOL**, and **FreeSolv**, plus a 199-channel random permutation control (`wbc_shuf_lipo`), tensor-level carboxylic-acid subspace and dead-neuron bypass ablations, and two unified multi-endpoint checkpoints (`ChemBERTa-77M-WSP-Neon-ZeroCol` and `ChemBERTa-77M-WSP-Neon`).
- **Protein fitness prediction (`ESM-2-8M`, 7.52M standalone params; `ESM-2-35M`, 33.52M standalone params):** Six ProteinGym v1.3 families (**GB1**, **avGFP**, **SUMO1**, **CCDB**, **NUD15**, **ESTA**), including a 24-split resumed-run replication outlined in a dated local analysis plan (`paper/jcim/v3/audit/NEON_MULTISPLIT_PLAN_2026-11-25.md`, nominal repeated-split sensitivity design over overlapping residue-position splits), a 4.5x scale check on 12-layer ESM-2-35M, and an exact 20-amino-acid vocabulary permutation control (`wbm_shuf_gb1`).
- **Non-strawman comparators:** 30-evaluation black-box searches, binary ECFP4 (original: Ridge/RF/XGBoost; Phase 3: Ridge/250-tree XGBoost; retrospective best-of-family summaries with check-selected family values exported in `phase3_results.json`), rich log-count ECFP4 + RDKit-2D LightGBM/Ridge, 3-seed pure-PyTorch D-MPNN (`depth = 3`, 35 epochs, best check-r checkpoint), check-selected and widened 5-fold GroupKFold CV Ridge (`alpha` in `10^-5..10^7` for 24-split/35M; `10^-2..10^7` for Phase-3 8M), masked single-row `FT-Head` (AdamW) and `FT-Head-Reg` (Adam), check-selected `FT-L2SP` (12-epoch budget), and matched-probe `Null-Space FT-Head`.

## Key Verified Findings

- **In-place calibration over unedited heads:** Within **3 to 29** observed successful backbone evaluations (cap 30), edits improve sealed accuracy on **9/9** chemistry scaffold splits (original-split replicates: Lipophilicity `0.4995 -> 0.637–0.666`, ESOL `0.855 -> 0.923–0.925`, FreeSolv `0.707 -> 0.888–0.901`; fresh-split `Delta r = +0.040 to +0.202`) and on repeated-split GB1 (`+0.277`, 8/8, nominal Holm (unadjusted for split overlap) `p = 0.0032`), avGFP (`+0.136`, 7/8, nominal `p = 0.0178`), single-split CCDB (`+0.596`), and ESM-2-35M GB1 (`+0.250`).
- **Direct tensor-level mechanism verification:** In Lipophilicity edits (`wb_c1_s3`, `wb_c1_s2`), holding the 8 bypass weights strictly fixed on `wb_c1_s2`, three carboxylic-acid descriptor rows (`fr_COO`, `fr_COO2`, `fr_Al_COO`) account for **13.2%–20.9%** of active residual energy (**16.9x–26.1x** 3D isotropic expectation `3/383` and `3/375`), and an 8-neuron clamping bypass adds `Delta r = +0.0377` (`[+0.0171, +0.0592]`) in separate one-at-a-time ablation.
- **Permutation controls:** Calibration recovers under exact 20-token amino-acid permutation (`wbm_shuf_gb1`: `rho = 0.8074`, `Delta rho = +0.2374`) and 199-channel random permutation (`wbc_shuf_lipo`: `r = 0.6022`, `Delta r = +0.1027`, with remapped target channel `95` named in the task specification).
- **Sealed accuracy comparisons:** WSP trails check-selected frozen Ridge on **7/9** chemistry splits (exceeding the check-selected Ridge feature family in point estimate on **2/9** splits: original ESOL vs `h_reg` [paired CIs spanning zero] and `wbc_free_s201` vs `cls`; **1/9** against a uniform `cls`-feature Ridge comparator), loses to widened GroupCV Ridge on **all 8/8** overlapping avGFP splits (`-0.123`, nominal Holm (unadjusted for split overlap) `p = 0.023`), and sits below the retrospective per-task stronger of 3-seed D-MPNN and LightGBM by `+0.028` to `+0.132` Pearson `r` across the nine ordinary original-split replicates (while winning `6/8` GB1 splits vs `GroupCV Sub61`, nominal CI spanning zero).
- **Collateral drift across updates:** Dormant-channel rank-1 edits preserve all 195 designated active ChemBERTa heads at `r = 1.000000` (`D_col = 0.000000` at reported six-decimal correlation precision; archived max raw float32 diff `<= 0.000488`, CPU shared-CLS replay `0.0`, vs `min r = -0.285` for check-selected `FT-L2SP` on FreeSolv), and low-norm null-space edits show lower matched held-out collateral on reference proteins than `Null-Space FT-Head` across equal-protein means (`Null-Space FT-Head / WSP` macro ratios `1.06x–12.68x`; lower on `5/6` edits when position-weighted, `avGFP s1` micro ratio `0.84x`)—whereas `wbm_ccdb_01` still incurs `D_col_comp = 0.4131` despite `D_col_ref = 0.0000` (reference correlation collateral rounded to zero at four decimals).

## Quick Start

### 1. Validate a Clean Checkout (CPU, ~20 s)

```bash
pip install -r requirements.txt
python scripts/validate_checkout.py
```

This compiles active Python modules and scans selected source files for specific hardcoded workspace paths and explicit `torch.load(..., weights_only=False)` calls, checks published SUMO1 provenance flags in `bio_v2_neon_sumo1_s2/scored.json`, and runs all 14 CPU unit tests in `tests/`.

### 2. Run the Unified Multi-Endpoint ChemBERTa Checkpoint

Both unified checkpoints (`~13.4 MB` each) are included directly in this repository:

```bash
python chem_wsp/models/ChemBERTa-77M-WSP-Neon-ZeroCol/predict.py "CC(=O)Oc1ccccc1C(=O)O"
```

- `chem_wsp/models/ChemBERTa-77M-WSP-Neon-ZeroCol/`: 1,161 changed parameters (`0.0331%`), `D_col = 0.000000` (`min r = 1.000000`) at reported six-decimal correlation precision across all 195 active RDKit heads (max raw float32 diff `<= 0.000488`, see `verification.json`).
- `chem_wsp/models/ChemBERTa-77M-WSP-Neon/`: 5,809 changed parameters (`0.1658%`), includes the 8-neuron Lipophilicity clamping bypass.

### 3. Rebuild Manuscript Figures & Submission Bundle

```bash
pip install -r requirements-paper.txt
python paper/jcim/v3/audit/make_figures_v3.py
python paper/cbc/build_cbc_bundle.py
```

`make_figures_v3.py` regenerates Figures 2–6 directly into `paper/cbc/figures/` (Figure 1 is the pre-rendered schematic), and `build_cbc_bundle.py` compiles all four submission `.docx` files with live Zotero citations in the manuscript.

## Repository Structure

```text
.
├── wb_paths.py                        # Portable path resolution & weights_only=True checkpoint I/O
├── chem_wsp/                          # ChemBERTa-77M-MTR evaluation, baselines, unified model builder & weights
├── bio_wsp/                           # ESM-2-8M / 35M evaluation, collateral scoring & ProteinGym harness
├── archive/wb_runs_2026-11-24/        # Archived Phase-1 Neon edit_report.json provenance logs
├── paper/
│   ├── SUMMARY_STATS.json             # Phase-1 Holm–Bonferroni family & replicate summary ledger
│   ├── cbc/                           # Elsevier Computational Biology and Chemistry submission package
│   │   ├── CBC_Manuscript.{md,docx}
│   │   ├── CBC_Highlights.{md,docx}
│   │   ├── CBC_Supporting_Information.{md,docx}
│   │   ├── CBC_Cover_Letter.{md,docx}
│   │   ├── CBC_Graphical_Abstract.{png,tiff}
│   │   ├── figures/                   # 300-dpi PNG & PDF figures (fig1–fig6)
│   │   └── build_cbc_bundle.py        # Reproducible submission DOCX builder
│   └── jcim/
│       ├── AUDIT_V2_2026-11-24.json   # Phase-1 AST compliance audit ledger
│       ├── HELDOUT_COLLATERAL_V2_2026-11-24.json  # Held-out complementary-position ESM-2 collateral ledger
│       ├── references.bib             # 41-entry BibTeX bibliography
│       └── v3/audit/                  # Analysis, ablation, comparator & plotting scripts + JSON/MD results
├── scripts/validate_checkout.py       # Clean-checkout compiler, safety guard & pytest runner
├── tests/                             # 14 CPU unit & integrity tests
├── .github/workflows/ci.yml           # Automated GitHub Actions validation workflow
├── CITATION.cff
└── LICENSE                            # MIT License
```

## Scope of Published Artifacts

- **Included in Git:** All source code, eight original frozen split manifests (`split.json`, covering the three chemistry benchmarks and five biology benchmarks excluding UBC9) plus deterministic split-generation scripts/seeds, the dated local multi-split analysis plan (`paper/jcim/v3/audit/NEON_MULTISPLIT_PLAN_2026-11-25.md`), scored evaluation summaries (`scored.json`, `neon_multisplit_results.json`, `phase2_results.json` [noting four archival Opus rows are excluded from the 56-run Neon cohort], `phase3_results.json`, `matched_collateral_audit.json`, `sign_aligned_relocation_audit.json`, `SUMMARY_STATS.json`, `AUDIT_V2_2026-11-24.json`, `HELDOUT_COLLATERAL_V2_2026-11-24.json`), 19 archived Phase-1 edit reports, checkout validation tests, figure/DOCX builders (`run_matched_collateral_audit.py`, `sign_aligned_relocation_audit.py`, `chem_acid_ablation.py`, `make_figures_v3.py`), and both unified multi-endpoint ChemBERTa checkpoints. Provenance granularity differs across cohorts: the 20 released `scored.json` files (19 archived Phase-1 runs plus `wb_b1_s3`) record submission SHA-256 hashes (`wb_b1_s3` also records a matching final metered hash; retained local Phase-1 `pytorch_model.bin` files are reserialized and have distinct byte hashes from original `edited_weights.pt`), whereas the remaining 36 summary rows (24 multi-split and 12 Phase-2/3 Neon runs) record `ledger.last_weights_sha256` (the final metered candidate hash; as `bio_v2_neon_sumo1_s2` demonstrates, submitted `9f6d8f29d058...` and final metered `a85d9c35954d...` can differ) without bundled raw `ledger.jsonl` streams or separate submission hashes.
- **Not mirrored in Git (to keep repository size lightweight):** Public datasets and base Hugging Face checkpoints (must be downloaded locally into `data/` and `models/` before running local loaders), raw per-run `ledger.jsonl` hash-chain logs, individual per-run `.pt` checkpoints outside the two unified ChemBERTa checkpoints, and local manifest/sealed workspace inputs (`NEON_MULTISPLIT_MANIFEST.json`, `PHASE2_MANIFEST.json`, `PHASE3_MANIFEST.json`, and sealed `.pt` packs expected by `score_phase2.py`, `score_phase3.py`, and `neon_multisplit_analysis.py`, which therefore require newly generated workspaces rather than executing directly on a clean checkout). Released summaries support independent recomputation of reported tables and statistics; proprietary hosted edits cannot be bitwise recreated from scripts alone.

## Datasets & Base Checkpoints

Public datasets and pretrained base checkpoints are not mirrored in Git; place downloaded files in the local `chem_wsp/data`, `chem_wsp/models`, `bio_wsp/data`, and `bio_wsp/models` directories expected by `model_core.py` and `esm_core.py` before running re-evaluation scripts:
- **MoleculeNet:** Lipophilicity, ESOL, FreeSolv (Wu et al., 2018)
- **ProteinGym v1.3:** GB1, avGFP, SUMO1, CCDB, NUD15, ESTA, PIN1, CALM1, UBC9 (Notin et al., 2023)
- **Hugging Face Base Models:** `DeepChem/ChemBERTa-77M-MTR` (local `pytorch_model.bin` SHA-256 `7882205587d3...`), `facebook/esm2_t6_8M_UR50D` (resolving under `biohub/esm2_t6_8M_UR50D`, SHA-256 `d46ebefee02d...`), `facebook/esm2_t12_35M_UR50D` (resolving under `biohub/esm2_t12_35M_UR50D`, SHA-256 `f58fa8b53fbc...`)

Local base-model provenance: `DeepChem/ChemBERTa-77M-MTR` (cached revision `66b895cab8adebea0cb59a8effa66b2020f204ca`, local weight SHA-256 `7882205587d3985c07e425632d0e57ba0fc2fc778e3b47aab02aef9b7961407f`, local config SHA-256 `6c15d3fd119919afb92b762c4e55cd46a595251ab799435168baa75a6ebd07e6`); `facebook/esm2_t6_8M_UR50D` (cached revision `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`, local weight SHA-256 `d46ebefee02d7c611225ba4b53aeced99d85b21c927aa703b0a1a78f7579cb45`, local config SHA-256 `fc30017f8bec92797c44fc3f1991e2a0da7d4be70fe6571898b8356f3692e653`); `facebook/esm2_t12_35M_UR50D` (cached revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`, local weight SHA-256 `f58fa8b53fbc9da8bb0ebba9376a7766dc5a772dd8b9551c400fc2f2e05d823e`, local config SHA-256 `9a9491742fc8dcc1bab9f178f179316bd2f004b6d50e6a595aa3654100f48026`). The hashes identify the experimental files; the revision identifiers describe the available upstream snapshots.

## License

Released under the [MIT License](LICENSE).
