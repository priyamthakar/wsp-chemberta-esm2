# Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2

Code, evaluation ledgers, statistical comparators, unified multi-endpoint ChemBERTa checkpoints, and manuscript materials for:

> **Evaluation of Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2 for Out-of-Distribution Molecular and Protein Property Prediction**  
> *Prepared for Computational Biology and Chemistry (Elsevier)*

## Overview

This repository provides a reproducible dual-domain evaluation of **zero-gradient weight-space programming (WSP)** across **56 metered trajectories of Gemini 4 Neon** spanning:

- **Small-molecule property prediction (`ChemBERTa-77M-MTR`, 3.50M params):** Nine Bemis–Murcko scaffold splits across MoleculeNet **Lipophilicity**, **ESOL**, and **FreeSolv**, plus an exact 199-channel permutation control (`wbc_shuf_lipo`), tensor-level carboxylic-acid subspace and dead-neuron bypass ablations, and two unified multi-endpoint checkpoints (`ChemBERTa-77M-WSP-Neon-ZeroCol` and `ChemBERTa-77M-WSP-Neon`).
- **Protein fitness prediction (`ESM-2-8M`, 7.51M params; `ESM-2-35M`, 33.5M params):** Six ProteinGym v1.3 families (**GB1**, **avGFP**, **SUMO1**, **CCDB**, **NUD15**, **ESTA**), including a pre-registered 24-split replication, a 4.5x scale check on 12-layer ESM-2-35M, and an exact 20-amino-acid vocabulary permutation control (`wbm_shuf_gb1`).
- **Non-strawman comparators:** 30-evaluation black-box searches, binary ECFP4 (Ridge/RF/XGBoost), rich log-count ECFP4 + RDKit-2D LightGBM/Ridge, 3-seed pure-PyTorch D-MPNN, check-selected and widened 5-fold GroupKFold CV Ridge (`alpha` in `10^-5..10^7`), masked single-row `FT-Head`, converged `FT-L2SP`, and `Null-Space FT-Head`.

## Key Verified Findings

- **In-place calibration over unedited heads:** Edits improve sealed accuracy on **9/9** chemistry scaffold splits (original splits: Lipophilicity `0.4995 -> 0.637–0.666`, ESOL `0.855 -> 0.923–0.925`, FreeSolv `0.707 -> 0.888–0.901`) and on GB1 (`+0.277`, Holm `p = 0.0032`), avGFP (`+0.136`, `p = 0.0178`), CCDB (`+0.596`), and ESM-2-35M GB1 (`+0.250`).
- **Direct tensor-level mechanism verification:** In Lipophilicity edits (`wb_c1_s3`, `wb_c1_s2`), three carboxylic-acid descriptor rows (`fr_COO`, `fr_COO2`, `fr_Al_COO`) account for **13.2%–20.9%** of residual update energy (**16.9x–26.6x** random expectation), and an 8-neuron clamping bypass adds `Delta r = +0.0377` (`[+0.0171, +0.0592]`) independently.
- **Scrambling controls:** Gains persist under exact 20-token amino-acid permutation (`wbm_shuf_gb1`: `rho = 0.8074`, `Delta rho = +0.2374`) and 199-channel permutation (`wbc_shuf_lipo`: `r = 0.6022`, `Delta r = +0.1027`).
- **Honest accuracy ceilings:** WSP trails check-selected frozen Ridge on **7/9** chemistry splits, loses to widened GroupCV Ridge on avGFP (`-0.123`, Holm `p = 0.023`, `0/8` splits), and sits below 3-seed D-MPNN and LightGBM by `+0.028` to `+0.132` Pearson `r`.
- **Update geometry governs collateral drift:** Dormant-channel rank-1 edits preserve all 195 untouched ChemBERTa heads at `r = 1.000000` (vs `min r = -0.285` for converged `FT-L2SP` on FreeSolv), and low-norm rank-1 null-space edits lower unseen protein collateral `1.2x–11.6x` below `Null-Space FT-Head`—except when update norm grows large (`wbm_ccdb_01`: `D_col_comp = 0.4131`).

## Quick Start

### 1. Validate a Clean Checkout (CPU, ~20 s)

```bash
pip install -r requirements.txt
python scripts/validate_checkout.py
```

This compiles all Python modules, verifies zero hardcoded local paths or unsafe `torch.load(..., weights_only=False)` calls, checks published SUMO1 ledger integrity, and runs all 14 unit tests in `tests/`.

### 2. Run the Unified Multi-Endpoint ChemBERTa Checkpoint

Both unified checkpoints (`~13.4 MB` each) are included directly in this repository:

```bash
python chem_wsp/models/ChemBERTa-77M-WSP-Neon-ZeroCol/predict.py "CC(=O)Oc1ccccc1C(=O)O"
```

- `chem_wsp/models/ChemBERTa-77M-WSP-Neon-ZeroCol/`: 1,161 changed parameters (`0.0331%`), exact `D_col = 0.000000` across all 195 active RDKit heads.
- `chem_wsp/models/ChemBERTa-77M-WSP-Neon/`: 5,809 changed parameters (`0.1658%`), includes the 8-neuron Lipophilicity clamping bypass.

### 3. Rebuild Manuscript Figures & Submission Bundle

```bash
pip install -r requirements-paper.txt
python paper/jcim/v3/audit/make_figures_v3.py
python paper/cbc/build_cbc_bundle.py
```

`make_figures_v3.py` regenerates Figures 2–6 directly into `paper/cbc/figures/` (Figure 1 is the pre-rendered schematic), and `build_cbc_bundle.py` compiles all four submission `.docx` files with live Zotero citations.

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
│       ├── references.bib             # 38-entry BibTeX bibliography
│       └── v3/audit/                  # Analysis, ablation, comparator & plotting scripts + JSON/MD results
├── scripts/validate_checkout.py       # Clean-checkout compiler, safety guard & pytest runner
├── tests/                             # 14 CPU unit & integrity tests
├── .github/workflows/ci.yml           # Automated GitHub Actions validation workflow
├── CITATION.cff
└── LICENSE                            # MIT License
```

## Datasets & Base Checkpoints

Public datasets and pretrained base checkpoints are fetched on demand (not mirrored in Git to keep the repository lightweight):
- **MoleculeNet:** Lipophilicity, ESOL, FreeSolv (Wu et al., 2018)
- **ProteinGym v1.3:** GB1, avGFP, SUMO1, CCDB, NUD15, ESTA, PIN1, CALM1, UBC9 (Notin et al., 2023)
- **Hugging Face Base Models:** `DeepChem/ChemBERTa-77M-MTR`, `facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t12_35M_UR50D`

## License

Released under the [MIT License](LICENSE).
