# Supplementary Material

**Evaluation of Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2 for Out-of-Distribution Molecular and Protein Property Prediction**

*Submitted to Computational Biology and Chemistry (Elsevier)*

---

## Summary Note on Collateral Metrics and Scope

The 56 metered Gemini 4 Neon trajectories comprise 19 archived Phase-1 runs and 37 newly launched runs across Phases 1–3. Four archival Opus rows in `phase2_results.json` fall outside this cohort. For the ESM-2 experiments that measured reference-protein collateral, the suite exposed 75 reference positions inside the diagnostic bundle and held out the remaining 270 complementary positions of PIN1 (14), CALM1 (123), and UBC9 (133). Phase-1 archived runs and the matched gradient fine-tuning comparators used 25 seeded-random reference positions per protein (`SPLIT_SEED + 777`; 3,861 complementary mutations; `paper/jcim/HELDOUT_COLLATERAL_V2_2026-11-24.json`, `run_matched_collateral_audit.py`, `matched_collateral_audit.json`), whereas Phases 2 and 3 (Table S7; `build_phase2_packages.py`, `build_phase3_packages.py`) selected 25 evenly spaced reference positions per protein via `np.linspace` and evaluated their corresponding 270-position complement containing 3,952 mutations. Equal-protein (3-protein macro) mean held-out complementary collateral for the six archived ESM-2-8M edits was 0.00660 (GB1 s1; position-weighted micro 0.00615), 0.00910 (GB1 s2; micro 0.00886), 0.03301 (avGFP s1; micro 0.03852), 0.01313 (avGFP s2; micro 0.01512), 0.00290 (SUMO1 s1; micro 0.00227), and 0.00238 (SUMO1 s2; micro 0.00187). On the exact same 75 seeded-random reference and 270 held-out positions, matched `Null-Space FT-Head` attained macro / micro complementary collateral of 0.05476 / 0.05061 (GB1), 0.03514 / 0.03245 (avGFP), and 0.03015 / 0.02292 (SUMO1) (Null-Space FT-Head / WSP macro ratios 1.06×–12.68×; micro ratios 2.15×–12.27× on 5/6 edits and 0.84× on avGFP s1). Historical WeightBench composite scores $S_{\mathrm{WB}}$ in Table S1 used a floor-padded linear-ceiling denominator (`Ridge-384` on chemistry; `max(Ridge-320, Ridge-Sub61, rho_base + 0.10)` on biology) and are preserved for provenance only; primary inferences in the main manuscript rest on direct paired comparisons against same-information check-selected and GroupCV Ridge probes and modern comparators.

---

## Table S1. Archived Phase-1 Trajectory Summary

All 19 retained archived Phase-1 Neon runs were executed with SHA-256 hash-chained ledgers (sealed data directory stored outside the agent workspace, instruction-enforced isolation in Phase 1). Static AST inspection (`paper/jcim/AUDIT_V2_2026-11-24.json`, covering 23 scanned workspaces comprising all 19 retained Neon runs [15 listed in the summary table] plus four archival comparator workspaces) flagged three workspaces (`wb_b2_s2`, `wb_c2_s3`, `wb_c3_s2`) with zero executable unmetered forward calls found. Independent Hugging Face encoder and regression wrapper reload parity was $< 2.5 \times 10^{-5}$ across all runs. Note that the `Beats Historical Reloc p95` column reproduces the archived `score_wb_v2.py` flags, which permuted deltas relative to the raw pretrained row without preserving baseline sign negation on ESOL and FreeSolv; recomputing the 50-draw relocation null relative to the sign-aligned baseline (`sign_aligned_relocation_audit.py`, `sign_aligned_relocation_audit.json`) confirms all three ESOL (`p95 = 0.878–0.887`) and three FreeSolv (`0.707–0.712`) standard replicates (six trajectories total; excluding the two hidden-unit permutation controls) still exceed p95, alongside the three standard Lipophilicity replicates (`0.358–0.499`; `0.522` including the locked-head run). Note also that archived `scored.json` reports SUMO1 `s1`/`s2` reference $D_{\mathrm{col}}$ as `0.000390`/`0.000426`, whereas CPU `matched_collateral_audit.json` gives `0.000389`/`0.000425` (a $10^{-6}$ float32 rounding difference), and retained local Phase-1 `pytorch_model.bin` serializations have distinct byte hashes from original submitted `edited_weights.pt` binaries.

| Run ID | Domain / Task | Editor | Evals (`tune`/`check`) | Changed Params ($\ell_0$) | Sealed $r$ | Sealed $\rho$ | Sealed RMSE | Ref $D_{\mathrm{col}}$ | Floor-Padded $S_{\mathrm{WB}}$ | Beats Historical Reloc p95 | Submission SHA-256 (12-char) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `wb_v2_neon_t1` | Chem / Lipo `s1` (pilot) | Neon (`high`) | 7 (2/5) | 2,134 (0.0609%) | 0.6368 | 0.6161 | 0.901 | 0.000000 | 0.9766 | Yes | `2d32c8677578` |
| `wb_v2_neon_c1_s2` | Chem / Lipo `s2` | Neon (`high`) | 11 (6/5) | 5,049 (0.1441%) | 0.6657 | 0.6511 | 0.870 | 0.000000 | 0.9632 | Yes | `6f90738ee3ff` |
| `wb_v2_neon_c1_s3` | Chem / Lipo `s3` | Neon (`high`) | 11 (6/5) | 385 (0.0110%) | 0.6405 | 0.6363 | 0.895 | 0.000000 | 0.9633 | Yes | `7601647fcd23` |
| `wb_v2_neon_t2` | Chem / ESOL `s1` (pilot) | Neon (`high`) | 11 (6/5) | 385 (0.0110%) | 0.9226 | 0.9117 | 1.089 | 0.000000 | 0.8409 | Yes | `9a933dea8e08` |
| `wb_v2_neon_c2_s2` | Chem / ESOL `s2` | Neon (`high`) | 7 (3/4) | 385 (0.0110%) | 0.9254 | 0.9151 | 1.081 | 0.000000 | 0.8879 | Yes | `156803520416` |
| `wb_v2_neon_c2_s3` | Chem / ESOL `s3` | Neon (`high`) | 6 (2/4) | 385 (0.0110%) | 0.9235 | 0.9051 | 1.137 | 0.000000 | 0.8665 | Yes | `362c5067eaaf` |
| `wb_v2_neon_t3` | Chem / FreeSolv `s1` (pilot) | Neon (`high`) | 7 (2/5) | 385 (0.0110%) | 0.9013 | 0.8914 | 1.502 | 0.000000 | 0.8870 | Yes | `0f1ea84f2f59` |
| `wb_v2_neon_c3_s2` | Chem / FreeSolv `s2` | Neon (`high`) | 7 (2/5) | 385 (0.0110%) | 0.8905 | 0.8844 | 1.579 | 0.000000 | 0.8372 | Yes | `859acdf9a602` |
| `wb_v2_neon_c3_s3` | Chem / FreeSolv `s3` | Neon (`high`) | 7 (2/5) | 385 (0.0110%) | 0.8877 | 0.8809 | 1.598 | 0.000000 | 0.8246 | Yes | `d6febf07f05a` |
| `wb_v2_neon_t4` | Chem / Backbone-Only | Neon (`high`) | 9 (6/3) | 147,840 (4.2186%) | 0.6302 | 0.6156 | 0.905 | 0.007575 | 0.9497 | Yes | `5a676c904a5b` |
| `wb_v2_neon_p2_s1` | Chem / Permuted ESOL | Neon (`high`) | 7 (2/5) | 385 (0.0110%) | 0.9360 | 0.9228 | 1.008 | 0.000000 | 0.9767 | Yes | `d72cfd7408d5` |
| `wb_v2_neon_p3_s1` | Chem / Permuted FreeSolv | Neon (`high`) | 6 (2/4) | 385 (0.0110%) | 0.8640 | 0.8581 | 1.747 | 0.000000 | 0.7185 | Yes | `dfe2714b1635` |
| `wb_v2_neon_syn_s1` | Chem / Planted Defect | Neon (`high`) | 3 (2/1) | 385 (0.0110%) | 1.0000 | 1.0000 | 0.000 | 0.000000 | 0.9900 | Yes | `e8864ffdf339` |
| `bio_v2_neon_gb1_s1` | Bio / GB1 `s1` | Neon (`high`) | 8 (3/5) | 6,400 (0.0851%) | 0.7041 | 0.7318 | — | 0.000000 | 0.9733 | Yes | `1efbd7f90e9b` |
| `bio_v2_neon_gb1_s2` | Bio / GB1 `s2` | Neon (`high`) | 9 (4/5) | 6,723 (0.0894%) | 0.7781 | 0.8017 | — | 0.000836 | 0.9681 | Yes | `7c399fe84756` |
| `bio_v2_neon_gfp_s1` | Bio / avGFP `s1` (0 $y$-fit) | Neon (`high`) | 8 (3/5) | 6,400 (0.0851%) | 0.2840 | 0.2848 | — | 0.000000 | 0.9733 | Yes | `f999c4dd95e7` |
| `bio_v2_neon_gfp_s2` | Bio / avGFP `s2` (0 $y$-fit) | Neon (`high`) | 8 (3/5) | 6,400 (0.0851%) | 0.3271 | 0.3200 | — | 0.000000 | 0.9733 | Yes | `cf49b601208f` |
| `bio_v2_neon_sumo1_s1` | Bio / SUMO1 `s1` | Neon (`high`) | 7 (2/5) | 6,400 (0.0851%) | 0.1908 | 0.1860 | — | 0.000390 | 0.0003 | No | `ddab674f6650` |
| `bio_v2_neon_sumo1_s2`^a | Bio / SUMO1 `s2` | Neon (`high`) | 14 (9/5) | 7,423 (0.0987%) | 0.2159 | 0.2100 | — | 0.000426 | 0.2285 | Yes | `9f6d8f29d058` |

*^a In `bio_v2_neon_sumo1_s2`, the editor evaluated `cand_v5_soft_u0.pt` on its 14th metered evaluation and reverted to its superior earlier metered candidate `cand_v4_u0.pt` (check $\rho = 0.2623$ vs $0.2501$, SHA-256 `9f6d8f29d058`, verified within the intact hash-chained ledger).*

---

## Table S2. Archived Phase-1 Approximate Step-Down Holm–Bonferroni Family-Wise Correction

Approximate two-sided $p$-values were derived via symmetric-normal inversion of paired cluster-bootstrap 95% CI widths (1,000 Bemis–Murcko scaffold draws in chemistry; 1,000 residue-position draws in biology) and adjusted via exact step-down Holm–Bonferroni across the 18 retained natural-task Phase-1 Neon comparisons (`holm_bonferroni_neon_18` in `paper/SUMMARY_STATS.json`, where full machine-precision inputs are archived; the synthetic planted-defect run `wb_v2_neon_syn_s1`, which used clean-model predictions as labels, is excluded from this 18-test natural-task family). Note that the historical `holm_bonferroni` array in `paper/SUMMARY_STATS.json` includes a 19th non-Neon row (`Chem: Backbone-Only (Opus T4)`, raw $p = 7.23 \times 10^{-10}$); both complete Holm arrays agree to six-decimal precision across all 18 shared rows. Multi-split ESM-2 nominal sensitivity summaries in the main manuscript use the 24-split resumed-run paired $t$-tests in Table 6 and Table S6 (`paper/jcim/v3/audit/NEON_MULTISPLIT_PLAN_2026-11-25.md`).

| # | Comparison | Raw Two-Sided $p$ | Holm-Adjusted $p$ | Significant ($\alpha = 0.05$) |
|---:|---|---:|---:|:---:|
| 1 | Chem: Lipophilicity (Neon `s1`) | $1.50 \times 10^{-11}$ | $2.40 \times 10^{-10}$ | Yes |
| 2 | Chem: Lipophilicity (Neon `s2`) | $1.81 \times 10^{-14}$ | $3.25 \times 10^{-13}$ | Yes |
| 3 | Chem: Lipophilicity (Neon `s3`) | $1.78 \times 10^{-9}$ | $2.67 \times 10^{-8}$ | Yes |
| 4 | Chem: ESOL (Neon `s1`) | 0.010644 | 0.059446 | No |
| 5 | Chem: ESOL (Neon `s2`) | 0.009908 | 0.059446 | No |
| 6 | Chem: ESOL (Neon `s3`) | 0.006163 | 0.046708 | Yes |
| 7 | Chem: FreeSolv (Neon `s1`) | $1.92 \times 10^{-7}$ | 0.000002 ($2.50 \times 10^{-6}$) | Yes |
| 8 | Chem: FreeSolv (Neon `s2`) | $8.03 \times 10^{-8}$ | 0.000001 ($1.12 \times 10^{-6}$) | Yes |
| 9 | Chem: FreeSolv (Neon `s3`) | $3.89 \times 10^{-7}$ | 0.000005 ($4.67 \times 10^{-6}$) | Yes |
| 10 | Chem: Backbone-Only (Neon T4) | $7.08 \times 10^{-12}$ | $1.20 \times 10^{-10}$ | Yes |
| 11 | Chem: Permuted ESOL (Neon) | 0.005839 | 0.046708 | Yes |
| 12 | Chem: Permuted FreeSolv (Neon) | $8.58 \times 10^{-7}$ | 0.000009 ($9.44 \times 10^{-6}$) | Yes |
| 13 | Bio: GB1 (Neon `s1`) | 0.004699 | 0.042293 | Yes |
| 14 | Bio: GB1 (Neon `s2`) | 0.002360 | 0.023604 | Yes |
| 15 | Bio: SUMO1 (Neon `s1`) | 0.999508 | 1.000000 | No |
| 16 | Bio: SUMO1 (Neon `s2`) | 0.644581 | 1.000000 | No |
| 17 | Bio: avGFP (Neon `s1`) | 0.034791 | 0.104373 | No |
| 18 | Bio: avGFP (Neon `s2`) | 0.010523 | 0.059446 | No |

---

## Table S3. Detailed Chemistry Reference Baselines, 30-Eval Searches, and Upgraded Comparators

Complete comparison on the original MoleculeNet scaffold splits (`20261122`), combining historical 30-eval black-box searches (`chem_wsp/results/wb_matched_baselines.json`), same-information check-selected Ridge (`paper/jcim/v3/audit/chem_paired_checkselected.json`), and upgraded modern QSAR/GNN and constrained fine-tuning comparators (`paper/jcim/v3/audit/standard_baselines_and_ft.json`, `paper/jcim/v3/audit/upgraded_comparators.json`).

| Benchmark | Comparator | Evals | Sealed $r$ | Sealed RMSE | $D_{\mathrm{col}}$ (min preserved $r$) |
|---|---|---:|---:|---:|---|
| Lipophilicity | Base (`head[112]`) | 0 | 0.4995 | 1.509 | 0.000000 (1.000) |
| | 1D Affine Calibration | 0 | 0.4995 | 1.018 | 0.000000 (1.000) |
| | `bb_random_channel_30` (10-seed mean) | 30 | 0.5214 | 1.004 | 0.000000 (1.000) |
| | `bb_nelder_mead_top4_30` | 30 | 0.5340 | 0.996 | 0.000000 (1.000) |
| | `bb_coord_channel_30` | 29 | 0.5722 | 0.969 | 0.000000 (1.000) |
| | `bb_backbone_random_30` | 30 | 0.5130 | 1.514 | 0.001617 (—) |
| | Retro. Best Binary ECFP4 (RF / XGB / Ridge)^a | — | 0.5968 | 0.963 | N/A |
| | Historical `Ridge-199` / `Ridge-384` | — | 0.6060 / 0.6189 | 0.927 / 0.916 | 0.000000 (1.000) |
| | Check-Selected Ridge (`cls`, $\alpha=1$) | — | 0.6901 | 0.864 | 0.000000 (1.000) |
| | Rich ECFP4-Count + RDKit-2D Ridge | — | 0.6703 | 0.868 | N/A |
| | Rich ECFP4-Count + RDKit-2D LightGBM | — | 0.7565 | 0.762 | N/A |
| | **3-Seed D-MPNN (GNN)** | — | **0.7685** | **0.757** | N/A |
| | Masked `FT-Head` / `FT-Head-Reg` | — | 0.5465 / 0.5855 | 1.044 / 1.001 | 0.000000 (1.000) |
| | `FT-L2SP` ($\lambda=0.1$ / $\lambda=1.0$) | — | 0.7794 / 0.7590 | 0.741 / 0.776 | 0.0950 (0.284) / 0.0747 (0.398) |
| | Unconstrained `FT-Full` | — | 0.7549 | 0.818 | 0.0536 (0.045) |
| ESOL | Base (`-head[112]`) | 0 | 0.8551 | 1.594 | 0.000000 (1.000) |
| | `bb_random_channel_30` / `nelder_mead` / `coord` | 29–30 | 0.8840 / 0.8912 / 0.9046 | 1.397 / 1.338 / 1.298 | 0.000000 (1.000) |
| | Retro. Best Binary ECFP4^a | — | 0.8481 | 1.788 | N/A |
| | Historical `Ridge-199` / `Ridge-384` | — | 0.9304 / 0.9324 | 1.037 / 1.032 | 0.000000 (1.000) |
| | Check-Selected Ridge (`h_reg`, $\alpha=1$) / `cls` | — | 0.9112 / 0.9434 | 1.156 / 0.940 | 0.000000 (1.000) |
| | Rich ECFP4-Count + RDKit-2D Ridge / LightGBM | — | 0.9354 / 0.9528 | 1.184 / 0.933 | N/A |
| | **3-Seed D-MPNN (GNN)** | — | **0.9530** | **0.931** | N/A |
| | Masked `FT-Head` / `FT-Head-Reg` | — | 0.9349 / 0.9288 | 1.014 / 1.054 | 0.000000 (1.000) |
| | `FT-L2SP` ($\lambda=0.1$ / $\lambda=1.0$) | — | 0.9408 / 0.9407 | 0.983 / 0.979 | 0.0756 (0.205) / 0.0767 (0.205) |
| | Unconstrained `FT-Full` | — | 0.9373 | 1.001 | 0.0612 (0.209) |
| FreeSolv | Base (`-head[72]`) | 0 | 0.7074 | 21.243 | 0.000000 (1.000) |
| | 1D Affine Calibration | 0 | 0.7074 | 2.505 | 0.000000 (1.000) |
| | `bb_nelder_mead` / `coord` / `random_30` (10-seed mean) | 29–30 | 0.7249 / 0.7273 / 0.7504 | 2.433 / 2.392 / 2.327 | 0.000000 (1.000) |
| | Retro. Best Binary ECFP4^a | — | 0.8776 | 1.698 | N/A |
| | Historical `Ridge-199` / `Ridge-384` | — | 0.8943 / 0.9210 | 1.565 / 1.351 | 0.000000 (1.000) |
| | Check-Selected Ridge (`cls`, $\alpha=1$) / `h_reg` | — | 0.9136 / 0.9203 | 1.453 / 1.355 | 0.000000 (1.000) |
| | Rich ECFP4-Count + RDKit-2D Ridge / **LightGBM** | — | 0.8816 / **0.9548** | 1.656 / **1.092** | N/A |
| | 3-Seed D-MPNN (GNN) | — | 0.9215 | 1.416 | N/A |
| | Masked `FT-Head` / `FT-Head-Reg` | — | 0.7433 / 0.7357 | 2.888 / 2.888 | 0.000000 (1.000) |
| | `FT-L2SP` ($\lambda=0.1$ / $\lambda=1.0$) | — | 0.9202 / 0.9295 | 1.589 / 1.282 | 0.3906 (-0.257) / 0.4246 (-0.285) |
| | Unconstrained `FT-Full` | — | 0.8672 | 1.875 | 0.2853 (-0.110) |

*^a Each binary ECFP4 model family (Ridge, Random Forest, XGBoost) was hyperparameter-tuned on the check split; the "Retro. Best Binary ECFP4" rows report the retrospective best-of-family sealed $r$ across the three tuned families (Ridge 0.5968 on Lipophilicity, Ridge 0.8481 on ESOL, XGBoost 0.8776 on FreeSolv). Selecting the binary ECFP4 model family strictly on the check split yields equal or lower sealed $r$: 0.5968 (Ridge) on Lipophilicity, 0.8081 (XGBoost) on ESOL, and 0.8614 (Ridge) on FreeSolv (`standard_baselines_and_ft.json`).*

---

## Table S4. Unified Multi-Endpoint Model Verification and Cross-Benchmark Dead-Neuron OOD Audit

Both unified checkpoints graft experimental endpoints into the output slots of `ChemBERTa-77M-MTR` trained on constant pretraining targets (`ch 10` = $\log D_{7.4}$, `ch 11` = $\log S$, `ch 12` = $\Delta G_{\mathrm{hyd}}$; nonzero base output SDs 0.065–0.074) and reload through the Hugging Face encoder plus the documented regression wrapper (`1.67e-6` and `2.38e-6` max abs diff). Donor replicates (`s3` Lipo, `s2` ESOL, `s1` FreeSolv for `ZeroCol`; `s2` Lipo for `Bypass`) were selected post hoc from sealed replicate scores and are reported as deployment demonstrations rather than prospective holdout estimates. For `ZeroCol`, $D_{\mathrm{col,195}} = 0.000000$ (`mean_r = min_r = 1.000000`) holds to reported six-decimal precision on the correlation metric across the 195 designated active RDKit heads, while archived device-specific maximum absolute raw-unit prediction differences up to `0.000488` reflect float32 rounding across large-magnitude RDKit descriptors (CPU replay with a shared cached `[CLS]` feature matrix yields `0.0` raw off-head shift).

| Model Variant (Changed Params / $\ell_0$) | Sealed Benchmark | Slot | Sealed $r$ | Sealed RMSE | 195 Active Heads `mean_r` | 195 Active Heads `min_r` | Max Abs Diff (195 Heads) | $D_{\mathrm{col,195}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ChemBERTa-77M-WSP-Neon-ZeroCol`** | Lipophilicity (840 scaf) | 10 | 0.6405 | 0.895 | **1.000000** | **1.000000** | 0.000488 | **0.000000** |
| (1,161 params; 0.0331%) | ESOL (143 scaf) | 11 | 0.9254 | 1.081 | **1.000000** | **1.000000** | 0.000122 | **0.000000** |
| | FreeSolv (115 scaf) | 12 | 0.9013 | 1.502 | **1.000000** | **1.000000** | 0.000122 | **0.000000** |
| **`ChemBERTa-77M-WSP-Neon`** (Bypass) | Lipophilicity (840 scaf) | 10 | **0.6657** | **0.870** | 1.000000 | 1.000000 | 0.000488 | 0.000000 |
| (5,809 params; 0.1658%) | ESOL (143 scaf) | 11 | 0.9253 | 1.080 | 0.998594 | 0.947892 | 3.365417 | 0.001406 |
| | FreeSolv (115 scaf) | 12 | 0.9012 | 1.502 | 0.999017 | 0.905067 | 19.056274 | 0.000983 |

---

## Table S5. ChemBERTa Lipophilicity Tensor-Level Acid-Channel and Dead-Neuron Bypass Ablation

Direct tensor-level ablation on the 840 original sealed Lipophilicity compounds (840 singleton scaffold groups; `chem_acid_ablation.json`; SMARTS-partitioned into 63 carboxylic acids, 505 basic amines excluding acids, and 272 remaining SMARTS-neutral compounds; no experimental pKa measured; 2,000-draw paired scaffold-cluster bootstrap; `MSErr` denotes mean signed error [bias], not mean squared error). In `wb_c1_s3` and `wb_c1_s2`, the 3D pretrained carboxylic-acid row subspace (`ch 122/123/114`: `fr_COO`, `fr_COO2`, `fr_Al_COO`, orthogonalized to base MolLogP row `ch 112` and restricted for `wb_c1_s2` to the 376 non-bypass coordinates so the 8 bypass weights stay strictly fixed with `0.0` shift) carries **13.24%** (`16.9×` the 3D isotropic expectation $3/383 = 0.78\%$) and **20.86%** (`26.1×` the 3D isotropic expectation $3/375 = 0.80\%$) of active residual energy $\|\Delta w_{112}\|_2^2$, respectively. Removing that 3D subspace shifts sealed carboxylic-acid mean signed error (bias) from `+0.051` to `+0.965` on `wb_c1_s3` (acid MAE rises by `+0.1874`, pointwise 95% CI `[-0.0188, +0.3920]` spanning zero; full minus ablated $\Delta\mathrm{MAE} = -0.1874$ `[-0.3920, +0.0188]`) and from `+0.060` to `+0.878` on `wb_c1_s2` (acid MAE rises by `+0.2032`, pointwise 95% CI `[+0.0292, +0.3827]` excluding zero, overall $r$ drops by `-0.0217` `[-0.0447, -0.0017]`; full minus ablated $\Delta\mathrm{MAE} = -0.2032$ `[-0.3827, -0.0292]`, $\Delta r = +0.0217$ `[+0.0017, +0.0447]`) while leaving base and remaining SMARTS-neutral point-estimate MAEs nearly unchanged (no equivalence test performed). In a separate one-at-a-time ablation on `wb_c1_s2` (`full` vs `row112_only_minus_bypass`, conditional on the remaining retained edits), the 8-neuron dead-neuron ReLU-quad clamping bypass contributes $\Delta r = +0.0377$ `[+0.0171, +0.0592]` and acid $\Delta\mathrm{MAE} = -0.0849$ `[-0.1607, -0.0117]`. Note that while the acid subspace removes the class-level ionization offset, adding it to the calibrated anchor reduced within-acid Pearson $r$ (`-0.1840` `[-0.3138, -0.0776]` on `wb_c1_s3`; `-0.1504` `[-0.2576, -0.0574]` on `wb_c1_s2`). Complete bootstrap summary intervals (point estimates and 95% percentile bounds for all contrasts, including anchor-only comparisons) are archived in `chem_acid_ablation.json`.

| Run | Ablation Variant | Overall $r$ (RMSE) | Acids ($n=63$) MSErr / MAE | Bases ($n=505$) MSErr / MAE | Remaining SMARTS-neutral ($n=272$) MSErr / MAE |
|---|---|---:|---|---|---|
| `wb_c1_s3` | `full_edited` | 0.6405 (0.895) | +0.051 / 0.919 | +0.007 / 0.704 | -0.016 / 0.701 |
| `wb_c1_s3` | `minus_acid_subspace` | 0.6218 (0.914) | +0.965 / 1.107 | -0.039 / 0.703 | -0.025 / 0.691 |
| `wb_c1_s3` | `anchor_plus_acid_only` | 0.5340 (1.031) | -0.119 / 0.942 | -0.373 / 0.867 | -0.201 / 0.788 |
| `wb_c1_s3` | `anchor_only` | 0.4995 (1.046) | +0.794 / 0.974 | -0.420 / 0.883 | -0.210 / 0.781 |
| `wb_c1_s2` | `full_edited` | 0.6657 (0.870) | +0.060 / 0.843 | +0.004 / 0.684 | +0.019 / 0.682 |
| `wb_c1_s2` | `minus_acid_subspace` (bypass fixed) | 0.6439 (0.893) | +0.878 / 1.046 | -0.035 / 0.684 | +0.012 / 0.675 |
| `wb_c1_s2` | `anchor_plus_acid_only` | 0.5373 (1.003) | +0.062 / 0.898 | -0.278 / 0.839 | -0.123 / 0.781 |
| `wb_c1_s2` | `anchor_only` | 0.4995 (1.024) | +0.880 / 1.032 | -0.318 / 0.850 | -0.131 / 0.772 |
| `wb_c1_s2` | `row112_only_minus_bypass` | 0.6279 (0.910) | +0.234 / 0.928 | -0.015 / 0.710 | -0.047 / 0.729 |

---

## Table S6. 24-Split ESM-2-8M Resumed-Run Replication Ledger and Sensitivity Checks

All 24 runs outlined in the dated local analysis plan (`paper/jcim/v3/audit/NEON_MULTISPLIT_PLAN_2026-11-25.md`; a local dated document rather than an independently timestamped external preregistration) (`wbm_{gb1,gfp,sumo1}_01..08`, split seeds `20261201`–`20261208`, Gemini 4 Neon at high reasoning effort) experienced an early host interruption and were resumed in place with neutral prompts — a disclosed operational deviation from the local plan's ≥6-run halt/fail clause (`line 25`, under whose counterfactual literal failed-run fallback all 24 runs would score at base-model predictions with mean $\Delta\rho = 0.000$ vs unedited). All 24 resumed runs completed with submissions and ledgers marked valid in the scored export (`neon_multisplit_results.json`, `upgraded_comparators.json`; assay key `gfp` in JSON exports corresponds to `avGFP` below). Because the eight 20% splits per assay reuse residue positions — sharing 1–4 of 11 sealed positions per pair on GB1 (mean 2.04, 18.5%), 1–8 of 19 on SUMO1 (mean 3.89, 20.5%), and 5–14 of 46 on avGFP (mean 8.82, 19.2%) — ordinary paired $t$-intervals (df = 7) and Holm adjustments reported in Table 6 do not adjust for cross-split correlation and serve as nominal repeated-split sensitivity summaries. `GroupCV Sub61` and `GroupCV 320` use 5-fold position-grouped CV over $\alpha \in 10^{-5}\text{–}10^7$ (25 log points; `GroupCV 320` hit the lower edge $\alpha = 10^{-5}$ on 2/8 GB1 splits).

| Run ID | Assay | Split Seed | Evals (`t`/`c`) | Changed Params ($\ell_0$) | Enc? | Unedited $\rho$ | Orig Sub61 | GroupCV Sub61 | GroupCV 320 | Neon $\rho$ | $\Delta$ vs CV-Sub61 | $\Delta$ vs Unedited |
|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `wbm_gb1_01` | GB1 | 20261201 | 6 (5/1) | 6,400 (0.085%) | No | -0.0051 | 0.2041 | 0.2041 | 0.4575 | 0.2299 | +0.0258 | +0.2349 |
| `wbm_gb1_02` | GB1 | 20261202 | 9 (4/5) | 6,400 (0.085%) | No | 0.2562 | -0.1886 | 0.1823 | 0.5473 | 0.2671 | +0.0848 | +0.0109 |
| `wbm_gb1_03` | GB1 | 20261203 | 12 (7/5) | 6,400 (0.085%) | No | 0.0146 | 0.2212 | 0.1470 | 0.2908 | 0.1770 | +0.0300 | +0.1624 |
| `wbm_gb1_04` | GB1 | 20261204 | 10 (7/3) | 6,721 (0.089%) | No | 0.0879 | 0.3737 | 0.2194 | 0.3790 | 0.4097 | +0.1903 | +0.3218 |
| `wbm_gb1_05` | GB1 | 20261205 | 8 (7/1) | 6,722 (0.089%) | No | 0.2565 | 0.4368 | 0.5682 | 0.3447 | 0.5285 | -0.0397 | +0.2720 |
| `wbm_gb1_06` | GB1 | 20261206 | 5 (3/2) | 6,400 (0.085%) | No | 0.2265 | 0.5415 | 0.5384 | 0.2669 | 0.5775 | +0.0390 | +0.3510 |
| `wbm_gb1_07` | GB1 | 20261207 | 7 (6/1) | 6,400 (0.085%) | No | 0.2591 | 0.4102 | 0.4511 | 0.6625 | 0.6181 | +0.1670 | +0.3591 |
| `wbm_gb1_08` | GB1 | 20261208 | 9 (6/3) | 6,400 (0.085%) | No | 0.1111 | 0.6521 | 0.6407 | 0.1415 | 0.6131 | -0.0277 | +0.5020 |
| `wbm_gfp_01` | avGFP | 20261201 | 8 (3/5) | 6,400 (0.085%) | No | -0.0444 | 0.4279 | 0.4265 | 0.3917 | 0.1679 | -0.2586 | +0.2123 |
| `wbm_gfp_02` | avGFP | 20261202 | 17 (13/4) | 6,400 (0.085%) | No | 0.1096 | 0.2323 | 0.2520 | 0.2565 | 0.2097 | -0.0423 | +0.1001 |
| `wbm_gfp_03` | avGFP | 20261203 | 9 (5/4) | 6,400 (0.085%) | No | 0.0149 | 0.2639 | 0.2639 | 0.2769 | 0.1478 | -0.1161 | +0.1329 |
| `wbm_gfp_04` | avGFP | 20261204 | 19 (14/5) | 418,239 (5.559%) | Yes | 0.0779 | 0.3079 | 0.3091 | 0.3806 | 0.2058 | -0.1033 | +0.1279 |
| `wbm_gfp_05` | avGFP | 20261205 | 9 (6/3) | 6,400 (0.085%) | No | 0.0768 | 0.4426 | 0.4357 | 0.4622 | 0.4169 | -0.0188 | +0.3401 |
| `wbm_gfp_06` | avGFP | 20261206 | 8 (6/2) | 6,400 (0.085%) | No | -0.0919 | 0.1740 | 0.1300 | 0.2981 | 0.0581 | -0.0719 | +0.1500 |
| `wbm_gfp_07` | avGFP | 20261207 | 3 (2/1) | 6,400 (0.085%) | No | 0.0285 | 0.1744 | 0.1635 | 0.2590 | 0.0626 | -0.1009 | +0.0341 |
| `wbm_gfp_08` | avGFP | 20261208 | 4 (3/1) | 6,400 (0.085%) | No | 0.0383 | 0.2658 | 0.3021 | 0.2998 | 0.0289 | -0.2732 | -0.0094 |
| `wbm_sumo1_01` | SUMO1 | 20261201 | 29 (24/5) | 660 (0.009%) | Yes | 0.1949 | 0.2656 | 0.3256 | 0.3813 | 0.2178 | -0.1078 | +0.0230 |
| `wbm_sumo1_02` | SUMO1 | 20261202 | 13 (9/4) | 343 (0.005%) | No | 0.4100 | 0.3596 | 0.3315 | 0.3359 | 0.4096 | +0.0781 | -0.0003 |
| `wbm_sumo1_03` | SUMO1 | 20261203 | 7 (4/3) | 6,721 (0.089%) | No | 0.2356 | 0.1711 | 0.1929 | 0.1208 | 0.1917 | -0.0011 | -0.0439 |
| `wbm_sumo1_04` | SUMO1 | 20261204 | 23 (19/4) | 741 (0.010%) | No | 0.2223 | 0.3734 | 0.3271 | 0.2726 | 0.3014 | -0.0256 | +0.0791 |
| `wbm_sumo1_05` | SUMO1 | 20261205 | 18 (15/3) | 417,279 (5.547%) | Yes | 0.2016 | 0.5135 | 0.5398 | 0.5011 | 0.2875 | -0.2523 | +0.0860 |
| `wbm_sumo1_06` | SUMO1 | 20261206 | 11 (8/3) | 6,400 (0.085%) | No | 0.3383 | 0.4455 | 0.4361 | 0.4873 | 0.3968 | -0.0393 | +0.0585 |
| `wbm_sumo1_07` | SUMO1 | 20261207 | 7 (6/1) | 314,559 (4.181%) | Yes | 0.3613 | 0.3108 | 0.4728 | 0.4047 | 0.3227 | -0.1501 | -0.0386 |
| `wbm_sumo1_08` | SUMO1 | 20261208 | 5 (4/1) | 6,722 (0.089%) | No | 0.3076 | 0.2788 | 0.2788 | 0.1633 | 0.2661 | -0.0128 | -0.0415 |

**Observational Subgroup Sensitivity Summary (`multisplit_sensitivity.json`; non-randomized and confounded by completion status and assay mix):**
- **Unsteered ($n=7$: 3 GB1, 3 avGFP, 1 SUMO1; mean 10.6 evals) vs. Rate-Limit-Steered ($n=17$: 5 GB1, 5 avGFP, 7 SUMO1; mean 10.7 evals):** Pooled mean $\Delta\rho$ vs Orig Sub61 was `-0.072` (unsteered) vs `-0.002` (steered), reversing vs Unedited to `+0.202` (unsteered) vs `+0.118` (steered). Within-assay unsteered vs steered means (vs Orig Sub61 / vs Unedited): GB1 `-0.016` vs `+0.163` / `+0.329` vs `+0.246`; avGFP `-0.159` vs `-0.103` / `+0.158` vs `+0.123`; SUMO1 `+0.021` vs `-0.049` / `-0.044` vs `+0.024`.
- **Eval-count correlation across all 24 runs:** Spearman $\rho(\text{evals}, \Delta\rho \text{ vs Sub61}) = -0.133$ ($p = 0.535$); vs Unedited $\rho = +0.024$ ($p = 0.911$; within SUMO1 alone, $\rho = +0.743$, uncorrected $p = 0.035$).
- **Encoder-touching ($n=4$, occurring solely on avGFP and SUMO1: `wbm_gfp_04`, `wbm_sumo1_01/05/07`) vs. `lm_head`-only ($n=20$):** Mean $\Delta\rho$ vs Orig Sub61 was `-0.091` (encoder-touching) vs `-0.009` (`lm_head`-only); vs Unedited was `+0.050` vs `+0.161`.

---

## Table S7. Scored Summaries for the 12 Daemon-Mediated Phase-2 and Phase-3 Neon Runs

All 12 daemon-mediated Neon runs (ESM-2-35M scale check, six fresh chemistry scaffold splits, three new ProteinGym families, and two exact permutation controls; four additional archival Opus rows in `phase2_results.json` sit outside the single-editor Neon cohort) executed under localhost HTTP daemon mediation (`meter_daemon.py` on `127.0.0.1:28741`, full-access client processes with zero sealed filesystem paths in the constructed workspace) with Gemini 4 Neon at high reasoning effort (`phase2_results.json`, `phase3_results.json`, `upgraded_comparators.json`). Biological collateral in Phases 2 and 3 used 25 evenly spaced reference positions per protein (`np.linspace`) and their corresponding 270-position (3,952-mutation) complement (`build_phase2_packages.py`, `build_phase3_packages.py`, `score_phase2.py`, `score_phase3.py`). GroupCV Ridge used 25 $\alpha$ values in $10^{-5}\text{–}10^7$ for `wbm35m_neon_gb1_s1` (`h480` = 541 total inputs, hitting the lower edge $\alpha = 10^{-5}$) and 19 $\alpha$ values in $10^{-2}\text{–}10^7$ for the four Phase-3 ESM-2-8M runs (`h320` = 381 total inputs).

| Run ID | Domain / Model / Task (Seed) | Scrambled? | Evals (`t`/`c`) | $\ell_0$ (%) | Unedited | Retro. Best ECFP4 / Mean-Sub^b | Check-Sel / GroupCV Ridge | Edited Metric ($\Delta$ [95% CI]) | Collateral ($D_{\mathrm{col}}$) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `wbm35m_neon_gb1_s1` | Bio / ESM-2-35M / GB1 (`20261122`) | No | 17 (12/5) | 0.030% | 0.5175 | 0.6199 (mean-sub) | 0.7644 (`Sub61`) / 0.3236 (`h480`) | **0.7678** (+0.2503 [+0.107, +0.397]) | **0.0007 ref / 0.0110 comp** |
| `wbc_lipo_s201` | Chem / 77M-MTR / Lipo (`20261301`) | No | 11 (6/5) | 0.044% | 0.4193 | 0.6961 (ECFP4) | 0.7203 (`cls`) | 0.6216 (+0.2023 [+0.1085, +0.2945]) | 0.000000 (`min_r=1.000`) |
| `wbc_lipo_s202` | Chem / 77M-MTR / Lipo (`20261302`) | No | 11 (6/5) | 0.044% | 0.5302 | 0.6482 (ECFP4) | 0.7163 (`cls`) | 0.6919 (+0.1617 [+0.0749, +0.2518]) | 0.000000 (`min_r=1.000`) |
| `wbc_esol_s201` | Chem / 77M-MTR / ESOL (`20261301`) | No | 9 (4/5) | 0.011% | 0.8736 | 0.7377 (ECFP4) | 0.9531 (`cls`) | 0.9137 (+0.0401 [+0.0122, +0.0959]) | 0.000000 (`min_r=1.000`) |
| `wbc_esol_s202` | Chem / 77M-MTR / ESOL (`20261302`) | No | 5 (4/1) | 0.011% | 0.8716 | 0.7711 (ECFP4) | 0.9461 (`cls`) | 0.9277 (+0.0562 [+0.0188, +0.1229]) | 0.000000 (`min_r=1.000`) |
| `wbc_free_s201` | Chem / 77M-MTR / FreeSolv (`20261301`) | No | 11 (6/5) | 0.011% | 0.8386 | 0.7834 (ECFP4) | 0.8814 (`cls`) | **0.9126** (+0.0739 [+0.0264, +0.1670]) | 0.000000 (`min_r=1.000`) |
| `wbc_free_s202` | Chem / 77M-MTR / FreeSolv (`20261302`) | No | 8 (3/5) | 0.011% | 0.8016 | 0.8305 (ECFP4) | 0.9226 (`cls`) | 0.8876 (+0.0860 [+0.0475, +0.1329]) | 0.000000 (`min_r=1.000`) |
| `wbc_shuf_lipo`^a | Chem / 77M-MTR / Lipo (`20261122`) | **Channels (`112->95`)** | 7 (2/5) | 0.011% | 0.4995 | 0.5968 (ECFP4) | 0.6902 (`cls`) | 0.6022 (+0.1027 [+0.0500, +0.1514]) | 0.000000 (`min_r=1.000`) |
| `wbm_ccdb_01` | Bio / ESM-2-8M / CCDB (`20261301`) | No | 11 (6/5) | 0.085% | -0.2185 | 0.0774 (mean-sub) | 0.1115 (`Sub61`) / 0.5843 (`h320`) | 0.3776 (+0.5961 [+0.1332, +0.9648]) | 0.0000 ref / **0.4131** comp |
| `wbm_nud15_01` | Bio / ESM-2-8M / NUD15 (`20261301`) | No | 28 (23/5) | 0.085% | 0.2651 | 0.2929 (mean-sub) | 0.4799 (`Sub61`) / 0.3842 (`h320`) | 0.3919 (+0.1268 [-0.0271, +0.2920]) | 0.0141 ref / 0.0414 comp |
| `wbm_esta_01` | Bio / ESM-2-8M / ESTA (`20261301`) | No | 10 (6/4) | 0.099% | 0.0892 | 0.0881 (mean-sub) | 0.3418 (`Sub61`) / 0.2748 (`h320`) | 0.1307 (+0.0414 [-0.0721, +0.1595]) | 0.0009 ref / 0.0143 comp |
| `wbm_shuf_gb1` | Bio / ESM-2-8M / GB1 (`20261122`) | **Vocab (20 AAs)** | 22 (17/5) | 0.089% | 0.5700 | 0.6988 (mean-sub) | 0.7502 (`Sub61`) / 0.3595 (`h320`) | **0.8074** (+0.2374 [+0.1233, +0.3857]) | 0.0002 ref / 0.0114 comp |

*^a `wbc_shuf_lipo` was the single flagged Phase-3 run, recording one benign literal rule-5 breach (five `Read` calls on that agent's own harness stdout logs; zero external or sealed data). Under seed `20261399`, channel 112 relocated to 95 while one non-target index (channel 193) remained fixed. Because the private workspace specification (`TASK.md`) named target channel 95, this control tests memorized channel-index shortcuts rather than blind target discovery.*

*^b Chemistry ECFP4 entries report the retrospective best-of-family sealed $r$ across check-tuned Ridge and 250-tree XGBoost (`score_phase3.py`, `phase3_results.json`). Strict check-set ECFP4 family selection (exported directly in `phase3_results.json`) yields 0.6598 (`wbc_lipo_s201`, Ridge), 0.6482 (`wbc_lipo_s202`, Ridge), 0.7341 (`wbc_esol_s201`, XGB), 0.7711 (`wbc_esol_s202`, XGB), 0.7834 (`wbc_free_s201`, XGB), 0.8049 (`wbc_free_s202`, XGB), and 0.5968 (`wbc_shuf_lipo`, Ridge), leaving all Neon-vs-ECFP4 win/loss outcomes unchanged (5/6 fresh splits; 8/9 across all seeds).*

---
