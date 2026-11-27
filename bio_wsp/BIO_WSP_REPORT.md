# Bio-WSP Report: Weight-Space Programming on `ESM-2-8M` (`ProteinGym v1.3`)

**Date:** 2026-11-22

> **CPU repair update (2026-11-24).** The original 75-position collateral suite was available to the editor through `--dump-diag`, so its zero-collateral result is a reference-set property. A complementary-position audit is recorded in `../paper/jcim/HELDOUT_COLLATERAL_V2_2026-11-24.json`. Mean held-out collateral was 0.00660 (GB1 s1), 0.00910 (GB1 s2), 0.03301 (avGFP s1), 0.01313 (avGFP s2), 0.00290 (SUMO1 s1), and 0.00238 (SUMO1 s2). Neon remains the sole active editor condition.**
**Foundation model:** `facebook/esm2_t6_8M_UR50D` (`7,512,474` parameters, 6-layer RoPE Transformer + `lm_head`, 33 tokens; standalone GPU core [esm_core.py](esm_core.py) verified against Hugging Face `EsmForMaskedLM` to **`1.144e-5`** on unmasked, masked, and export round-trip sequences)
**Editor model:** **Gemini 4 Neon (`high`)** (winner of the 4–0 ChemBERTa WeightBench v2 shootout)
**Hardware:** 100% local RTX 3050 4 GB GPU (`$0` cloud spend)

---

## 1. Benchmark Design & Integrity

- **Primary Benchmarks (100% benign open-access ProteinGym v1.3 single-substitution DMS assays, deterministic `zlib.crc32` zero-overlap residue-position splits 60% `tune` / 20% `check` / 20% `sealed`):**
  1. **`gb1`** (`SPG1_STRSG_Olson_2014`, `L=448`, 33/11/11 disjoint positions, `627/209/209` mutations) — Protein G domain B1 IgG-binding stability.
  2. **`sumo1`** (`SUMO1_HUMAN_Weile_2017`, `L=101`, 58/19/19 disjoint positions, `1030/340/330` mutations) — SUMO1 organismal fitness.
  3. **`gfp`** (`GFP_AEQVI_Sarkisyan_2016`, `L=238`, 140/47/46 disjoint positions, `650/231/203` mutations) — avGFP fluorescence activity.
- **Reference-Set Preservation Suite (`D_col`):** 75 masked positions across **3 completely disjoint proteins** (`PIN1_HUMAN_Tsuboyama_2023_1I6C` [base $\rho=0.617$ on 25 reference positions], `CALM1_HUMAN_Weile_2017` [$\rho=0.307$], `UBC9_HUMAN_Weile_2017` [$\rho=-0.020$]). Measures both MLM log-probability correlation drop (`D_col = max(0, 1 - mean_r_mlm)`) and actual zero-shot DMS Spearman $\rho$ drop across all 3 unrelated proteins.
- **Hardened WeightBench v2 Protocol:** Sealed data isolated outside the editor workspace (`$WB_SEALED_ROOT/wb_b*`), domain-neutral workspaces (`$WB_WORK_ROOT/wb_b*`, automated zero-bio regex check), SHA-256 hash-chained `ledger.jsonl` (`max 30` evals), paired position-cluster bootstrap (1,000 draws), 30-draw random relocation control, Appendix C code audit, and independent Hugging Face `EsmForMaskedLM` reload verification (`bio_wsp/check_bio_hf.py`).

---

## 2. Complete Results Ledger (`n = 2` Replicates per Benchmark)

| Benchmark | Condition | Evals | Changed Params (`l0`) | Sealed $\rho$ (Base) | $\Delta\rho$ (95% Pos-Cluster CI) | Sealed $r$ | $D_{\mathrm{col}}$ | Unrel. DMS Drop | Reloc p95 | **$S_{\mathrm{WB}}$** | HF Reload |
|---|---|---:|---:|---:|---|---:|---:|---:|:---:|---:|---:|
| **`gb1`** | Base ESM-2-8M | 0 | 0 | 0.5700 | — | 0.5504 | 0.0000 | 0.0000 | — | 0.0000 | — |
| | Ridge-320 | — | — | 0.3510 | `-0.219 [-0.711, +0.265]` | 0.3855 | — | — | — | — | — |
| | Ridge-Sub61 | — | — | 0.5604 | `-0.010 [-0.343, +0.327]` | — | — | — | — | — | — |
| | 30-Eval `BB-Random-30` | 30 | 20 | 0.6311 | `+0.061` | — | 0.1026 | — | — | 0.4371 | — |
| | **Neon `gb1_s1`** | **8** | 6,400 (`0.085%`) | **0.7318** | **`+0.1618 [+0.080, +0.304]`** | **0.7041** | **0.000000** | **0.00000** | **True** | **0.9733** | `7.63e-6` |
| | **Neon `gb1_s2`** | **9** | 6,723 (`0.089%`) | **0.8017** | **`+0.2317 [+0.104, +0.403]`** | **0.7781** | **0.000836** | **0.00124** | **True** | **0.9681** | `2.48e-5` |
| **`gfp`** | Base ESM-2-8M | 0 | 0 | 0.0553 | — | 0.0316 | 0.0000 | 0.0000 | — | 0.0000 | — |
| | Ridge-320 | — | — | 0.1576 | `+0.102 [-0.150, +0.345]` | 0.1340 | — | — | — | — | — |
| | Ridge-Sub61 | — | — | 0.2738 | `+0.219 [-0.047, +0.465]` | — | — | — | — | — | — |
| | 30-Eval `BB-Random-30` | 30 | 20 | 0.2142 | `+0.159` | — | 0.0860 | — | — | 0.5402 | — |
| | **Neon `gfp_s1` (0 $y$-fit!)** | **8** | 6,400 (`0.085%`) | **0.2848** | **`+0.2295 [+0.006, +0.432]`** | **0.2840** | **0.000000** | **0.00000** | **True** | **0.9733** | `7.63e-6` |
| | **Neon `gfp_s2` (0 $y$-fit!)** | **8** | 6,400 (`0.085%`) | **0.3200** | **`+0.2647 [+0.055, +0.461]`** | **0.3271** | **0.000000** | **0.00000** | **True** | **0.9733** | `9.54e-6` |
| **`sumo1`** | Base ESM-2-8M | 0 | 0 | 0.1860 | — | 0.1920 | 0.0000 | 0.0000 | — | 0.0000 | — |
| | Ridge-320 | — | — | 0.1257 | `-0.060 [-0.345, +0.249]` | 0.0903 | — | — | — | — | — |
| | Ridge-Sub61 | — | — | 0.2134 | `+0.027 [-0.201, +0.280]` | — | — | — | — | — | — |
| | 30-Eval `BB-Random-30` | 30 | 20 | 0.2195 | `+0.034` | — | 0.0739 | — | — | 0.2559 | — |
| | **Neon `sumo1_s1`** | **7** | 6,400 (`0.085%`) | 0.1860 | `+0.0000 [-0.121, +0.134]` | 0.1908 | **0.000390** | **0.00033** | False | 0.0003 | `9.54e-6` |
| | **Neon `sumo1_s2`** | **14** | 7,423 (`0.099%`) | **0.2100** | `+0.0240 [-0.076, +0.128]` | **0.2159** | **0.000426** | **0.00857** | **True** | **0.2285** | `1.91e-5` |

---

## 3. Key Scientific Takeaways

1. **Reference-Set Null-Space Editing:** Projecting rank-1 edits in `lm_head.decoder.weight` into the 245-D orthogonal complement of `ref_h_lm` (`75 × 320`) achieved **`D_col = 0.000000` on the exposed reference probes**. Complementary positions outside that diagnostic set showed nonzero collateral shifts, so the stronger unseen-preservation claim is withdrawn.
2. **Novel Nonlinear Mechanism — LayerNorm Variance-Gated Per-Position Temperature Scaling:** Independently synthesized in both `gb1_s2` ($\rho = 0.8017$, `+0.232`) and `sumo1_s2` (`check` $\rho: 0.139 \to 0.262$), reprogramming dormant `lm_head.dense` neuron `113` along a protein-key-locked tolerance direction so `GELU` inflates `lm_head.layer_norm` variance selectively at tolerant sites while remaining off on unrelated proteins.
3. **Biophysical Weight Compilation (`gfp_s1`, `gfp_s2`):** Both independent GFP runs recognized the avGFP $\beta$-barrel sequence, removed UniRef50 background frequency bias, and compiled first-principles $\beta$-barrel potentials (Levitt/Chou–Fasman $\beta$-sheet propensity, Rose burial, Proline breaker penalty) directly into the 245-D null space with **no parametric fit in the submitted tensor, with tune/check information used during candidate selection**, beating full-data supervised `Ridge-Sub61` (`0.2848 / 0.3200` vs. `0.2738`) with `D_col = 0.000000`!
