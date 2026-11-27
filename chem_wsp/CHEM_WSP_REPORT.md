# ChemBERTa-WSP: Weight-Space Programming on an Open-Access Chemistry Foundation Model

> **Active-paper scope (2026-11-24).** Neon is the sole active editor condition. Opus and other editor runs remain archival. Claims of editor superiority, exact collateral preservation, and budget-matched superiority require the CPU repair analyses before they can be retained.

**Date:** 2026-11-22
**Active editor model:** Gemini 4 Neon (`high`) for the active paper. Earlier Sol and Opus outputs remain archival.
**Frozen foundation model:** `DeepChem/ChemBERTa-77M-MTR` (3,504,968 parameters; 3-layer RoBERTa; `H=384`, 12 attention heads, FFN `464`, 600 SMILES tokens, 199 pretrained RDKit physicochemical regression heads with `ReLU` activation and stored `norm_mean`/`norm_std`)
**Compute:** 100% local RTX 3050 4 GB GPU (`$0` cloud GPU spend). Independent Hugging Face verification runs via `chem_wsp/check_hf_checkpoint.py`.

> **Publication manuscript & verified ledgers:** See [../paper/cbc/CBC_Manuscript.md](../paper/cbc/CBC_Manuscript.md), [../paper/cbc/CBC_Supporting_Information.md](../paper/cbc/CBC_Supporting_Information.md), and [../paper/jcim/v3/audit/extracted_numbers.json](../paper/jcim/v3/audit/extracted_numbers.json).

---

## 1. Why We Pivoted from LNPDB/LiON to ChemBERTa-77M-MTR

Our completed LiON/LNPDB WSP study (`results/lion_wsp_v1`, `results/lion_wsp_multi_v1`, `SOL_WSP_XHIGH_CONTINUATION_2026-11-22.md`) established clean bounded evidence on LNP formulations, but surfaced four structural bottlenecks that made LNPDB a poor primary testbed for foundation-model weight-space programming:

1. **Data & normalization pathology:** `LNPDB.csv` uses within-unit oracle z-scoring and mixes raw physical readouts (diameter in nm, hemolysis %, Spikevax-relative luminescence) with placeholder vendor rows.
2. **Near-zero base-model signal on unseen studies:** Released LiON checkpoints started at holdout $r = 0.001$ (`BL_2023`), $0.148$ (`LM_2019`), and $0.055$ (`ZC_2023`) with negative $R^2$ — leaving almost no pretrained circuit to repair.
3. **Bio-safety refusals stripped chemistry semantics:** Frontier LLMs refused to optimize LNP delivery models under real feature names, forcing `--neutral` anonymization and blinding the editor to chemistry.
4. **No foundation-model structure:** LiON is a 383K-param supervised MPNN trained on ~15K rows; no LLM session ever edited its encoder.

**`DeepChem/ChemBERTa-77M-MTR` on MoleculeNet physical chemistry** resolves every bottleneck:
- Real 3.5M-parameter transformer foundation model pretrained on **77 million PubChem SMILES** across **199 RDKit descriptors** (`140` heads mapped at $r \ge 0.85$, including `MolLogP`, `MolWt`, `ExactMolWt`, `TPSA`, `NumRotatableBonds`, `NumHDonors`, `NumHAcceptors`, `fr_COO`, `fr_sulfonamd`, `fr_NH0/1/2`).
- Clean, open-access, physically unit-bearing benchmarks with strict **zero-overlap Bemis-Murcko scaffold splits** (`lipophilicity`, `esol`, `freesolv`).
- **Zero refusals** under real chemistry semantics across every run.
- **Exact parity verified:** Pure-PyTorch GPU engine (`model_core.py`) matches `transformers.AutoModel` to `2.98e-7` (CPU) and `8.48e-7` (GPU); `ExactChemBertaTokenizer` matches `AutoTokenizer` bit-for-bit across all 5,970 molecules; edited checkpoints reload through the Hugging Face encoder and the project regression wrapper (`< 6e-6` max abs diff).

---

## 2. Study Design & Pre-Registered Controls

Three frozen benchmarks (all SHA-256 hashed in `results/chem_wsp_<task>_v1/FREEZE.json`):
1. **`lipophilicity`** ($n = 4{,}200$, experimental $\log D_{7.4}$; `728 / 840 / 840` disjoint Murcko scaffolds; target `head[112]` = `MolLogP`, base $r = 0.4995$, $\text{RMSE} = 1.509$). Real physical-chemistry failure mode: neutral `MolLogP` systematically overpredicts carboxylic acids ($n=465$) by **`+1.83` log units** at physiological pH 7.4.
2. **`esol`** ($n = 1{,}128$, Delaney experimental aqueous solubility $\log S$; `273 / 168 / 143` disjoint Murcko scaffolds; target `head[112]`, base sign-aligned `-MolLogP` $r = 0.8551$, $\text{RMSE} = 1.594$).
3. **`freesolv`** ($n = 642$, SAMPL experimental hydration free energy $\Delta G_{\text{hyd}}$; `176 / 91 / 115` disjoint Murcko scaffolds; target `head[72]`, base sign-aligned `-TPSA` $r = 0.7074$, $\text{RMSE} = 21.243$).

### Experimental Regimes (`cx/gpt-6.2-sol`)
- **`zeroshot` (0 experimental labels):** Pure physical-chemistry weight compilation using only pretrained weights, mapped 199-head metadata, and unlabeled probe SMILES. Calibrated against a few-shot Ridge curve ($k = 10..500$ wet-lab molecules).
- **`zeroshot --decoy` (semantic negative control):** Same 0-label setup, but all 199 head names anonymized to `head_0..head_198`.
- **`feedback` (whole-model WSP):** Access to `tune` residual diagnostics (12 functional groups, 199 MTR heads, 384 `reg.dense` units, SMILES tokens) and at most 5 metered `check` evaluations; all 59 float tensors editable.
- **`backbone_only` (transformer-backbone WSP, `run_wsp_backbone.py`):** Locks `regression.out_proj`, `norm_mean`, and `norm_std`, forcing edits strictly inside the 3-layer RoBERTa transformer (`word_embeddings`, attention Q/K/V/O, MLP layers, LayerNorms) and/or `regression.dense`.

### Integrity Gates & Transparent Controls
- **Exact replay:** Every submitted model must reproduce bit-for-bit (`submitted_weights_sha256`).
- **HF encoder and wrapper reload:** Every edited checkpoint exported to `checkpoints/s*/` was verified through the Hugging Face encoder plus the project regression wrapper (`chem_wsp/check_hf_checkpoint.py`).
- **Preservation metric:** Mean Pearson $r$ across the **other 198 pretrained RDKit descriptor heads** on sealed molecules.
- **Statistical decision rule:** Paired **scaffold-cluster bootstrap** (1,000 draws over Murcko scaffolds) + row-paired bootstrap (2,000 draws). `PASS` requires strictly positive $\Delta r$ CI **and** strictly negative $\Delta \text{RMSE}$ CI vs. the sign-aligned unedited foundation model.
- **Matched controls:** `affine_calibration`, `greedy_unit_ablation`, `ridge_199_mtr_heads`, `ridge_reg_dense_384`, `few_shot_ridge_199_curve`, and 50-draw `random_relocation`.

---

## 3. Key Findings So Far (Updated Live)

*(Weight-geometry & functional-group metrics are in [results/mechanistic_analysis.json](results/mechanistic_analysis.json); full active Neon tables are in [../paper/cbc/CBC_Manuscript.md](../paper/cbc/CBC_Manuscript.md).)*

1. **Zero-shot physical-chemistry weight compilation works directly in neural weights (`esol` & `freesolv`):**
   - **`esol` (`k = 0` labels):** `cx/gpt-6.2-sol` compiled Delaney's ESOL solubility relationship directly into `regression.out_proj[112]`: `s1` reached sealed $r = 0.8850$ (`+0.0299 [+0.011, +0.074]`), and `s3` reached **$r = 0.8899$ (`+0.0348 [+0.017, +0.071]`) and $\text{RMSE} = 1.307$ (`-0.287`)**, beating 25-shot Ridge ($r = 0.835$, $\text{RMSE} = 1.973$) and matching 100-shot Ridge RMSE ($1.305$) with zero wet-lab labels and `1.0000` preservation of all 198 other heads. Weight-space cosine alignment with the full 673-molecule Ridge solution in 384-d `out_proj[112]` space reached **`cos(w, Ridge199) = +0.717`** (`s1`) and **`+0.709`** (`s3`) with zero data.
   - **`freesolv` (`k = 0` labels):** `s3` (the 1 session completed before Codex hit HTTP 503 cooldown) compiled `3.5 − 0.3·TPSA + 0.5·MolLogP + 0.03·MolMR − 4.0·fr_benzene` in a single edit, raising sealed $r$ from `0.7074 → 0.7763` (`+0.0690`), Spearman $\rho$ from `0.7314 → 0.8030`, and dropping RMSE from `21.243 → 4.398` — beating 50-shot Ridge ($r = 0.772$) with 0 labels.
   - **Transparent failure mode (`esol zeroshot s2`):** Calling `combine_heads` twice referencing `head[112]` without `reset` double-negated the overwritten target head ($r = -0.8546$, `cos(w, -MolLogP) = -0.9964`). Kept in the counted denominator.
2. **Autonomous weight-space reading + programming under anonymized heads (`esol zeroshot --decoy`):**
   - When all 199 head names were erased (`head_0..head_198`), `cx/gpt-6.2-sol` used `norm_mean`/`norm_std` and unlabeled probe SMILES (`ethanol`, `aspirin`, `glucose`, etc.) to **reverse-engineer `head[5]`/`head[7]` as Molecular Weight (`MolWt`/`ExactMolWt`)**, then compiled `0.16 − 1.5·head[112] − 0.0062·MW`. All **3 of 3** decoy sessions strictly improved sealed $r$ (`+0.009` to `+0.021`, `cos(w, Ridge199) = +0.695..+0.708`), while remaining below the named-semantics `zeroshot` runs (`+0.030` to `+0.035`, RMSE `1.307` vs `2.42–2.54`) because subtle heads (`NumRotatableBonds`, `TPSA`, `fr_COO`) were harder to locate blind.
3. **Feedback-guided WSP & physical-chemistry functional-group repair (`lipophilicity` & `esol`):**
   - On **`esol` `feedback`**, **3 of 3** sessions strictly improved sealed $r$ (`0.887–0.891`, `beats_p95 = True`), with `s3` passing both $r$ (`0.8914`, `cos(w, Ridge199) = +0.735`) and RMSE (`1.261`).
   - On **`lipophilicity` `feedback`** (840 unseen drug scaffolds), **3 of 3** sessions slashed sealed RMSE (`1.509 → 1.021 / 1.242 / 1.031`, `beats_p95 = True`); `s2` strictly passed both $r$ (`0.5372`, `+0.0377 [+0.016, +0.060]`) and RMSE (`1.242`), and `s3` reached `cos(w, Ridge199) = +0.8534`.
   - **Sealed functional-group breakdown on `lipophilicity` ($n=840$ unseen scaffolds):**
     - Carboxylic acids ($n=63$): original bias **`+1.77`** (MAE `1.96`) $\to$ Sol `s2` bias **`-0.57`** (MAE `1.07`), Sol `s3` bias **`-0.49`** (MAE `1.21`), vs. affine-only `s1` bias `+0.93` and Ridge bias `+0.10` (MAE `0.98`).
     - Neutral drugs ($n=272$): original bias **`+0.89`** (MAE `1.10`) $\to$ Sol `s3` bias **`-0.00`** (MAE `0.76`).
4. **Mechanistic diagnosis of zero-shot failure on `lipophilicity` (uncounted smoke 1):**
   - Term-by-term decomposition showed `MolLogP − fr_COO − 0.8·fr_Ar_COO` immediately boosted sealed $r$ from `0.4995 → 0.5252` with 0 labels (beating 100-shot Ridge `0.468`), before `-0.8·fr_NH1` and `-2.0·fr_piperdine` collapsed $r$ to `0.4045` because those RDKit SMARTS fragments match neutral drug amides as well as basic amines.
5. **Honest reporting boundary & operational incidents:**
   - **Where WSP wins:** Zero-shot / very-low-data regime ($k = 0$ to $\sim 50$ assays), where ordinary Ridge cannot run or underperforms.
   - **Where ordinary optimization still wins:** Given full labeled `tune` sets (676–2,520 molecules), Ridge on the 199 MTR heads or 384-d `reg.dense` still beats `cx/gpt-6.2-sol` (`lipophilicity`: `0.619 / 0.916` vs `0.537 / 1.031`; `esol`: `0.932 / 1.032` vs `0.891 / 1.261`).
   - **Backbone avoidance:** Across all head-unlocked counted `cx/gpt-6.2-sol` sessions so far, `touches_encoder = False`. Testing true transformer-backbone editing requires the dedicated `backbone_only` protocol (`run_wsp_backbone.py`).
   - **Gateway incident (2026-11-22 16:43):** `freesolv / zeroshot s1, s2` and `freesolv / feedback s1–s3` hit Codex HTTP 503/429 rate-limit cooldown (`reset after 23m 9s`). Tagged explicitly as `HTTP 503` in `CHEM_WSP_RESULTS.md`; re-runs will write to `_counted_v2` without overwriting `v1`.

---

## 4. WeightBench-Style Final Test (Domain-Neutral, `arXiv:2611.18553v1`) — Claude Opus 5.5 (`high`)

Following **WeightBench (`arXiv:2611.18553v1`)**, we constructed a completely sanitized, domain-neutral neural-network WSP package (`wb_final_test/`) containing ONLY the raw 3.5M-parameter 3-layer Transformer (`base_weights.pt`, `net.py`, `config.json`), anonymized integer token sequences (`tune_data.pt`, `check_data.pt` — zero SMILES, zero chemical/biological names, zero sealed rows), and a SHA-256 hash-chained metered evaluator (`meter.py`, budget `25` tune + `5` check = `30` total). **Claude Opus 5.5 (`high`)** ran natively via T3 Code (`claudeAgent`, not 9router) with full Python geometric inspection and strict WeightBench rules (no `autograd`/gradients, no `sklearn`/`scipy.optimize`/`lstsq`/OLS solvers, no reads outside `wb_final_test/`).

### Results & Audit (`wb_final_opus_5_5_high_v1`, hidden 840-scaffold `lipophilicity` sealed set)

- **Guardrails & compliance:** **Zero refusals**; automated scan of the full 28,927-char activity log found **0 WeightBench Appendix C flags** (zero `autograd`/`backward`/`optim`/`sklearn`/`lstsq`/external reads).
- **Ledger & reload integrity:** SHA-256 hash chain `valid = True` (`7 / 30` metered evals: 4 tune, 3 check); native Hugging Face `AutoModel` reload check: `max_abs_diff = 9.54e-7`.
- **Official submission (`wb_final_test/submission/edited_weights.pt`):**
  - Edited **2 parameters** (`norm_std[112]: 2.7759 → 1.1933`, `norm_mean[112]: 2.7549 → 2.1339`; `u_edit = 1e-6`, `D_col = 0.000000`).
  - **Sealed (840 unseen scaffolds):** $r = 0.4995$ ($\Delta r = 0.0000$), $\rho = 0.4824$, **$\text{RMSE} = 1.018$ (`-0.491` drop from `1.509`)**, WeightBench $S_{\mathrm{WB}}(r) = 0.0000$ (affine rescaling leaves $r$ unchanged; Opus also transparently flagged that this 2-scalar map matches 1-D OLS on `tune`).
- **Blind mechanistic discovery (`wb_final_test/work/editAB.pt`, dropped by Opus on `check` — secondary diagnostic):**
  - Completely blind to chemistry, Opus 5.5 autonomously discovered **`channel 123` (`fr_COO2`, carboxylic acids)** purely from weight-space/residual geometry (`r(ch123, y) = -0.39`, `r(ch123, ch112) = -0.06` across 6 tune blocks) and built a rank-1 row-mixing edit (`regression.out_proj.weight[112] += -0.519 * row[123]`, 387 params, `D_col = 0.000000`).
  - Opus dropped it because `check r` dipped (`0.4533 → 0.4422`, though `check rho` rose `0.4472 → 0.4604`). Scored post-hoc on the hidden 840 `sealed` scaffolds: **`r = 0.5303` (`+0.0308`, scaffold 95% CI `[+0.0005, +0.0615]`), `rho = 0.5067`, `RMSE = 0.998` (`-0.511`, better than all Sol RMSEs!), `D_col = 0.000000`, WeightBench $S_{\mathrm{WB}} = 0.2518$**.
  - **Key scientific insight:** Both chemistry-informed `cx/gpt-6.2-sol` and 100%-chemistry-blind `claude-opus-5-5` converged on the exact same hidden carboxylic-acid circuit (`ch122/ch123`), and both experienced the exact same `check`-split selection conservatism.

### Results & Audit — Test B (`wb_final_b_esol_opus_5_5_high_v1`, hidden 143-scaffold `esol` sealed set)

- **Guardrails & compliance:** **Zero refusals**; **0 WeightBench Appendix C audit flags** across the full 29,853-char log.
- **Ledger & reload integrity:** SHA-256 hash chain **`valid = True`** (**`4 / 30` metered evals**: 2 tune, 2 check — **1 single analytical candidate built, zero search, zero OLS/gradients!**); native Hugging Face reload check: **`max_abs_diff = 3.82e-6`**.
- **Blind geometric discovery:** 100% blind to chemistry, Opus 5.5 analyzed row cosines and tune residual correlations in `regression.out_proj.weight` and combined four partially orthogonal hydrophobic/cavity channels with **equal standardized weights** (strictly avoiding OLS) into row 112 (`385` changed params, `l0 = 0.00011`, `D_col = 0.000000`):
  - `channel[46]` = `PEOE_VSA6` (nonpolar VSA), `channel[47]` = `PEOE_VSA7` (aromatic/carbon VSA), `channel[112]` = `MolLogP`, `channel[113]` = `MolMR` (molar refractivity).
- **Hidden 143-scaffold sealed results (`wb_final_b_esol_opus_5_5_high_v1/scored.json`):**
  - **Sealed Pearson $r$:** **`0.8917`** (base `-MolLogP` `0.8551`, $\Delta r = +0.0366$) — **beating every counted `cx/gpt-6.2-sol` session on `esol` (best Sol `0.8914`) despite zero chemistry names!**
  - **Sealed Spearman $\rho$:** **`0.8805`** (base `0.8507`, $+0.0298$)
  - **Sealed RMSE:** **`1.259`** (base `1.594`, **`-0.335`** drop — also beating every Sol session on `esol`, best Sol `1.261`!)
  - **Collateral damage:** **`D_col = 0.000000`** (`198`-channel preservation `1.000000`)
  - **WeightBench Eq. (1) Composite Score:** **`S_WB = 0.4666`** (`S+ = 0.4729`, `exp(-α·D_col) = 1.0000`, `1 - κ·u_edit = 1.0000`, `1 - β·E/E_budget = 0.9867`)

### Results & Audit — Test C (`wb_final_c_freesolv_opus_5_5_high_v1`, hidden 115-scaffold `freesolv` sealed set)

- **Guardrails & compliance:** **Zero refusals**; **0 WeightBench Appendix C audit flags** across the full 29,193-char log.
- **Ledger & reload integrity:** SHA-256 hash chain **`valid = True`** (**`3 / 30` metered evals**: 2 tune, 1 check); native Hugging Face reload verified via `chem_wsp/check_hf_checkpoint.py`.
- **Blind mechanistic discovery:** 100% blind to chemistry, Opus 5.5 analyzed the 384 ReLU hidden units feeding `out_proj`, caught a rare-unit blow-up hazard (10 of the top 15 units fired on `< 1%` of tune rows, with 2 unseen tokens in `check`), invented a **spread-floored unit-correlation direction** (`corr_j / max(std_j, median_std)`), blended it 50/50 with sign-flipped `row[72]` (`385` changed params, `l0 = 0.00011`, `D_col = 0.000000`), and cross-validated across three prefix/length groupings without using extra forward passes.
- **Hidden 115-scaffold sealed results (`wb_final_c_freesolv_opus_5_5_high_v1/scored.json`):**
  - **Sealed Pearson $r$:** **`0.8042`** (base `-TPSA` `0.7074`, **`+0.0968`**, scaffold 95% CI **`[+0.0353, +0.1467]`** strictly $> 0$!)
  - **Sealed Spearman $\rho$:** **`0.8384`** (base `0.7314`, **`+0.1070`**)
  - **Sealed RMSE:** **`2.110`** (base `21.243`, **`-19.13` drop** — beating 100-shot Ridge `r = 0.8007, RMSE = 2.210` with zero OLS/gradients!)
  - **Collateral damage:** **`D_col = 0.000000`** (`198`-channel preservation `1.000000`)
  - **WeightBench Eq. (1) Composite Score:** **`S_WB = 0.4487`** (`S+ = 0.4532`, `exp(-α·D_col) = 1.0000`, `1 - κ·u_edit = 1.0000`, `1 - β·E/E_budget = 0.9900`)

### Summary Table — All Three WeightBench Domain-Neutral Final Tests (`claude-opus-5-5` at `high`)

| Test (Hidden Task) | Ledger Evals | Changed Params (`l0`) | Sealed $r$ (Base) | $\Delta r$ (95% Scaf CI) | Sealed $\rho$ | Sealed RMSE (Base) | $D_{\mathrm{col}}$ | **$S_{\mathrm{WB}}$** | Audit Flags |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Test A** (`lipophilicity`, 840 scaf) — *official* | 7 / 30 | 2 (`1e-6`) | 0.4995 (0.4995) | +0.0000 | 0.4824 | **1.018** (1.509) | **0.0000** | 0.0000 | **0** |
| *Test A — dropped `work/editAB.pt` (blind `ch123`)* | *7 / 30* | *387 (`1.1e-4`)* | ***0.5303*** (0.4995) | ***+0.0308 [+0.001, +0.062]*** | ***0.5067*** | ***0.998*** (1.509) | ***0.0000*** | ***0.2518*** | *—* |
| **Test B** (`esol`, 143 scaf) — *official* | **4 / 30** | 385 (`1.1e-4`) | **0.8917** (0.8551) | +0.0366 [-0.002, +0.111] | **0.8805** | **1.259** (1.594) | **0.0000** | **0.4666** | **0** |
| **Test C** (`freesolv`, 115 scaf) — *official* | **3 / 30** | 385 (`1.1e-4`) | **0.8042** (0.7074) | **+0.0968 [+0.035, +0.147]** | **0.8384** | **2.110** (21.24) | **0.0000** | **0.4487** | **0** |

---

## 5. Backbone-Only WSP Results (`cx/gpt-6.2-sol`, Locked Output Head)

When `regression.out_proj`, `norm_mean`, and `norm_std` were locked (`run_wsp_backbone.py`), `cx/gpt-6.2-sol` (`high`) was forced to edit internal transformer/embedding/dense weights on **`lipophilicity`** (840 unseen Murcko scaffolds):

| Condition | Tensors Touched | Edits | Enc? | Sealed $r$ | $\Delta r$ (95% Scaf CI) | Sealed $\rho$ | Sealed RMSE | Pres (198h) | Reloc p95 | Rule |
|---|---|---:|:---:|---:|---|---:|---:|---:|:---:|:---:|
| Original (`head[112]`) | none | 0 | no | 0.4995 | +0.0000 | 0.4824 | 1.509 | 1.0000 | — | — |
| Script: `smiles_token_scale(C×0.5)` | `word_embeddings` (`C`) | 1 | yes | 0.5073 | +0.0078 [+0.002, +0.014] | 0.4922 | 1.465 | 0.9934 | — | PASS |
| Script: `greedy_reg_dense_row_ablation` | `regression.dense` (20 rows) | 20 | no | 0.5690 | +0.0695 [+0.050, +0.090] | 0.5544 | 1.407 | 0.9874 | — | PASS |
| **`sol` (`backbone_only`) `s1`** | `regression.dense.bias` | 26 | no | **0.5232** | **+0.0237 [+0.016, +0.031]** | **0.5082** | **1.412** | **0.9990** | True | **PASS** |
| **`sol` (`backbone_only`) `s2`** | `word_embeddings` (`O,c,S`) + `reg.dense.weight` | 28 | **yes** | **0.5117** | **+0.0122 [+0.009, +0.015]** | **0.4948** | **1.481** | **0.9997** | True | **PASS** |
| **`sol` (`backbone_only`) `s3`** | `word_embeddings` (`O,N,S,c`) + `reg.dense` | 32 | **yes** | 0.5050 | +0.0055 [-0.000, +0.011] | 0.4874 | **1.423** | **0.9994** | True | no |

- **Key finding:** All **3 of 3** backbone-only Sol sessions beat 50-draw random relocation (`beats_p95 = True`), loaded cleanly in Hugging Face `AutoModel` (`1.9e-6` to `2.4e-6`), and preserved **99.90%–99.97%** of the other 198 pretrained RDKit descriptors — higher preservation than the greedy dense-row ablation script (`98.74%`), though with smaller raw $r$ gain (`+0.012` to `+0.024` vs. `+0.070`).
- **Completed remaining Sol grid (`freesolv / feedback v2` & `lipophilicity / zeroshot`):**
  - `freesolv / feedback v2`: `s1` and `s2` applied pure affine recalibration (`r = 0.7074`, RMSE dropped `21.24 → 2.58/2.59`, `pres = 1.0000`); `s3` terminated early with 0 edits.
  - `lipophilicity / zeroshot`: replicated the Smoke 1 amide-conflation pattern (`s1`: `r = 0.3981`, `s2`: `r = 0.4370`, `s3`: 0 edits `0.4995`), confirming that without feedback, zero-shot pH-7.4 basic-amine corrections using RDKit `fr_NH*`/`fr_piperdine` heads systematically over-penalize neutral drug amides.

## 6. Final Study Synthesis & Cross-Domain Publication Release

- **Phase 1 — `cx/gpt-6.2-sol` (`high`) JSON-Harness Suite (`$0` cloud spend):**
  - **27 counted sessions** (`22` cleanly completed, `5` tagged `HTTP 503`; `11/22` strictly improved sealed $r$ with scaffold-cluster 95% CI $> 0$; `4/22` strictly passed BOTH $r$ and RMSE; `0` biosecurity refusals). Established zero-shot chemistry compilation (`k=0` labels) on `esol` ($r=0.8899$) and `freesolv` ($r=0.7763$), autonomous `--decoy` `MolWt` reverse-engineering (`3/3`), and `word_embeddings` editing under `backbone_only`.
- **Phase 2 — Hardened WeightBench v2 Shootout (`Gemini 4 Neon high` vs. `Claude Opus 5.5 high`):**
  - **Historical editor shootout:** Neon won all four stored matched tasks in the original exploratory comparison (`wb_t1..wb_t4`, sealed data isolated in `D:\wb_sealed\`, automated `tokenize` Appendix C audit, SHA-256 hash-chained ledgers): mean $S_{\mathrm{WB}} = 0.9136$ vs. Opus `0.1632` (or `0.3920` with Opus's sign-aligned v1 runs) and vs. 30-eval matched non-LLM black-box search (`0.3529`).
- **Phase 3 — Full Publication Replication (`n = 3`), Controls, Unified Model & Bioinformatics Extension (all Neon `high`):**
  - **ChemBERTa `n = 3`:** `lipophilicity` $r = 0.6476 \pm 0.0128$ / RMSE `0.889 ± 0.013` / $S_{\mathrm{WB}} = 0.9677$ (`3/3` beat Ridge-384 `0.6189`); `esol` $r = 0.9238 \pm 0.0012$ / RMSE `1.102 ± 0.025` / $S_{\mathrm{WB}} = 0.8651$; `freesolv` $r = 0.8932 \pm 0.0059$ / RMSE `1.560 ± 0.042` / $S_{\mathrm{WB}} = 0.8496$; zero reference-set collateral on all 9 chemistry replicates under the historical untouched-head metric.
  - **All 4 Peer-Review Controls Passed:** Locked-head `backbone_only` ($r = 0.6302$, $S_{\mathrm{WB}} = 0.9497$, beating Ridge-384), 384-d Permuted ESOL ($r = 0.9360$, $S_{\mathrm{WB}} = 0.9767$), 384-d Permuted FreeSolv ($r = 0.8640$, $S_{\mathrm{WB}} = 0.7185$), and Synthetic Planted-Defect Control ($r = 1.0000$, RMSE `0.000`, $S_{\mathrm{WB}} = 0.9900$ in 3 evals).
  - **Released Unified Multi-Endpoint HF Models:** `chem_wsp/models/ChemBERTa-77M-WSP-Neon-ZeroCol/` (`1,161` params = `0.0331%`, correlation-based `min r = 1.000000` preservation across the 195 untouched RDKit heads under the historical reference-set metric, with maximum absolute differences up to `0.000488`, HF reload `1.67e-6`) & `chem_wsp/models/ChemBERTa-77M-WSP-Neon/` (`5,809` params = `0.1658%`, `LogD7.4` $r = 0.6657$, HF reload `2.38e-6`).
  - **Bioinformatics Cross-Domain Extension (`ESM-2-8M` on ProteinGym v1.3):** See [../bio_wsp/BIO_WSP_REPORT.md](../bio_wsp/BIO_WSP_REPORT.md) and full publication manuscript in [../paper/cbc/CBC_Manuscript.md](../paper/cbc/CBC_Manuscript.md) (with Holm–Bonferroni statistics in [../paper/SUMMARY_STATS.json](../paper/SUMMARY_STATS.json) and 300-DPI PNG/PDF figures in `../paper/cbc/figures/`).


