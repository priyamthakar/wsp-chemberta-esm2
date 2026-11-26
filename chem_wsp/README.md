# ChemBERTa-WSP: Chemoinformatics Weight-Space Programming

Fresh, strictly WSP-only study on an open-access pretrained chemistry foundation model. Local runs used an RTX 3050 (4 GB VRAM), while cloud-spend provenance is not established by this repository. The frozen LiON environment (`D:\envs\lnpdb-wsp-chemprop17-cu132`) was left untouched.

## Frozen Study Object

- **Foundation model:** `DeepChem/ChemBERTa-77M-MTR` (`models/ChemBERTa-77M-MTR/`), 3,504,968 parameters (59 editable float tensors), 3-layer RoBERTa (`H=384`, 12 attention heads, FFN `464`, 600 SMILES tokens) pretrained on 77M PubChem SMILES across 199 RDKit physicochemical descriptors (`ReLU` regression head + stored `norm_mean`/`norm_std`).
- **Parity verified:**
  - Pure-PyTorch GPU engine (`model_core.py`) matches HuggingFace `transformers.AutoModel` to `2.98e-7` (CPU) and `8.48e-7` (GPU).
  - Tokenizer (`ExactChemBertaTokenizer`) has 100% bitwise token-ID parity with `AutoTokenizer` across all 5,970 molecules (`lipophilicity`, `esol`, `freesolv`).
  - Independent HuggingFace reload check runs in `D:\envs\chem-hf-ref` via `check_hf_checkpoint.py`.
- **Benchmarks (strict Bemis-Murcko scaffold splits: 60% tune / 20% check / 20% sealed, zero scaffold overlap):**
  1. `lipophilicity` ($n=4{,}200$, experimental octanol/water $\log D_{7.4}$; target `head[112]` = `MolLogP`, known +1.83 log-unit overprediction on carboxylic acids due to pH-7.4 ionization)
  2. `esol` ($n=1{,}128$, Delaney experimental aqueous solubility $\log S$; target `head[112]` = `MolLogP`)
  3. `freesolv` ($n=642$, SAMPL experimental hydration free energy $\Delta G_{\text{hyd}}$; target `head[72]` = `TPSA`)

## Two Clean WSP Regimes

1. **`zeroshot` (0 experimental labels):** Pure physical-chemistry weight compilation from the 199 mapped RDKit heads + unlabeled probe SMILES + direct tensor edits. No gradient or ridge baseline can run at 0 labels; calibrated against a $k$-shot ridge learning curve ($k = 10..500$ wet-lab molecules) and a `--decoy` anonymized-head-name control.
2. **`feedback` (whole-transformer WSP):** Bounded inspection & direct editing of ALL 59 float tensors (encoder layers, SMILES embeddings, LayerNorms, `regression.dense`, `regression.out_proj`, `norm_mean`/`norm_std`) using `tune` residual diagnostics (functional groups, SMILES tokens, 199 MTR heads, 384 `reg.dense` units) and at most 5 metered `check` evaluations.

## Integrity & Evaluation Rules

- **Primary sealed metrics:** Pearson $r$, Spearman $\rho$, and RMSE on unseen Murcko scaffolds, with paired row bootstrap AND **scaffold-cluster paired bootstrap** 95% CIs against the sign-aligned unedited foundation model.
- **Preservation metric:** Mean Pearson $r$ across the other 198 pretrained RDKit descriptor heads on sealed molecules.
- **Replay and HF verification:** Every edit log reproduces the submitted weight hash (`submitted_weights_sha256`). Exported checkpoints load through the Hugging Face encoder, with the regression head and normalization tensors applied by the included wrapper. The independent reload checks report maximum absolute differences below `2.5e-5`.
- **Transparent script controls:** `affine_calibration`, `ridge_199_mtr_heads`, `ridge_reg_dense_384`, `greedy_unit_ablation`, `few_shot_ridge_199_curve`, and `random_relocation`.

## Commands

```powershell
$py = 'D:\envs\lnpdb-wsp-chemprop17-cu132\Scripts\python.exe'
$hf = 'D:\envs\chem-hf-ref\Scripts\python.exe'

# 1. Setup, freeze, and verify
& $py -B chem_wsp\engine.py setup lipophilicity
& $py -B chem_wsp\engine.py freeze lipophilicity
& $py -B chem_wsp\engine.py verify lipophilicity

# 2. Zero-shot smoke / counted WSP run
& $py -B chem_wsp\run_wsp.py run --task lipophilicity --regime zeroshot --model cx/gpt-6.2-sol --effort high --smoke
& $py -B chem_wsp\run_wsp.py score chem_wsp\results\run_lipophilicity_zeroshot_cx_gpt_6_2_sol_high_smoke --reloc-draws 50

# 3. Independent HuggingFace reload check
& $hf -B chem_wsp\check_hf_checkpoint.py chem_wsp\results\run_...\checkpoints\s1 chem_wsp\results\run_...\checkpoints\s1\parity_40.npz
```
