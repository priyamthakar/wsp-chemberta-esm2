[Date]

Editor-in-Chief  
*Computational Biology and Chemistry*  
Elsevier

Dear Editor-in-Chief,

We are pleased to submit our original Research Article, **"Evaluation of Zero-Gradient Weight-Space Programming on ChemBERTa-2 and ESM-2 for Out-of-Distribution Molecular and Protein Property Prediction,"** for consideration in *Computational Biology and Chemistry*.

Pretrained chemical and protein language models such as ChemBERTa-2 and ESM-2 store physicochemical and evolutionary readouts directly inside their frozen output layers, yet adapting them to new experimental endpoints forces a practical trade-off among accuracy ceiling, model footprint, and multi-task representation preservation. Recent work on weight-space programming (WSP) proposed allowing a language model to inspect frozen tensors and write parameter edits directly without backpropagation, raising an open empirical question across both computational chemistry and computational biology: do such zero-gradient edits reliably generalize to unseen molecular scaffolds and unassayed protein residue positions, how do they compare against matched linear probes, modern QSAR/GNN models, and constrained gradient fine-tuning, and what actually governs their collateral drift?

Because our study evaluates both molecular property prediction (ChemBERTa-77M-MTR across nine MoleculeNet Bemis–Murcko scaffold splits) and protein fitness prediction (ESM-2-8M across six ProteinGym v1.3 families, including a pre-specified 24-split replication from our dated local analysis plan, plus a 4.5× scale check on 12-layer ESM-2-35M) under a unified, auditable protocol, *Computational Biology and Chemistry* is the ideal home for this dual-domain evaluation. Across 56 metered trajectories of Gemini 4 Neon (including 12 runs under localhost-HTTP process isolation), our study delivers four verified findings of direct utility to computational chemists and bioinformaticians:

1. **Consistent in-place calibration with verified mechanistic structure:** Within 5 to 28 metered backbone evaluations, output-side edits improve over unedited pretrained heads on all 9/9 chemistry scaffold splits and across repeated-split GB1 (+0.277, unadjusted-dependence Holm p = 0.0032), avGFP (+0.136, p = 0.0178), single-split CCDB (+0.596), and ESM-2-35M GB1 (+0.250). Direct tensor-level ablations on Lipophilicity prove that three carboxylic-acid descriptor rows (`fr_COO`, `fr_COO2`, `fr_Al_COO`) account for 13.2%–20.9% of update energy (16.9×–26.6× random expectation) and that an eight-neuron dead-neuron clamping bypass contributes Δr = +0.0377 independently. Exact channel- and vocabulary-scrambling controls rule out index memorization as the sole mechanism (shuffled-vocabulary GB1 ρ = 0.807, Δρ = +0.237; shuffled-channel Lipophilicity r = 0.602, Δr = +0.103).
2. **Honest boundaries against strong modern comparators:** Unlike optimistic early case studies, we benchmark every edit against check-selected and widened 5-fold GroupKFold CV Ridge probes (α in 10⁻⁵–10⁷), rich RDKit-2D LightGBM, 3-seed D-MPNN, masked single-row `FT-Head`, converged `FT-L2SP`, and Null-Space FT-Head. Zero-gradient editing does not beat same-information frozen Ridge (trailing on 7/9 chemistry splits and losing 0/8 overlapping splits on avGFP, Holm p = 0.023) or modern QSAR/GNN models (`D-MPNN` and `Rich-LGBM` lead by +0.028 to +0.132 Pearson r).
3. **Update geometry, rather than gradient absence, governs collateral drift:** Dormant-channel rank-1 edits preserve all 195 untouched ChemBERTa descriptor heads at r = 1.000000 (`D_col = 0.000000` at reported six-decimal correlation precision; raw float32 difference ≤ 0.000488, whereas converged `FT-L2SP` degrades worst preserved heads down to r = −0.285 on FreeSolv), and low-norm rank-1 null-space edits reduce unseen-protein collateral 1.2×–11.6× relative to accuracy-matched full-rank Null-Space FT-Head. Crucially, a large-norm null-space edit on CCDB still incurs 0.413 unseen collateral despite zero shift on visible probes, proving that low-rank, norm-controlled geometry drives preservation.
4. **Full reproducibility and transparency:** Source code, the eight original split manifests plus deterministic split-generation scripts/seeds, the dated local multi-split analysis plan, scored evaluation summaries with SHA-256 submission hashes across all 56 trajectories, the 19 archived Phase-1 edit reports, unit tests, analysis and figure-generation scripts, and both unified multi-endpoint checkpoints are publicly available at https://github.com/priyamthakar/wsp-chemberta-esm2 (with an archival Zenodo DOI to be minted prior to publication; raw per-run `ledger.jsonl` logs and individual `.pt` checkpoints are excluded from GitHub to keep the repository lightweight), and every methodological nuance (including offline output-head replay, overlapping-split dependence, single-editor scope, and single-split scaling) is documented transparently.

We confirm that this manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. All authors have approved the manuscript and declare no competing financial interests.

Thank you for your time and consideration.

Sincerely,

[Corresponding Author Name]  
[Affiliation]  
[E-mail address]
