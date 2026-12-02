# ChemBERTa Lipophilicity Tensor-Level Acid-Channel & Bypass Ablation

Direct tensor-level verification of the carboxylic-acid ionization subspace (`ch 122/123/114`: `fr_COO`, `fr_COO2`, `fr_Al_COO`) and the 8-neuron dead-neuron clamping bypass on the 840 original sealed Lipophilicity scaffolds (63 acids, 505 bases, 272 neutrals; 2,000-draw paired scaffold-cluster bootstrap).

## `wb_c1_s3`

- Anchor scale `a0`: `0.42888`; `cos(Δw_112, mean acid row)`: `-0.3282`
- Acid 3D subspace energy fraction of `||Δw_112||²`: **13.24%** (`16.9×` random 3D expectation of `0.78%`)
- Adding acid subspace to calibrated anchor (`anchor_plus_acid_only` vs `anchor_only`): overall Δr = `+0.0345` `[0.0093, 0.0629]`; **acid MAE Δ = `-0.0321` `[-0.2482, 0.195]`**
- Removing acid subspace from full edit (`full` vs `minus_acid_subspace`): overall Δr = `+0.0187` `[-0.009, 0.0497]`; **acid MAE Δ = `-0.1874` `[-0.392, 0.0188]`**

| Variant | Overall r (RMSE) | Acids (n=63) MSErr / MAE | Bases (n=505) MSErr / MAE | Neutrals (n=272) MSErr / MAE |
|---|---|---|---|---|
| `full_edited` | 0.6405 (0.895) | +0.051 / 0.919 | +0.007 / 0.704 | -0.016 / 0.701 |
| `minus_acid_subspace` | 0.6218 (0.914) | +0.965 / 1.107 | -0.039 / 0.703 | -0.025 / 0.691 |
| `anchor_plus_acid_only` | 0.5340 (1.031) | -0.119 / 0.942 | -0.373 / 0.867 | -0.201 / 0.788 |
| `anchor_only` | 0.4995 (1.046) | +0.794 / 0.974 | -0.420 / 0.883 | -0.210 / 0.781 |

## `wb_c1_s2`

- Anchor scale `a0`: `0.39916`; `cos(Δw_112, mean acid row)`: `-0.4450`
- Acid 3D subspace energy fraction of `||Δw_112||²`: **20.86%** (`26.1×` random 3D expectation of `0.80%` in 375D; bypass max shift `0.0e+00`)
- Adding acid subspace to calibrated anchor (`anchor_plus_acid_only` vs `anchor_only`): overall Δr = `+0.0378` `[0.0135, 0.0664]`; **acid MAE Δ = `-0.1337` `[-0.3275, 0.0702]`**
- Removing acid subspace from full edit (`full` vs `minus_acid_subspace`): overall Δr = `+0.0217` `[0.0017, 0.0447]`; **acid MAE Δ = `-0.2032` `[-0.3827, -0.0292]`**
- Dead-neuron 8-unit clamping bypass (`full` vs `row112_only_minus_bypass`): overall Δr = `+0.0377` `[0.0171, 0.0592]`; acid MAE Δ = `-0.0849` `[-0.1607, -0.0117]`

| Variant | Overall r (RMSE) | Acids (n=63) MSErr / MAE | Bases (n=505) MSErr / MAE | Neutrals (n=272) MSErr / MAE |
|---|---|---|---|---|
| `full_edited` | 0.6657 (0.870) | +0.060 / 0.843 | +0.004 / 0.684 | +0.019 / 0.682 |
| `minus_acid_subspace` | 0.6439 (0.893) | +0.878 / 1.046 | -0.035 / 0.684 | +0.012 / 0.675 |
| `anchor_plus_acid_only` | 0.5373 (1.003) | +0.062 / 0.898 | -0.278 / 0.839 | -0.123 / 0.781 |
| `anchor_only` | 0.4995 (1.024) | +0.880 / 1.032 | -0.318 / 0.850 | -0.131 / 0.772 |
| `row112_only_minus_bypass` | 0.6279 (0.910) | +0.234 / 0.928 | -0.015 / 0.710 | -0.047 / 0.729 |

