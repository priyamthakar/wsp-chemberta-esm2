# Upgraded Non-Strawman Comparators (Zero LLM Spend)

## 1. Widened-Grid 5-Fold GroupKFold CV Ridge on 24 ESM-2-8M Splits (α ∈ 10⁻⁵..10⁷, 25 log points)

| Assay | Neon − GroupCV Ridge-Sub61 (95% CI; Holm p; wins) | Neon − GroupCV Ridge-320 (95% CI; Holm p; wins) |
|---|---|---|
| gb1 | +0.0587 [-0.0114, +0.1288]; p=0.1760 (6/8) | +0.0414 [-0.1787, +0.2615]; p=0.8893 (4/8) |
| gfp | -0.1231 [-0.2017, -0.0445]; p=0.0228 (0/8) | -0.1659 [-0.2372, -0.0945]; p=0.0027 (0/8) |
| sumo1 | -0.0639 [-0.1496, +0.0219]; p=0.1760 (1/8) | -0.0342 [-0.1340, +0.0656]; p=0.8893 (4/8) |

- GB1 GroupCV Ridge-320 lower-edge hits at α = 10⁻⁵: `2/8`.
- `wbm_gb1_02` Ridge-Sub61: original check-selected `-0.1886` → GroupCV widened `0.1823` (α=100.0).
- ESM-2-35M GB1 (`20261122`): GroupCV widened Ridge-Sub61 = `0.7644` (α=100.0), Ridge-480 = `0.3236` (α=1e-05).

## 2. Richer Cheminformatics (ECFP4-Count + 2D RDKit Desc, D-MPNN) & Constrained Fine-Tuning

| Task | Rich-Ridge r (RMSE) | Rich-LGBM r (RMSE) | D-MPNN 3-seed r (RMSE) | FT-Head-Reg r (RMSE; D_col) | FT-L2SP λ=0.1 r (RMSE; D_col / min_r) | FT-L2SP λ=1.0 r (RMSE; D_col / min_r) |
|---|---|---|---|---|---|---|
| lipophilicity | 0.6703 (0.868) | 0.7565 (0.762) | 0.7685 (0.757) | 0.5855 (1.001; 0.000000) | 0.7794 (0.741; 0.0950 / 0.284) | 0.7590 (0.776; 0.0747 / 0.398) |
| esol | 0.9354 (1.184) | 0.9528 (0.933) | 0.9530 (0.931) | 0.9288 (1.054; 0.000000) | 0.9408 (0.983; 0.0756 / 0.205) | 0.9407 (0.979; 0.0767 / 0.205) |
| freesolv | 0.8816 (1.656) | 0.9548 (1.092) | 0.9215 (1.416) | 0.7357 (2.888; 0.000000) | 0.9202 (1.589; 0.3906 / -0.257) | 0.9295 (1.282; 0.4246 / -0.285) |

## 3. ESM-2-8M Null-Space-Projected Gradient FT-Head (Original Splits)

| Assay | NullSpace-FT-Head sealed ρ | Ref D_col | Held-out Comp D_col (mean / max) |
|---|---:|---:|---|
| gb1 | 0.7123 | 0.000000 | 0.050592 / 0.080858 |
| gfp | 0.3147 | 0.000000 | 0.040502 / 0.049293 |
| sumo1 | 0.2116 | 0.000000 | 0.027568 / 0.036896 |
