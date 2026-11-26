# Phase-3 Process-Isolated Results (Multi-Seed Chemistry, 3 New Protein Families, 2 Contamination Controls)

## 1. Chemistry Multi-Seed Scaffold Splits & Shuffled-Channel Control (ChemBERTa-77M-MTR)

| Run | Task | Seed | Shuf? | Evals | L0 (%) | Unedited r | Best ECFP4 r | Ridge (check-sel) | Edited r (Δr [95% CI]) | D_col / min_r |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| wbc_lipo_s201 | lipophilicity | 20261301 | No | 11 | 0.044% | 0.4193 | 0.6961 | 0.7203 (cls) | 0.6216 (+0.2023 [0.1085, 0.2945]) | 0.000000 / 1.0000 |
| wbc_lipo_s202 | lipophilicity | 20261302 | No | 11 | 0.044% | 0.5302 | 0.6482 | 0.7163 (cls) | 0.6919 (+0.1617 [0.0749, 0.2518]) | 0.000000 / 1.0000 |
| wbc_esol_s201 | esol | 20261301 | No | 9 | 0.011% | 0.8736 | 0.7377 | 0.9531 (cls) | 0.9137 (+0.0401 [0.0122, 0.0959]) | 0.000000 / 1.0000 |
| wbc_esol_s202 | esol | 20261302 | No | 5 | 0.011% | 0.8716 | 0.7711 | 0.9461 (cls) | 0.9277 (+0.0562 [0.0188, 0.1229]) | 0.000000 / 1.0000 |
| wbc_free_s201 | freesolv | 20261301 | No | 11 | 0.011% | 0.8386 | 0.7834 | 0.8814 (cls) | 0.9126 (+0.0739 [0.0264, 0.167]) | 0.000000 / 1.0000 |
| wbc_free_s202 | freesolv | 20261302 | No | 8 | 0.011% | 0.8016 | 0.8305 | 0.9226 (cls) | 0.8876 (+0.0860 [0.0475, 0.1329]) | 0.000000 / 1.0000 |
| wbc_shuf_lipo | lipophilicity | 20261122 | Yes | 7 | 0.011% | 0.4995 | 0.5968 | 0.6902 (cls) | 0.6022 (+0.1027 [0.05, 0.1514]) | 0.000000 / 1.0000 |

## 2. Three New ProteinGym Families & Shuffled-Vocabulary Control (ESM-2-8M)

| Run | Task | Seed | Shuf? | Evals | L0 (%) | Unedited / Mean-sub | GroupCV Sub61 / 320 | Edited ρ (Δρ [95% CI]) | D_col (ref / comp mean) |
|---|---|---:|---|---:|---:|---|---|---|---|
| wbm_ccdb_01 | ccdb | 20261301 | No | 11 | 0.085% | -0.2185 / 0.0774 | 0.1115 / 0.5843 | 0.3776 (+0.5961 [0.1332, 0.9648]) | 0.0000 / 0.4131 |
| wbm_nud15_01 | nud15 | 20261301 | No | 28 | 0.085% | 0.2651 / 0.2929 | 0.4799 / 0.3842 | 0.3919 (+0.1268 [-0.0271, 0.292]) | 0.0141 / 0.0414 |
| wbm_esta_01 | esta | 20261301 | No | 10 | 0.099% | 0.0892 / 0.0881 | 0.3418 / 0.2748 | 0.1307 (+0.0414 [-0.0721, 0.1595]) | 0.0009 / 0.0143 |
| wbm_shuf_gb1 | gb1 | 20261122 | Yes | 22 | 0.089% | 0.5700 / 0.6988 | 0.7502 / 0.3595 | 0.8074 (+0.2374 [0.1233, 0.3857]) | 0.0002 / 0.0114 |
