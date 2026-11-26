# Multi-Split Steering, Eval-Budget, and Pilot-Conditioning Sensitivity Checks

## 1. Unsteered (7) vs. Steered (17) Runs

| Assay | Unsteered n (mean evals) | Steered n (mean evals) | Unsteered Δρ vs Sub61 | Steered Δρ vs Sub61 | Unsteered Δρ vs Unedited | Steered Δρ vs Unedited |
|---|---:|---:|---:|---:|---:|---:|
| gb1 | 3 (10.3) | 5 (7.0) | -0.016 | +0.163 | +0.329 | +0.246 |
| gfp | 3 (12.0) | 5 (8.2) | -0.159 | -0.103 | +0.158 | +0.123 |
| sumo1 | 1 (7.0) | 7 (15.1) | +0.021 | -0.049 | -0.044 | +0.024 |
| ALL | 7 (10.6) | 17 (10.7) | -0.072 | -0.002 | +0.202 | +0.118 |

## 2. Eval Count vs. Sealed Margin (Spearman ρ)

| Assay | n | ρ(evals, Δρ vs Sub61) (p) | ρ(evals, Δρ vs Unedited) (p) |
|---|---:|---|---|
| gb1 | 8 | -0.216 (p=0.608) | -0.299 (p=0.471) |
| gfp | 8 | +0.566 (p=0.143) | +0.289 (p=0.487) |
| sumo1 | 8 | -0.491 (p=0.217) | +0.743 (p=0.035) |
| ALL | 24 | -0.133 (p=0.535) | +0.024 (p=0.911) |

## 3. Encoder-Touching vs. lm_head-Only Runs
- **Encoder-touching (n=4: wbm_gfp_04, wbm_sumo1_01, wbm_sumo1_05, wbm_sumo1_07):** mean Δρ vs Sub61 = `-0.091`, vs Unedited = `+0.050`
- **lm_head-only (n=20):** mean Δρ vs Sub61 = `-0.009`, vs Unedited = `+0.161`

## 4. Chemistry Replicates Excluding Pilot-Conditioned s1 (s2–s3 only)

| Task | Check-Selected Ridge | All 3 Neon mean r | Non-pilot s2–s3 mean r | s2–s3 minus Ridge |
|---|---:|---:|---:|---:|
| lipophilicity | 0.6901 (cls) | 0.6477 | 0.6531 | -0.0370 |
| esol | 0.9112 (h_reg) | 0.9238 | 0.9244 | +0.0132 |
| freesolv | 0.9136 (cls) | 0.8932 | 0.8891 | -0.0245 |
