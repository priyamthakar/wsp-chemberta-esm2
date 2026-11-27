# Phase-2 Process-Isolated Cross-Editor & Scale-Check Results

> **Active-paper scope:** Only the Gemini 4 Neon 12-layer ESM-2-35M scale-check run (`wbm35m_neon_gb1_s1`) enters the 56-trajectory active manuscript cohort (`Table 7` / `Table S7`). The four `claude-opus-5` entries are retained here strictly as exploratory cross-editor archival records.

| Run | Model | Executed Editor | Task | Seed | Evals | Enc? | L0 (%) | Unedited | Ridge-Sub61 | Ridge-Full | Edited rho | Δ vs Base | Δ vs Sub61 | Δ vs Full | D_col (ref) | D_col (comp mean) | Problems |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| wbm_opus_gb1_01 | esm2_t6_8M_UR50D | claude-opus-5 | gb1 | 20261201 | 5 | No | 0.085% | -0.0051 | 0.2041 | 0.3638 | 0.2368 | +0.2419 | +0.0327 | -0.1270 | 0.003022 | 0.006719 | none |
| wbm_opus_gfp_01 | esm2_t6_8M_UR50D | claude-opus-5 | gfp | 20261201 | 5 | No | 0.000% | -0.0444 | 0.4279 | 0.4144 | 0.0702 | +0.1146 | -0.3577 | -0.3442 | 0.170683 | 0.172255 | none |
| wbm_opus_sumo1_01 | esm2_t6_8M_UR50D | claude-opus-5 | sumo1 | 20261201 | 5 | No | 0.085% | 0.1949 | 0.2656 | 0.3446 | 0.1957 | +0.0009 | -0.0699 | -0.1488 | 0.037828 | 0.042210 | none |
| wbm35m_opus_gb1_s1 | esm2_t12_35M_UR50D | claude-opus-5 | gb1 | 20261122 | 5 | No | 0.029% | 0.5175 | -0.0108 | 0.3166 | 0.6291 | +0.1116 | +0.6399 | +0.3124 | 0.071204 | 0.062011 | none |
| wbm35m_neon_gb1_s1 | esm2_t12_35M_UR50D | gemini-4-neon | gb1 | 20261122 | 17 | No | 0.030% | 0.5175 | -0.0108 | 0.3166 | 0.7678 | +0.2503 | +0.7786 | +0.4511 | 0.000693 | 0.011018 | none |

## Cross-Editor Comparison on ESM-2-8M (Split Seed 20261201)

| Task | Unedited | Ridge-Sub61 | Ridge-320 | Neon (Phase 1) | Claude Opus 5 (Phase 2) | Opus − Neon |
|---|---:|---:|---:|---:|---:|---:|
| gb1 | -0.0051 | 0.2041 | 0.3638 | 0.2299 | 0.2368 | +0.0070 |
| gfp | -0.0444 | 0.4279 | 0.4144 | 0.1679 | 0.0702 | -0.0977 |
| sumo1 | 0.1949 | 0.2656 | 0.3446 | 0.2178 | 0.1957 | -0.0221 |
