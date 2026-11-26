# Standard Cheminformatics & Gradient Fine-Tuning Baselines (Zero LLM Spend)

## 1. Chemistry (ChemBERTa-77M-MTR Frozen Scaffold Splits)

| Task | ECFP4+Ridge r (RMSE) | ECFP4+RF r (RMSE) | ECFP4+XGB r (RMSE) | ChemBERTa FT-Head r (RMSE; D_col) | ChemBERTa FT-Full r (RMSE; D_col / min_r) |
|---|---|---|---|---|---|
| lipophilicity | 0.5968 (0.963) | 0.5481 (0.980) | 0.5927 (0.944) | 0.5465 (1.044; 0.000000) | 0.7549 (0.818; 0.0536 / 0.0447) |
| esol | 0.8481 (1.788) | 0.7774 (2.024) | 0.8081 (1.778) | 0.9349 (1.014; 0.000000) | 0.9373 (1.001; 0.0612 / 0.2093) |
| freesolv | 0.8614 (1.785) | 0.8658 (1.918) | 0.8776 (1.698) | 0.7433 (2.888; 0.000000) | 0.8672 (1.875; 0.2853 / -0.1098) |

## 2. Biology (ESM-2-8M Original Frozen Position Splits, Held-Out Complementary Collateral)

| Assay | ESM-2 FT-Head sealed ρ (comp D_col mean / max) | ESM-2 FT-Full sealed ρ (comp D_col mean / max) |
|---|---|---|
| gb1 | 0.6866 (0.6584 / 1.0080) | 0.7166 (0.3667 / 0.6258) |
| gfp | 0.3078 (0.6081 / 1.1543) | 0.2668 (0.1253 / 0.2941) |
| sumo1 | 0.1447 (0.2397 / 0.4795) | 0.1242 (0.1535 / 0.2627) |
