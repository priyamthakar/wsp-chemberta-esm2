# Neon multi-split replication: plan fixed before any multi-split run

Date: 2026-11-25. Written before the first multi-split Neon run was launched. The analysis script `neon_multisplit_analysis.py` is fixed at the same time and is not changed after results exist.

## Question
Do Neon weight edits exceed a same-information ridge baseline on ESM-2 position-split tasks, when the comparison has more than one set of sealed positions per assay?

## Design
- Assays: GB1, avGFP, SUMO1 (all three, including SUMO1 where the earlier edits showed no gain).
- Splits: eight new position-split seeds per assay, `20261201` to `20261208` (index 1 to 8), built by `build_bio_wb_seeded.py` from the unchanged builder. 24 packages, `wbm_<task>_<kk>`, already built and hashed in `NEON_MULTISPLIT_MANIFEST.json`.
- Editor: Gemini 4 Neon through T3 Code (`antigravity`, `gemini-4-neon`), thought level **high only** (no xhigh arm), one trajectory per package, 24 runs. Prompt identical to `NEON_PROMPT_wb_b1_s3.txt` with the workspace path substituted. Budget 25 tune plus 5 check evaluations. Runtime mode full-access, isolation by instruction, as in `NEON_LAUNCH_LOG_2026-11-25.md`.
- Launch: in parallel waves. The runs on the original split (`wb_b1_s1`, `wb_b1_s2`, `wb_b1_s3` and the other earlier edits) are analysed separately and are not pooled into the primary test.
- Chemistry is not rerun here: the sealed same-information ridge comparison already shows Neon below the best ridge on all three chemistry tasks.

## Primary analysis (per assay)
- Unit: the split. For split s, d_s = rho(Neon edit on the sealed positions of s) minus rho(Ridge-Sub61 on the same positions). Ridge-Sub61 is fitted on the tune records of s with alpha chosen on the check records of s (grid and features as in `bio_wsp/bio_engine.fit_bio_baselines`), scored once.
- Test: two-sided one-sample t-test of the eight d_s against zero (df 7), 95% t-interval for the mean, Holm adjustment across the three assays. An advantage is claimed for an assay only if the Holm-adjusted p is below 0.05 and the mean is positive.
- Intention to treat: every attempted run is in the denominator. A run that fails, times out, is aborted, makes no edit or is invalid is scored as the unedited model (rho of the base model on that split). Sensitivity analysis: completed valid runs only.
- Validity of a run: ledger hash chain valid, within the 25 plus 5 budget, submission loads strictly into the base architecture, submission hash equals a ledger entry, and no command in the child's record reads outside its workspace. A run that fails any of these is `invalid` and enters the primary test as the unedited model.

## Secondary analyses (reported, not used for claims)
Ridge-320 and the unedited model as comparators; within-split position-cluster intervals; edit footprint (changed parameters, tensors touched); evaluations used and wall time per run; the share of runs that fail or make no edit.

## Rules
- No run is added, dropped or rerun after results are seen. A harness failure that stops 6 or more of the 24 runs halts the batch for repair, and the stopped runs stay counted as failed.
- The same prompt, model and settings for all 24 runs. Waves differ only by launch time.
- Results are reported whatever their direction. The baselines are fixed above; no baseline, feature set or metric is added after the runs.
