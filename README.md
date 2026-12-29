# SAER (Selective Approval & Evaluation Remediation — v2.2)

Remediated evaluation pipeline and empirical audit for selective fraud-decision thresholding under temporal shift and delayed labels.

## Scope & Disclosures
- **Headline dataset (`reports/v2_1/` & `reports/v2_2_paper/`):** `BAF_only` (`train=0-4`, `calibration=5`, `test_w1=6`, `test_w2=7`).
- **Month 5 status:** Month 5 is the calibration split (with a disjoint internal holdout slice), not a separate post-`test_w2` holdout.
- **Excluded / quarantined methods:** `mlp_compact_unweighted` is excluded from the 7-model v2.2 summary due to severe tail-risk instability; unverified scripts (`baselines_delayed_conformal.py`, `decompose_drift_failures.py`) are quarantined under `scripts/archive/unverified_v2_2/`, and legacy `saer_adapt` remains isolated under `reports/appendix_quarantine/phase8_oracle_ablation/`.
- **Pooled & summary tables:** `pooled_summary_labeled.csv` and `multimodel_drift_summary.csv` aggregate across seeds/rules/models and must not be read as a single-model or prospective guarantee.
- **Empty approvals:** Counted separately and excluded from violation denominators.
- **Safety-margin note:** The $\alpha_{\text{eff}} = 0.004$ margin is a proposed remedy; because Months 6–7 were already observed, any evaluation on them is retrospective.
- **IEEE-CIS ablations:** Kept in separate `reports/v2_1_ieee_cis_shift*` directories with `DELTA=14/30` gating disclosures; omit them from BAF-only submission bundles.

## Quickstart
See `RUN_ORDER.md` for memory-safe execution (`MemoryMax=6G`, single-threaded BLAS).
