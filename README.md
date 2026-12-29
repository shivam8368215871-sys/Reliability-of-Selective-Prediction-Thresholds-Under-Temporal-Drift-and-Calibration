# SAER (Selective Approval & Evaluation Remediation — v2.1)

Remediated evaluation pipeline for selective fraud-decision thresholding under temporal shift and delayed labels.

## Scope & Disclosures
- **Headline dataset (`reports/v2_1/`):** `BAF_only` (`train=0-4`, `calibration=5`, `test_w1=6`, `test_w2=7`).
- **Month 5 status:** Month 5 is the calibration split, not a separate post-`test_w2` holdout.
- **Quarantined method:** `saer_adapt` is excluded from headline tables and isolated under `reports/appendix_quarantine/phase8_oracle_ablation/`.
- **Pooled tables:** `pooled_summary_labeled.csv` is explicitly marked as pooled across models/seeds and must not be read as a single-model result.
- **Empty approvals:** Counted separately and excluded from violation denominators.
- **IEEE-CIS ablations:** Kept in separate `reports/v2_1_ieee_cis_shift*` directories with `DELTA=14/30` gating disclosures; omit them from BAF-only submission bundles.

## Quickstart
See `RUN_ORDER.md` for memory-safe execution (`MemoryMax=6G`, single-threaded BLAS).
