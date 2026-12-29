# SAER v2.1 (BAF-Scoped Evaluation Remediation)

Selective prediction and routing audit on the Bank Account Fraud (BAF) dataset (`calibration` = month 5, `test_w1` = month 6, `test_w2` = month 7).

## Disclosures
- **Scope:** BAF only; no separate post-`test_w2` Month 5 holdout exists in the current parquet bundle.
- **Phase 8 (`saer_adapt`):** Quarantined from headline claims due to `oracle_pi_check` test-prevalence usage.
- **Empty approvals:** Counted separately and excluded from the violation denominator.
- **Uncertainty & Delay:** Reports 30-seed stress summaries, test-month bootstrap CIs, LTT change notes, and label delay `DELTA`.
