1. Verify BAF splits in data/processed/splits/ (train=months 0-4, calibration=month 5, test_w1=month 6, test_w2=month 7).
2. Join stress-test log and per-seed risk records into reports/v2_1/phase5_eval_joined.csv.
3. Run scripts/remediate_eval.py --input-log reports/v2_1/phase5_eval_joined.csv --out-dir reports/v2_1 --splits test_w1 test_w2 --delta-days 30 --ltt-note "...".
4. Confirm saer_adapt remains quarantined under reports/appendix_quarantine/phase8_oracle_ablation/.
