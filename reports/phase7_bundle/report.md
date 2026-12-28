# Shift-Aware Evidential Rejection (SAER): Selective Threshold Reliability Under Prevalence Shift, Temporal Drift, and Calibration Scarcity

## Abstract
Financial fraud detectors deployed on non-stationary transaction streams face two compounding threats: rising fraud prevalence with covariate drift and scarce labeled calibration data. We evaluate **Shift-Aware Evidential Rejection (SAER)**, a three-way routing framework (**Auto-Approve**, **Review**, **Decline**) operating under a target approved-set risk bound of $\alpha = 0.005$. Using a strict temporal split protocol—locking **Month 5** as the calibration anchor and evaluating on held-out future windows `test_w1` and `test_w2`—we benchmark four threshold/rejection policies (`point`, `ltt`, `conformal`, and `fixed`) across eight baseline model variants and four recalibration methods. Across our stress-test sweep (`cal_frac` $\in \{1.00, 0.25, 0.10, 0.02\}$), **`point`** and **`ltt`** suffer severe failure modes (**drift-dominant risk violations** for `point` and `test_w2` `ltt`; **scarcity-induced abstention collapse** for `ltt` at 2% calibration), whereas **`conformal`** and **`fixed`** preserve low risk at the cost of higher review/decline friction.

## 1. Data, Temporal Splits, and Baselines
* **Dataset & Splits:** Fraud detection benchmark (IEEE-CIS / Bank Account Fraud feature space) partitioned chronologically with **Month 5** locked as the calibration anchor and evaluated on forward windows `select`, `test_w1`, and `test_w2`.
* **Observed Prevalence Shift:** Fraud base rates climb monotonically from **`0.01183`** (calibration) $\rightarrow$ **`0.01341`** (`test_w1`, +13.4%) $\rightarrow$ **`0.01475`** (`test_w2`, +24.7%).
* **Baseline Model Grid (8 Variants):**
  * `xgb_unweighted`, `xgb_pos_weighted`
  * `lgbm_unweighted`, `lgbm_pos_weighted`
  * `mlp_torch_unweighted`, `mlp_torch_pos_weighted`
  * `logreg_l2_unweighted_C1`, `logreg_l2_balanced_C1`
* **Routing Policies:** `point`, `ltt` (Learn then Test), `conformal`, and `fixed` thresholds routing transactions into **Auto-Approve**, **Review**, or **Decline**.

## 2. Recalibration Audit (Phase 4)
* **Calibrator Comparison:**
  * **Platt scaling** provides the most reliable baseline recalibration, supplying the intercept shift required to correct probability inflation in `pos_weighted` / balanced models.
  * **Temperature scaling** preserves ranking but lacks the intercept flexibility needed when class weighting distorts base rates.
  * **Isotonic regression** is prone to overfitting under scarce calibration labels and can introduce ranking/tie-resolution trade-offs on GBDT score distributions.
* **Anchor Table (`xgb_unweighted` + `platt`, `cal_frac = 1.0`, `seed = 42`, `cal_frauds = 1411`):**

| Method | Split | `approve_rate` | `review_rate` | `decline_rate` | `risk_approved` | `violation` | `frauds_approved_share` | `decline_precision` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed` | `select` | 0.6412 | 0.3580 | 0.0007 | 0.00152 | `False` | 0.0822 | 0.6977 |
| `fixed` | `test_w1` | 0.5874 | 0.4112 | 0.0014 | 0.00132 | `False` | 0.0579 | 0.5329 |
| `fixed` | `test_w2` | 0.6311 | 0.3676 | 0.0013 | 0.00167 | `False` | 0.0714 | 0.5476 |
| `point` | `select` | 0.9306 | 0.0677 | 0.0017 | 0.00499 | `False` | 0.3924 | 0.5000 |
| `point` | `test_w1` | 0.9064 | 0.0901 | 0.0035 | 0.00527 | `True` | 0.3566 | 0.3770 |
| `point` | `test_w2` | 0.9202 | 0.0768 | 0.0030 | 0.00578 | `True` | 0.3606 | 0.4674 |
| `ltt` | `select` | 0.9193 | 0.0799 | 0.0008 | 0.00459 | `False` | 0.3569 | 0.6809 |
| `ltt` | `test_w1` | 0.8899 | 0.1084 | 0.0016 | 0.00488 | `False` | 0.3241 | 0.4972 |
| `ltt` | `test_w2` | 0.9073 | 0.0913 | 0.0015 | 0.00535 | `True` | 0.3291 | 0.5385 |
| `conformal` | `select` | 0.6799 | 0.2130 | 0.1071 | 0.00170 | `False` | 0.0977 | 0.0773 |
| `conformal` | `test_w1` | 0.6264 | 0.2303 | 0.1432 | 0.00153 | `False` | 0.0717 | 0.0698 |
| `conformal` | `test_w2` | 0.6683 | 0.2095 | 0.1223 | 0.00202 | `False` | 0.0917 | 0.0873 |

## 3. Stress-Test & Failure Attribution (Phases 5–6)
Across the full 1,024-row `phase5_summary.csv` grid (8 models $\times$ 4 methods $\times$ 4 calibrators $\times$ 2 splits $\times$ 4 calibration fractions, 0 duplicates), failure attribution separates two primary breakdown regimes:

| Method | Split | Violation @ 100% | Violation @ 2% | Empty Approvals @ 2% | Primary Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `point` | `test_w1` | 0.800 | 0.523 | 0.000 | Temporal & prevalence drift-dominant |
| `point` | `test_w2` | 0.983 | 0.773 | 0.000 | Temporal & prevalence drift-dominant |
| `ltt` | `test_w1` | 0.248 | 0.048 | 0.472 | Finite-sample scarcity / abstention censoring |
| `ltt` | `test_w2` | 0.894 | 0.061 | 0.472 | Drift at 100%; censoring at 2% |
| `conformal` | `test_w1` | 0.000 | 0.005 | 0.114 | Resilient (mild scarcity friction) |
| `conformal` | `test_w2` | 0.000 | 0.026 | 0.114 | Resilient (mixed drift & scarcity) |
| `fixed` | `test_w1` | 0.000 | 0.001 | 0.052 | Resilient (mild scarcity friction) |
| `fixed` | `test_w2` | 0.000 | 0.009 | 0.052 | Resilient (mixed drift & scarcity) |

* **Key Figures (`reports/phase7_bundle/figures/`):** `violation_rate_heatmap.png`, `risk_coverage_curves.png`, `calibrator_scarcity_panel.png`, and `feature_drift_psi_top15.png`.

## 4. Limitations & Edge Cases
* **Pre-aggregated stress-test log & `risk_mean` alias:** `phase5_summary.csv` stores pre-aggregated per-cell statistics; during Phase 6 (`phase6_diagnosis_manifest.json`), `risk_approved` mapped from `risk_mean` when per-seed records were unavailable, so dispersion/tail metrics reflect cross-cell summaries rather than raw across-seed quantiles.
* **Abstention censoring (`approved_nothing`):** Apparent drops in `ltt` violation rates at 2% calibration (28 frauds) coincide with **47.2%** empty-approval rows and must be reported alongside coverage.
* **Routing edge cases:** `mlp_torch_pos_weighted` paired with `fixed` thresholds can produce empty-approval slices, and `ltt` configurations can exhibit zero-decline rows; on the `xgb_unweighted` + `platt` anchor, `conformal` achieves higher approval rates than `fixed` but with lower `decline_precision` (`0.070–0.087` vs. `0.533–0.548`).
* **No test-window leakage:** Calibration and threshold selection remain strictly locked to Month 5 artifacts.
## Phase 8: SAER-Adapt Ablation (Shift-Aware Evidential Rejection)

On the `xgb_unweighted` + `platt` anchor (`alpha = 0.005`), **SAER-adapt does not overtake `fixed` on the joint criteria**:

- **v0 Collapse (`phase8_saer_adapt_ablation.csv`):** Cumulative-risk thresholding with an unreachable precision floor (`0.50`) collapsed approval coverage (`0.0028` on `test_w1`, `0.0026` on `test_w2`) and fell back to `tau_high = 1.01` (0 declines).
- **Coverage-Floored Sweep (`phase8_saer_adapt_sweep.csv`):** At `min_app = 0.55` with the `0.01` top-tail fallback (`tau_high = 0.157313`), SAER-adapt achieves `0` violations and lowers `risk_approved` (`0.00100` on `test_w1`, `0.00139` on `test_w2`), improving `decline_precision` over `conformal` (`0.2316` / `0.2967` vs. `0.0698` / `0.0873`), but still trails `fixed` on `approve_rate` (`0.4980` / `0.5437` vs. `0.5874` / `0.6311`) and `decline_precision` (`0.5329` / `0.5476`).

| Method | Split | `approve_rate` | `review_rate` | `decline_rate` | `risk_approved` | `violation` | `decline_precision` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `saer_adapt` (sweep `min_app=0.55`) | `test_w1` | 0.4980 | 0.4864 | 0.0157 | 0.00100 | `False` | 0.2316 |
| `saer_adapt` (sweep `min_app=0.55`) | `test_w2` | 0.5437 | 0.4422 | 0.0141 | 0.00139 | `False` | 0.2967 |
| `fixed` (anchor) | `test_w1` | 0.5874 | 0.4112 | 0.0014 | 0.00132 | `False` | 0.5329 |
| `fixed` (anchor) | `test_w2` | 0.6311 | 0.3676 | 0.0013 | 0.00167 | `False` | 0.5476 |
| `conformal` (anchor) | `test_w1` | 0.6264 | 0.2303 | 0.1432 | 0.00153 | `False` | 0.0698 |
| `conformal` (anchor) | `test_w2` | 0.6683 | 0.2095 | 0.1223 | 0.00202 | `False` | 0.0873 |
## Audit Scope & Limitations (v2.0 Closeout)

- **Verified on BAF:** Fraud prevalence increases across splits (`1.1825%` -> `1.3405%` -> `1.4746%`), covariate drift is present (`feat_10` PSI `4.2088`), `point` and `ltt` show drift fragility, and `fixed` / `conformal` show strong empirical risk control on the evaluated slice.
- **Not established / Open caveats:** Universal Platt dominance, `saer_adapt` outperforming `fixed` jointly, formal finite-sample/drift risk guarantees, and full independent reproducibility without raw per-seed logs.
- **Artifact hygiene:** Phase 6 `decline_rate` status is audited in `phase6_diagnosis_manifest.json`; `phase5_per_seed.csv` uses bootstrap proxies (`fixed` tail quantiles recomputed with `np.nanpercentile`); `metric_reconciliation.csv` separates seed-42 anchor, Phase 6 aggregate, and failure-attribution metrics; cleaned plots are saved as `risk_coverage_curves_clean.png` and `violation_rate_heatmap_clean.png`.

## Final Audit Closeout (v2.0 BAF Scope)

- **Dataset provenance:** All v2.0 metrics, prevalence shifts (`1.1825%` -> `1.3405%` -> `1.4746%`), and PSI drift (`feat_10` = `4.2088`) are scoped to **BAF**. IEEE-CIS validation is deferred to `v2.1`.
- **Primary per-seed evidence:** Use `phase5_real_per_seed_tail_summary.csv` (30 seeds, 960 rows per `(method, split, cal_frac)` test slice from `phase5_stress_test_log.csv`).
- **Proxy quarantine & nulls:** `phase5_per_seed.csv` (`bootstrap_proxy_from_disagg`) is retained strictly as a diagnostic fallback. The 100 `fixed` nulls are localized (`test_w1@0.02`: 20, `test_w1@1.00`: 20, `test_w2@0.02`: 20, `test_w2@1.00`: 40) and excluded from tail quantiles via `np.nanpercentile`.
- **Phase 8 (`saer_adapt`) boundaries:** Threshold selection (`tau_low`, `tau_high`, `min_app`, `min_prec`) uses `select`/`calibration` only, but `pi_t` in the sweep is an `oracle_pi_check` ablation and `saer_adapt` does not overtake `fixed` on joint approval/decline criteria.
