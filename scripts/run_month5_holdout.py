#!/usr/bin/env python3
"""Month 5 internal holdout split (calibrate / select / holdout) with tx-level bootstrap CIs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def select_threshold_by_approved_risk(
    scores: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    min_approved: int = 1,
) -> float:
    """Select largest tau (most approvals) whose approved-set fraud rate <= alpha."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    order = np.argsort(scores)
    s_sorted = scores[order]
    y_sorted = labels[order]

    cum_n = np.arange(1, len(s_sorted) + 1)
    cum_fraud = np.cumsum(y_sorted)
    cum_risk = cum_fraud / cum_n

    # Group boundaries so thresholds sit between distinct score values.
    is_last_of_tie = np.empty(len(s_sorted), dtype=bool)
    is_last_of_tie[:-1] = s_sorted[:-1] != s_sorted[1:]
    is_last_of_tie[-1] = True

    valid = is_last_of_tie & (cum_n >= min_approved) & (cum_risk <= alpha)
    if np.any(valid):
        idx = int(np.flatnonzero(valid)[-1])
        return float(s_sorted[idx])

    eligible = np.flatnonzero(is_last_of_tie & (cum_n >= min_approved))
    if len(eligible) == 0:
        return float(np.min(s_sorted))
    best_idx = int(eligible[int(np.argmin(cum_risk[eligible]))])
    return float(s_sorted[best_idx])


def tx_bootstrap_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    tau: float,
    alpha: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(scores)
    app_rates = []
    app_risks = []
    violations = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mask = scores[idx] <= tau
        n_app = int(np.sum(mask))
        app_rates.append(n_app / max(n, 1))
        if n_app > 0:
            r = float(np.mean(labels[idx][mask]))
            app_risks.append(r)
            violations.append(float(r > alpha))
        else:
            violations.append(0.0)

    return {
        "holdout_approve_rate_mean": float(np.mean(app_rates)),
        "holdout_approve_rate_lo": float(np.quantile(app_rates, 0.025)),
        "holdout_approve_rate_hi": float(np.quantile(app_rates, 0.975)),
        "holdout_risk_mean": float(np.mean(app_risks)) if app_risks else np.nan,
        "holdout_risk_lo": float(np.quantile(app_risks, 0.025)) if app_risks else np.nan,
        "holdout_risk_hi": float(np.quantile(app_risks, 0.975)) if app_risks else np.nan,
        "holdout_violation_rate": float(np.mean(violations)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month5-csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    df = pd.read_csv(args.month5_csv)
    if "order_idx" in df.columns:
        df = df.sort_values("order_idx").reset_index(drop=True)

    n = len(df)
    i1 = int(0.5 * n)
    i2 = int(0.75 * n)
    cal, sel, hold = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]

    cal_s, cal_y = cal["score"].to_numpy(dtype=float), cal["label"].to_numpy(dtype=float)
    sel_s, sel_y = sel["score"].to_numpy(dtype=float), sel["label"].to_numpy(dtype=float)
    hold_s, hold_y = hold["score"].to_numpy(dtype=float), hold["label"].to_numpy(dtype=float)

    rules = {
        "cal_approved_risk_rule": select_threshold_by_approved_risk(cal_s, cal_y, args.alpha),
        "sel_approved_risk_rule": select_threshold_by_approved_risk(sel_s, sel_y, args.alpha),
        "pooled_cal_sel_approved_risk_rule": select_threshold_by_approved_risk(
            np.concatenate([cal_s, sel_s]), np.concatenate([cal_y, sel_y]), args.alpha
        ),
    }

    rows = []
    for name, tau in rules.items():
        mask = hold_s <= tau
        n_app = int(np.sum(mask))
        risk = float(np.mean(hold_y[mask])) if n_app > 0 else np.nan
        ci = tx_bootstrap_ci(hold_s, hold_y, tau, args.alpha, n_boot=args.n_boot)
        rows.append({
            "rule": name,
            "threshold_tau": tau,
            "n_cal": len(cal),
            "n_sel": len(sel),
            "n_holdout": len(hold),
            "holdout_n_approved": n_app,
            "holdout_n_empty": int(n_app == 0),
            "holdout_point_risk": risk,
            "holdout_violates_alpha": bool(n_app > 0 and risk > args.alpha),
            **ci,
        })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
