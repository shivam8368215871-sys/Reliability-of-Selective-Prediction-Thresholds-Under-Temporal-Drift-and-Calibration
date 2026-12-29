#!/usr/bin/env python3
"""Apply fixed Month 5 approved-risk thresholds to Months 6 and 7 to test temporal drift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from run_month5_holdout import tx_bootstrap_ci


DEFAULT_THRESHOLDS = {
    "cal_approved_risk_rule": 0.0197692736983299,
    "sel_approved_risk_rule": 0.0230511873960495,
    "pooled_cal_sel_approved_risk_rule": 0.0216162763535976,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month5-holdout-csv", type=Path, default=Path("reports/v2_2_paper/month5_holdout.csv"))
    parser.add_argument("--month-csv", action="append", nargs=2, metavar=("MONTH", "CSV"), required=True)
    parser.add_argument("--thresholds-json", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=Path("reports/v2_2_paper/months_6_7_drift.csv"))
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    thresholds = dict(DEFAULT_THRESHOLDS)
    if args.thresholds_json is not None:
        thresholds.update(json.loads(args.thresholds_json.read_text()))

    m5_ref: dict[str, float] = {}
    if args.month5_holdout_csv.exists():
        m5_df = pd.read_csv(args.month5_holdout_csv)
        m5_ref = dict(zip(m5_df["rule"], m5_df["holdout_point_risk"]))

    rows = []
    for month_label, csv_path in args.month_csv:
        df = pd.read_csv(csv_path)
        scores = df["score"].to_numpy(dtype=float)
        labels = df["label"].to_numpy(dtype=float)
        base_rate = float(np.mean(labels))

        for rule, tau in thresholds.items():
            mask = scores <= tau
            n_app = int(np.sum(mask))
            risk = float(np.mean(labels[mask])) if n_app > 0 else np.nan
            ci = tx_bootstrap_ci(scores, labels, tau, args.alpha, n_boot=args.n_boot)
            ref_risk = m5_ref.get(rule, np.nan)
            rows.append({
                "month": month_label,
                "rule": rule,
                "threshold_tau": tau,
                "n_rows": len(df),
                "base_fraud_rate": base_rate,
                "n_approved": n_app,
                "n_empty": int(n_app == 0),
                "point_risk": risk,
                "month5_holdout_risk": ref_risk,
                "risk_delta_vs_m5": (risk - ref_risk) if np.isfinite(risk) and np.isfinite(ref_risk) else np.nan,
                "violates_alpha": bool(n_app > 0 and risk > args.alpha),
                **ci,
            })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote drift audit -> {args.out_csv}")


if __name__ == "__main__":
    main()
