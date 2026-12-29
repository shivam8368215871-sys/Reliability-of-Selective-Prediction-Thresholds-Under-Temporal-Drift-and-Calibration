#!/usr/bin/env python3
"""Three-way drift decomposition for selective approval failures."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def decompose_bins(cal_df: pd.DataFrame, test_df: pd.DataFrame, n_bins: int = 10) -> dict[str, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    c_bin = np.clip(np.digitize(cal_df["score"], edges) - 1, 0, n_bins - 1)
    t_bin = np.clip(np.digitize(test_df["score"], edges) - 1, 0, n_bins - 1)

    p_c = np.bincount(c_bin, minlength=n_bins) / max(len(cal_df), 1)
    p_t = np.bincount(t_bin, minlength=n_bins) / max(len(test_df), 1)

    r_c = np.array([
        float(cal_df.loc[c_bin == b, "label"].mean()) if np.any(c_bin == b) else 0.0
        for b in range(n_bins)
    ])
    r_t = np.array([
        float(test_df.loc[t_bin == b, "label"].mean()) if np.any(t_bin == b) else 0.0
        for b in range(n_bins)
    ])

    pi_c = float(cal_df["label"].mean())
    pi_t = float(test_df["label"].mean())
    return {
        "cal_fraud_rate": pi_c,
        "test_fraud_rate": pi_t,
        "total_risk_delta": pi_t - pi_c,
        "base_rate_shift": pi_t - pi_c,
        "covariate_score_shift": float(np.sum((p_t - p_c) * r_c)),
        "fraud_behavior_concept_shift": float(np.sum(p_t * (r_t - r_c))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    ev = pd.read_csv(args.eval_csv)
    cal_df = df[df["split"] == "calibration"]

    rows = []
    for split, g in df.groupby("split", sort=False):
        if split in {"train", "calibration"}:
            continue
        metrics = decompose_bins(cal_df, g)
        ev_split = ev[ev["split"] == split]
        metrics.update({
            "dataset": args.dataset,
            "split": split,
            "n_empty_approval_methods": int(ev_split["n_empty_approvals"].sum()) if not ev_split.empty else 0,
            "n_alpha_violations": int(ev_split["violates_alpha"].sum()) if not ev_split.empty else 0,
        })
        rows.append(metrics)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote {len(rows)} decomposition rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
