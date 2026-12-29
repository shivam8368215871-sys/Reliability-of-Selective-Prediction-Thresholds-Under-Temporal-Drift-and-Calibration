#!/usr/bin/env python3
"""Multi-model, multi-split-seed approved-risk & drift audit with paired delta CIs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = [
    "xgb_unweighted",
    "xgb_pos_weighted",
    "lgbm_unweighted",
    "lgbm_pos_weighted",
    "logreg_l2_unweighted_C1",
    "logreg_l2_balanced_C1",
    "mlp_compact_unweighted",
    "mlp_torch_unweighted",
]


def select_threshold_by_approved_risk(scores: np.ndarray, labels: np.ndarray, alpha: float) -> float:
    order = np.argsort(scores)
    s_sorted, y_sorted = scores[order], labels[order]
    cum_n = np.arange(1, len(s_sorted) + 1)
    cum_risk = np.cumsum(y_sorted) / cum_n

    is_last_tie = np.empty(len(s_sorted), dtype=bool)
    is_last_tie[:-1] = s_sorted[:-1] != s_sorted[1:]
    is_last_tie[-1] = True

    valid = is_last_tie & (cum_risk <= alpha)
    if np.any(valid):
        return float(s_sorted[int(np.flatnonzero(valid)[-1])])
    eligible = np.flatnonzero(is_last_tie)
    return float(s_sorted[int(eligible[int(np.argmin(cum_risk[eligible]))])])


def resample_risk_stats(
    scores: np.ndarray, labels: np.ndarray, tau: float, alpha: float, n_boot: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(scores)
    rates = np.empty(n_boot, dtype=float)
    risks = np.full(n_boot, np.nan, dtype=float)
    exceeds = np.zeros(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mask = scores[idx] <= tau
        k = int(np.sum(mask))
        rates[b] = k / max(n, 1)
        if k > 0:
            r = float(np.mean(labels[idx][mask]))
            risks[b] = r
            exceeds[b] = float(r > alpha)
    return rates, risks, exceeds


def load_scores(pred_dir: Path, model: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    s = np.load(pred_dir / f"{model}_{split}.npz")["probs"].reshape(-1)
    y = pd.read_parquet(
        Path("data/processed/splits") / f"{split}.parquet",
        columns=["fraud_bool"],
    )["fraud_bool"].to_numpy(dtype=float)
    assert len(s) == len(y), f"Length mismatch for {model} {split}: {len(s)} vs {len(y)}"
    return np.asarray(s, dtype=float), y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("reports/predictions/phase3_baselines"))
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--split-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--out-csv", type=Path, default=Path("reports/v2_2_paper/multimodel_drift_audit.csv"))
    args = parser.parse_args()

    rows = []
    for model in MODELS:
        cal_path = args.pred_dir / f"{model}_calibration.npz"
        if not cal_path.exists():
            continue
        cal_s, cal_y = load_scores(args.pred_dir, model, "calibration")

        splits = [("calibration", cal_s, cal_y)]
        for split_name in ("test_w1", "test_w2"):
            p = args.pred_dir / f"{model}_{split_name}.npz"
            if p.exists():
                s, y = load_scores(args.pred_dir, model, split_name)
                splits.append((split_name, s, y))

        n = len(cal_s)
        for seed in args.split_seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            i1, i2 = int(0.5 * n), int(0.75 * n)
            cal_idx, sel_idx, hold_idx = perm[:i1], perm[i1:i2], perm[i2:]

            rules = {
                "cal": select_threshold_by_approved_risk(cal_s[cal_idx], cal_y[cal_idx], args.alpha),
                "sel": select_threshold_by_approved_risk(cal_s[sel_idx], cal_y[sel_idx], args.alpha),
                "pooled": select_threshold_by_approved_risk(
                    np.concatenate([cal_s[cal_idx], cal_s[sel_idx]]),
                    np.concatenate([cal_y[cal_idx], cal_y[sel_idx]]),
                    args.alpha,
                ),
            }

            eval_splits = [("holdout", cal_s[hold_idx], cal_y[hold_idx])] + splits[1:]

            for rule, tau in rules.items():
                h_mask = cal_s[hold_idx] <= tau
                h_risk = float(np.mean(cal_y[hold_idx][h_mask])) if np.any(h_mask) else np.nan
                _, h_boot_risks, h_boot_exc = resample_risk_stats(
                    cal_s[hold_idx], cal_y[hold_idx], tau, args.alpha, args.n_boot, rng
                )

                for split_name, s_eval, y_eval in eval_splits:
                    mask = s_eval <= tau
                    pt_risk = float(np.mean(y_eval[mask])) if np.any(mask) else np.nan
                    app_rates, boot_risks, boot_exc = resample_risk_stats(
                        s_eval, y_eval, tau, args.alpha, args.n_boot, rng
                    )
                    if split_name == "holdout":
                        delta_pt = np.nan
                        delta_lo = np.nan
                        delta_hi = np.nan
                    else:
                        deltas = boot_risks - h_boot_risks
                        valid_d = deltas[np.isfinite(deltas)]
                        delta_pt = (pt_risk - h_risk) if np.isfinite(pt_risk) and np.isfinite(h_risk) else np.nan
                        delta_lo = float(np.quantile(valid_d, 0.025)) if len(valid_d) else np.nan
                        delta_hi = float(np.quantile(valid_d, 0.975)) if len(valid_d) else np.nan

                    rows.append({
                        "model": model,
                        "split_seed": seed,
                        "rule": rule,
                        "threshold_tau": tau,
                        "eval_split": split_name,
                        "n_eval": len(s_eval),
                        "n_approved": int(np.sum(mask)),
                        "approve_rate_mean": float(np.mean(app_rates)),
                        "point_risk": pt_risk,
                        "risk_ci_lo": float(np.nanquantile(boot_risks, 0.025)),
                        "risk_ci_hi": float(np.nanquantile(boot_risks, 0.975)),
                        "share_resamples_above_limit": float(np.mean(boot_exc)),
                        "holdout_point_risk": h_risk,
                        "holdout_share_resamples_above_limit": float(np.mean(h_boot_exc)),
                        "delta_risk_point": delta_pt,
                        "delta_risk_ci_lo": delta_lo,
                        "delta_risk_ci_hi": delta_hi,
                    })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote {len(rows)} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
