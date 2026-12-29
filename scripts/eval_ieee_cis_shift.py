from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ieee_cis import (
    TARGET_RISK,
    assign_time_windows,
    eval_split,
    load_ieee_cis,
    select_tau_low,
)


def fit_isotonic_calibrator(y_fit: np.ndarray, p_fit: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(p_fit.astype(np.float64), y_fit.astype(np.float64))
    return iso


def aci_threshold(
    tau_init: float,
    y_prev: np.ndarray,
    p_prev: np.ndarray,
    target_risk: float = TARGET_RISK,
    gamma: float = 0.05,
    chunk_size: int = 2048,
) -> tuple[float, list[float]]:
    tau = float(tau_init)
    history = [tau]
    n = len(y_prev)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        mask = p_prev[start:end] <= tau
        if mask.any():
            err = float(y_prev[start:end][mask].mean() > target_risk)
        else:
            err = 0.0
        # Positive error -> tighten threshold (lower approval risk); zero error -> gently relax
        step = gamma * (err - 0.10)
        tau = float(np.clip(tau * np.exp(-step), 0.001, 0.25))
        history.append(tau)
    return tau, history


def rolling_recal_threshold(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    y_mature: np.ndarray,
    p_mature: np.ndarray,
    target_risk: float = TARGET_RISK,
    cal_weight: float = 0.4,
) -> tuple[float, bool, float]:
    tau_cal, _, _ = select_tau_low(y_cal, p_cal, target_risk=target_risk)
    if len(y_mature) < 500:
        return tau_cal, True, float("nan")
    tau_mat, fb_mat, min_mat = select_tau_low(y_mature, p_mature, target_risk=target_risk, fallback_tau=tau_cal)
    blended = float(np.clip(cal_weight * tau_cal + (1.0 - cal_weight) * tau_mat, 0.001, 0.25))
    return blended, fb_mat, min_mat




def eval_intrawindow_rolling(
    dt_tail: np.ndarray,
    y_tail: np.ndarray,
    p_tail: np.ndarray,
    tau_init: float,
    delta_days: int,
    n_blocks: int = 4,
    target_risk: float = TARGET_RISK,
) -> list[dict]:
    delta_sec = delta_days * 86400
    edges = np.linspace(0, len(y_tail), n_blocks + 1, dtype=int)
    rows = []
    tau_aci = float(tau_init)
    for b in range(n_blocks):
        s, e = edges[b], edges[b + 1]
        if e <= s:
            continue
        block_start = int(dt_tail[s])
        mature_mask = (dt_tail[:s] + delta_sec) <= block_start
        if mature_mask.any():
            tau_aci, _ = aci_threshold(
                tau_aci,
                y_tail[:s][mature_mask],
                p_tail[:s][mature_mask],
                target_risk=target_risk,
            )
            tau_roll, _, _ = rolling_recal_threshold(
                y_tail[:s][mature_mask],
                p_tail[:s][mature_mask],
                y_tail[:s][mature_mask],
                p_tail[:s][mature_mask],
                target_risk=target_risk,
                cal_weight=0.25,
            )
        else:
            tau_roll = float(tau_init)

        n_mature = int(mature_mask.sum())
        for method, tau_b in (("tail_static", tau_init), ("tail_aci", tau_aci), ("tail_rolling", tau_roll)):
            mask = p_tail[s:e] <= tau_b
            risk = float(y_tail[s:e][mask].mean()) if mask.any() else float("nan")
            rows.append({
                "block": f"tail_b{b}",
                "method": method,
                "n_total": int(e - s),
                "n_mature_prior": n_mature,
                "tau_used": float(tau_b),
                "risk_mean": risk,
                "viol": float(risk > target_risk) if mask.any() else float("nan"),
                "approve_rate_mean": float(mask.mean()),
                "n_empty_approvals": int(not mask.any()),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ieee_cis"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/v2_1_ieee_cis_shift"))
    parser.add_argument("--delta-days", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-cols", type=int, default=60)
    parser.add_argument("--max-iter", type=int, default=60)
    parser.add_argument("--max-bins", type=int, default=64)
    parser.add_argument("--max-train-rows", type=int, default=150000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    X_df, dt, y = load_ieee_cis(args.raw_dir, max_cols=args.max_cols)
    splits = assign_time_windows(dt)

    delta_sec = args.delta_days * 86400
    w1_idx = np.flatnonzero(splits == "test_w1")
    w2_idx = np.flatnonzero(splits == "test_w2")
    test_w1_start = int(dt[w1_idx].min())
    test_w2_start = int(dt[w2_idx].min())

    cal_mask = (splits == "calibration") & ((dt + delta_sec) <= test_w1_start)
    if int(cal_mask.sum()) < 1000:
        cal_mask = splits == "calibration"
    cal_idx = np.flatnonzero(cal_mask)

    # Mature test_w1 labels available before test_w2 under DELTA gating
    w1_mature_mask = (splits == "test_w1") & ((dt + delta_sec) <= test_w2_start)
    w1_mature_idx = np.flatnonzero(w1_mature_mask)

    train_idx = np.flatnonzero(splits == "train")
    if args.max_train_rows > 0 and len(train_idx) > args.max_train_rows:
        train_idx = train_idx[-args.max_train_rows :]

    X_train = X_df.iloc[train_idx].to_numpy(copy=False)
    y_train = y[train_idx]
    X_cal = X_df.iloc[cal_idx].to_numpy(copy=False)
    y_cal = y[cal_idx]
    X_w1 = X_df.iloc[w1_idx].to_numpy(copy=False)
    y_w1 = y[w1_idx]
    X_w2 = X_df.iloc[w2_idx].to_numpy(copy=False)
    y_w2 = y[w2_idx]

    # Map mature indices relative to X_w1
    w1_pos_map = {orig: pos for pos, orig in enumerate(w1_idx)}
    w1_mature_pos = np.array([w1_pos_map[i] for i in w1_mature_idx if i in w1_pos_map], dtype=np.int64)

    dt_w1, dt_w2 = dt[w1_idx], dt[w2_idx]
    del X_df, splits, dt, train_idx, cal_idx, w1_idx, w2_idx, w1_mature_idx
    gc.collect()

    records = []
    tau_log = []

    for seed in args.seeds:
        clf = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=0.06,
            max_bins=args.max_bins,
            early_stopping=True,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        p_cal = clf.predict_proba(X_cal)[:, 1]
        p_w1 = clf.predict_proba(X_w1)[:, 1]
        p_w2 = clf.predict_proba(X_w2)[:, 1]

        # 1. Static conformal baseline
        tau_static, fb_static, _ = select_tau_low(y_cal, p_cal, TARGET_RISK)
        records.append(eval_split("test_w1", y_w1, p_w1, tau_static, "conformal_static", seed))
        records.append(eval_split("test_w2", y_w2, p_w2, tau_static, "conformal_static", seed))

        # 2. Chronological sub-split isotonic calibration
        mid = len(y_cal) // 2
        iso = fit_isotonic_calibrator(y_cal[:mid], p_cal[:mid])
        p_cal_iso = iso.transform(p_cal[mid:])
        p_w1_iso = iso.transform(p_w1)
        p_w2_iso = iso.transform(p_w2)
        tau_iso, fb_iso, _ = select_tau_low(y_cal[mid:], p_cal_iso, TARGET_RISK)
        records.append(eval_split("test_w1", y_w1, p_w1_iso, tau_iso, "conformal_isotonic", seed))
        records.append(eval_split("test_w2", y_w2, p_w2_iso, tau_iso, "conformal_isotonic", seed))

        # 3. ACI updated on mature test_w1 feedback before test_w2
        tau_w2_aci, _ = aci_threshold(
            tau_static,
            y_w1[w1_mature_pos],
            p_w1[w1_mature_pos],
            target_risk=TARGET_RISK,
        )
        records.append(eval_split("test_w1", y_w1, p_w1, tau_static, "aci", seed))
        records.append(eval_split("test_w2", y_w2, p_w2, tau_w2_aci, "aci", seed))

        # 4. Rolling recalibration blending cal + mature test_w1
        tau_w2_roll, fb_roll, min_roll = rolling_recal_threshold(
            y_cal,
            p_cal,
            y_w1[w1_mature_pos],
            p_w1[w1_mature_pos],
            target_risk=TARGET_RISK,
        )
        records.append(eval_split("test_w1", y_w1, p_w1, tau_static, "rolling_recal", seed))
        records.append(eval_split("test_w2", y_w2, p_w2, tau_w2_roll, "rolling_recal", seed))

        tau_log.append({
            "seed": seed,
            "n_w1_mature": int(len(w1_mature_pos)),
            "tau_static": tau_static,
            "tau_iso": tau_iso,
            "tau_w2_aci": tau_w2_aci,
            "tau_w2_roll": tau_w2_roll,
            "fb_static": fb_static,
            "fb_iso": fb_iso,
            "fb_roll": fb_roll,
            "min_roll": min_roll,
        })

        p_w1_last, p_w2_last = p_w1, p_w2
        del clf, iso, p_cal, p_w1, p_w2, p_cal_iso, p_w1_iso, p_w2_iso
        gc.collect()

    res = pd.DataFrame(records)
    res.to_csv(args.out_dir / "per_model_summary.csv", index=False)
    tail_rows = eval_intrawindow_rolling(
        np.concatenate([dt_w1, dt_w2]),
        np.concatenate([y_w1, y_w2]),
        np.concatenate([p_w1_last, p_w2_last]),
        tau_init=tau_log[-1]["tau_static"],
        delta_days=args.delta_days,
    )
    pd.DataFrame(tail_rows).to_csv(args.out_dir / "intrawindow_tail_summary.csv", index=False)

    pooled = res.groupby(["method", "split"], as_index=False).agg(
        n_total=("n_total", "sum"),
        n_valid=("n_valid", "sum"),
        n_empty_approvals=("n_empty_approvals", "sum"),
        viol_rate=("viol_rate", "mean"),
        risk_mean=("risk_mean", "mean"),
        approve_rate_mean=("approve_rate_mean", "mean"),
        decline_rate_mean=("decline_rate_mean", "mean"),
    )
    pooled["scope_label"] = "ieee_cis_shift_ablation"
    pooled.to_csv(args.out_dir / "pooled_summary_labeled.csv", index=False)
    (args.out_dir / "thresholds.json").write_text(json.dumps(tau_log, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
