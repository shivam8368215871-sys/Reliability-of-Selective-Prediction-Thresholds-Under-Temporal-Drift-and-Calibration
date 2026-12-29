from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

TARGET_RISK = 0.005
APPROVAL_GRID = (0.50, 0.60, 0.70)


def _select_tx_cols(raw_dir: Path, max_cols: int) -> list[str]:
    header = pd.read_csv(raw_dir / "train_transaction.csv", nrows=0).columns.tolist()
    must_have = [c for c in ("TransactionID", "TransactionDT", "isFraud") if c in header]
    non_v = [c for c in header if not c.startswith("V") and c not in must_have]
    v_cols = [c for c in header if c.startswith("V")]

    budget = max(0, max_cols - len(must_have))
    base_keep = non_v[: min(len(non_v), max(15, budget // 2))]
    v_keep = v_cols[: max(0, budget - len(base_keep))]
    return must_have + base_keep + v_keep


def load_ieee_cis(raw_dir: Path, max_cols: int = 60, max_identity_cols: int = 15) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    tx_cols = _select_tx_cols(raw_dir, max_cols=max_cols)
    tx = pd.read_csv(raw_dir / "train_transaction.csv", usecols=tx_cols, low_memory=False)

    id_path = raw_dir / "train_identity.csv"
    if id_path.exists() and max_identity_cols > 0:
        id_header = pd.read_csv(id_path, nrows=0).columns.tolist()
        id_cols = ["TransactionID"] + [c for c in id_header if c != "TransactionID"][:max_identity_cols]
        ident = pd.read_csv(id_path, usecols=id_cols, low_memory=False).drop_duplicates("TransactionID")
        tx = tx.merge(ident, on="TransactionID", how="left", copy=False)
        del ident
        gc.collect()

    order = np.argsort(tx["TransactionDT"].to_numpy(dtype=np.int64), kind="mergesort")
    tx = tx.iloc[order].reset_index(drop=True)
    del order

    dt = tx["TransactionDT"].to_numpy(dtype=np.int64)
    y = tx["isFraud"].to_numpy(dtype=np.float32)

    drop_cols = [c for c in ("TransactionID", "TransactionDT", "isFraud") if c in tx.columns]
    tx.drop(columns=drop_cols, inplace=True)

    for col in tx.columns:
        s = tx[col]
        if pd.api.types.is_numeric_dtype(s):
            tx[col] = pd.to_numeric(s, errors="coerce").astype(np.float32)
        else:
            as_str = s.astype(str)
            freq = as_str.value_counts(normalize=True)
            tx[col] = as_str.map(freq).fillna(0.0).astype(np.float32)

    gc.collect()
    return tx, dt, y


def assign_time_windows(dt: np.ndarray) -> np.ndarray:
    days = dt / 86400.0
    q = np.quantile(days, [0.0, 0.65, 0.80, 0.90, 1.0])
    labels = np.array(["train", "calibration", "test_w1", "test_w2"], dtype=object)
    idx = np.clip(np.digitize(days, q[1:-1], right=True), 0, 3)
    return labels[idx]


def select_tau_low(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    target_risk: float = TARGET_RISK,
    fallback_tau: float = 0.05,
) -> tuple[float, bool, float]:
    grid = np.unique(np.concatenate([np.geomspace(0.001, 0.05, 40), np.linspace(0.05, 0.50, 46)]))
    valid = [t for t in grid if (p_cal <= t).any() and float(y_cal[p_cal <= t].mean()) <= target_risk]
    min_risk = min(
        (float(y_cal[p_cal <= t].mean()) for t in grid if (p_cal <= t).any()),
        default=float("nan"),
    )
    if valid:
        return float(max(valid)), False, min_risk
    # Target unreachable on calibration: pick lowest-risk non-empty threshold (conservative abstention)
    best_t = min(
        (t for t in grid if (p_cal <= t).any()),
        key=lambda t: (float(y_cal[p_cal <= t].mean()), -float((p_cal <= t).mean())),
        default=fallback_tau,
    )
    return float(best_t), True, min_risk


def eval_split(name: str, y: np.ndarray, p: np.ndarray, tau_low: float, method: str, seed: int) -> dict:
    approve_mask = p <= tau_low
    n_approved = int(approve_mask.sum())
    n_total = int(len(y))
    if n_approved == 0:
        return {
            "model": "hgb_ieee_cis",
            "method": method,
            "split": name,
            "seed": seed,
            "n_total": n_total,
            "tau_used": float(tau_low),
            "n_valid": 0,
            "n_empty_approvals": 1,
            "empty_approval_rate": 1.0,
            "viol_rate": np.nan,
            "risk_mean": np.nan,
            "approve_rate_mean": 0.0,
            "decline_rate_mean": 1.0,
        }
    risk = float(y[approve_mask].mean())
    return {
        "model": "hgb_ieee_cis",
        "method": method,
        "split": name,
        "seed": seed,
        "n_total": n_total,
            "tau_used": float(tau_low),
        "n_valid": 1,
        "n_empty_approvals": 0,
        "empty_approval_rate": 0.0,
        "viol_rate": float(risk > TARGET_RISK),
        "risk_mean": risk,
        "approve_rate_mean": float(approve_mask.mean()),
        "decline_rate_mean": float((~approve_mask).mean()),
    }


def bootstrap_windows(rows_df: pd.DataFrame, n_boot: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_df = rows_df[rows_df["split"].isin(["test_w1", "test_w2"])]
    months = np.array(sorted(test_df["split"].dropna().unique()))
    out = []
    for method, grp in test_df.groupby("method"):
        by_m = {m: grp.loc[grp["split"] == m, "risk_mean"].dropna().to_numpy() for m in months}
        if len(months) == 0 or any(len(v) == 0 for v in by_m.values()):
            continue
        br, bv = [], []
        for _ in range(n_boot):
            sm = rng.choice(months, size=len(months), replace=True)
            draws = np.concatenate([rng.choice(by_m[m], size=len(by_m[m]), replace=True) for m in sm])
            br.append(float(np.mean(draws)))
            bv.append(float(np.mean(draws > TARGET_RISK)))
        out.append({
            "method": method,
            "months_included": ",".join(months),
            "risk_ci95_low": float(np.percentile(br, 2.5)),
            "risk_ci95_high": float(np.percentile(br, 97.5)),
            "viol_ci95_low": float(np.percentile(bv, 2.5)),
            "viol_ci95_high": float(np.percentile(bv, 97.5)),
        })
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ieee_cis"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/v2_1_ieee_cis"))
    parser.add_argument("--delta-days", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-cols", type=int, default=60)
    parser.add_argument("--max-iter", type=int, default=60)
    parser.add_argument("--max-bins", type=int, default=64)
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    X_df, dt, y = load_ieee_cis(args.raw_dir, max_cols=args.max_cols)
    splits = assign_time_windows(dt)

    delta_sec = args.delta_days * 86400
    w1_idx = np.flatnonzero(splits == "test_w1")
    w2_idx = np.flatnonzero(splits == "test_w2")
    test_w1_start = int(dt[w1_idx].min())

    cal_mask = (splits == "calibration") & ((dt + delta_sec) <= test_w1_start)
    if int(cal_mask.sum()) < 1000:
        cal_mask = splits == "calibration"
    cal_idx = np.flatnonzero(cal_mask)

    train_idx = np.flatnonzero(splits == "train")
    if args.max_train_rows > 0 and len(train_idx) > args.max_train_rows:
        # Keep the most recent chronological rows inside the train window
        train_idx = train_idx[-args.max_train_rows :]

    X_train = X_df.iloc[train_idx].to_numpy(copy=False)
    y_train = y[train_idx]
    X_cal = X_df.iloc[cal_idx].to_numpy(copy=False)
    y_cal = y[cal_idx]
    X_w1 = X_df.iloc[w1_idx].to_numpy(copy=False)
    y_w1 = y[w1_idx]
    X_w2 = X_df.iloc[w2_idx].to_numpy(copy=False)
    y_w2 = y[w2_idx]

    del X_df, splits, dt, train_idx, cal_idx, w1_idx, w2_idx
    gc.collect()

    records = []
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

        tau_fixed = 0.05
        tau_conf, conf_fallback, cal_min_risk = select_tau_low(y_cal, p_cal, TARGET_RISK, fallback_tau=tau_fixed)

        for split_name, y_s, p_s, tau, method in (
            ("test_w1", y_w1, p_w1, tau_fixed, "fixed"),
            ("test_w2", y_w2, p_w2, tau_fixed, "fixed"),
            ("test_w1", y_w1, p_w1, tau_conf, "conformal"),
            ("test_w2", y_w2, p_w2, tau_conf, "conformal"),
        ):
            records.append(eval_split(split_name, y_s, p_s, tau, method, seed))

        del clf, p_cal, p_w1, p_w2
        gc.collect()

    res = pd.DataFrame(records)
    res.to_csv(args.out_dir / "per_model_summary.csv", index=False)

    pooled = res.groupby(["method", "split"], as_index=False).agg(
        n_total=("n_total", "sum"),
        n_valid=("n_valid", "sum"),
        n_empty_approvals=("n_empty_approvals", "sum"),
        viol_rate=("viol_rate", "mean"),
        risk_mean=("risk_mean", "mean"),
        approve_rate_mean=("approve_rate_mean", "mean"),
        decline_rate_mean=("decline_rate_mean", "mean"),
    )
    pooled["scope_label"] = "ieee_cis_single_model_hgb"
    pooled.to_csv(args.out_dir / "pooled_summary_labeled.csv", index=False)

    pooled[pooled["risk_mean"] <= TARGET_RISK].to_csv(args.out_dir / "iso_risk_comparison.csv", index=False)

    iso_app = []
    for target_app in APPROVAL_GRID:
        tmp = pooled.dropna(subset=["approve_rate_mean"]).copy()
        tmp["target_approve_rate"] = target_app
        tmp["abs_app_gap"] = (tmp["approve_rate_mean"] - target_app).abs()
        iso_app.append(tmp.sort_values("abs_app_gap").groupby("method", as_index=False).first())
    if iso_app:
        pd.concat(iso_app, ignore_index=True).to_csv(args.out_dir / "iso_approval_comparison.csv", index=False)

    bootstrap_windows(res).to_csv(args.out_dir / "test_month_bootstrap_ci.csv", index=False)

    meta = {
        "dataset": "IEEE_CIS_train_chronological",
        "delta_label_delay_days": args.delta_days,
        "cal_rows": int(len(y_cal)),
        "cal_min_risk": float(cal_min_risk),
        "conformal_used_fallback": bool(conf_fallback),
        "max_cols": args.max_cols,
        "max_iter": args.max_iter,
        "max_bins": args.max_bins,
        "max_train_rows": args.max_train_rows,
        "test_note": "test_transaction.csv lacks ground-truth labels; test_w1/test_w2 are chronological tail slices of train_transaction.csv.",
    }
    (args.out_dir / "disclosures.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
