from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

TARGET_RISK = 0.005
APPROVAL_GRID = (0.50, 0.60, 0.70)
DEFAULT_SPLITS = ("test_w1", "test_w2")
EXCLUDED_FROM_HEADLINE = {"saer_adapt"}


def summarize_slice(g: pd.DataFrame, scope_label: str) -> dict:
    n_total = int(len(g))
    if "n_approved" in g.columns:
        empty_mask = g["n_approved"].fillna(0) == 0
    elif "approved_nothing_rate" in g.columns:
        empty_mask = g["approved_nothing_rate"].fillna(0) >= 1.0
    else:
        empty_mask = g["risk_approved"].isna()

    n_empty = int(empty_mask.sum())
    valid = g[~empty_mask & g["risk_approved"].notna()].copy()
    n_valid = int(len(valid))

    if "violation" in valid.columns:
        viol_series = valid["violation"].astype(float)
    else:
        viol_series = (valid["risk_approved"].astype(float) > TARGET_RISK).astype(float)

    return {
        "scope_label": scope_label,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_empty_approvals": n_empty,
        "empty_approval_rate": (n_empty / n_total) if n_total else np.nan,
        "viol_rate": float(viol_series.mean()) if n_valid else np.nan,
        "risk_mean": float(valid["risk_approved"].mean()) if n_valid else np.nan,
        "approve_rate_mean": float(valid["approve_rate"].mean()) if (n_valid and "approve_rate" in valid.columns) else np.nan,
        "decline_rate_mean": float(valid["decline_rate"].mean()) if (n_valid and "decline_rate" in valid.columns) else np.nan,
    }


def bootstrap_test_months(df: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = np.array(sorted(df["split"].dropna().unique()))
    rows = []

    for (method, cal_frac), grp in df.groupby(["method", "cal_frac"], dropna=False):
        by_month = {
            m: grp.loc[grp["split"] == m, "risk_approved"].dropna().to_numpy()
            for m in months
        }
        if len(months) == 0 or any(len(v) == 0 for v in by_month.values()):
            continue

        boot_risk, boot_viol = [], []
        for _ in range(n_boot):
            sampled_months = rng.choice(months, size=len(months), replace=True)
            draws = np.concatenate([
                rng.choice(by_month[m], size=len(by_month[m]), replace=True)
                for m in sampled_months
            ])
            boot_risk.append(float(np.mean(draws)))
            boot_viol.append(float(np.mean(draws > TARGET_RISK)))

        rows.append({
            "method": method,
            "cal_frac": cal_frac,
            "months_included": ",".join(months),
            "risk_ci95_low": float(np.percentile(boot_risk, 2.5)),
            "risk_ci95_high": float(np.percentile(boot_risk, 97.5)),
            "viol_ci95_low": float(np.percentile(boot_viol, 2.5)),
            "viol_ci95_high": float(np.percentile(boot_viol, 97.5)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-log", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--delta-days", type=int, required=True)
    parser.add_argument("--ltt-note", type=str, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_log)

    quarantined = df[df["method"].isin(EXCLUDED_FROM_HEADLINE)]
    if not quarantined.empty:
        q_dir = args.out_dir / "appendix_quarantine" / "phase8_oracle_ablation"
        q_dir.mkdir(parents=True, exist_ok=True)
        quarantined.to_csv(q_dir / "quarantined_saer_adapt_rows.csv", index=False)
    df = df[~df["method"].isin(EXCLUDED_FROM_HEADLINE)].copy()

    df = df[df["split"].isin(args.splits)].copy()

    group_model_cols = [c for c in ["model", "calibrator"] if c in df.columns]
    per_model_rows = []
    for keys, grp in df.groupby(group_model_cols + ["method", "split", "cal_frac"], dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = summarize_slice(grp, scope_label="per_model")
        rec.update(dict(zip(group_model_cols + ["method", "split", "cal_frac"], keys)))
        per_model_rows.append(rec)
    per_model_df = pd.DataFrame(per_model_rows)
    per_model_df.to_csv(args.out_dir / "per_model_summary.csv", index=False)

    pooled_rows = []
    for keys, grp in df.groupby(["method", "split", "cal_frac"], dropna=False):
        method, split, cal_frac = keys
        rec = summarize_slice(grp, scope_label="pooled_all_models_DO_NOT_TREAT_AS_SINGLE_MODEL")
        rec.update({
            "method": method,
            "split": split,
            "cal_frac": cal_frac,
            "n_models_pooled": int(grp["model"].nunique()) if "model" in grp.columns else 1,
        })
        pooled_rows.append(rec)
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(args.out_dir / "pooled_summary_labeled.csv", index=False)

    iso_risk = pooled_df[pooled_df["risk_mean"] <= TARGET_RISK].copy()
    iso_risk.to_csv(args.out_dir / "iso_risk_comparison.csv", index=False)

    iso_app_parts = []
    if "approve_rate_mean" in pooled_df.columns:
        for target_app in APPROVAL_GRID:
            tmp = pooled_df.dropna(subset=["approve_rate_mean"]).copy()
            tmp["target_approve_rate"] = target_app
            tmp["abs_app_gap"] = (tmp["approve_rate_mean"] - target_app).abs()
            best = tmp.sort_values("abs_app_gap").groupby(["method", "split", "cal_frac"], as_index=False).first()
            iso_app_parts.append(best)
    if iso_app_parts:
        pd.concat(iso_app_parts, ignore_index=True).to_csv(args.out_dir / "iso_approval_comparison.csv", index=False)

    boot_df = bootstrap_test_months(df)
    boot_df.to_csv(args.out_dir / "test_month_bootstrap_ci.csv", index=False)

    manifest = {
        "dataset": "BAF_only",
        "month_mapping": {"train": "0-4", "calibration": "5", "test_w1": "6", "test_w2": "7"},
        "month_5_holdout_status": "not_present_as_separate_post_test_w2_split_month_5_is_calibration",
        "splits_evaluated": list(args.splits),
        "delta_label_delay_days": args.delta_days,
        "ltt_disclosure": args.ltt_note,
        "phase8_saer_adapt_status": "dropped_from_headline_quarantined_oracle_pi_check",
        "empty_approval_rule": "counted_separately_excluded_from_violation_denominator",
    }
    (args.out_dir / "disclosures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
