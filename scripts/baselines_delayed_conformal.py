#!/usr/bin/env python3
"""Unified delayed-label selective approval baselines and DG-CRM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compute_disclosure(
    dataset: str,
    delta_days: float,
    event_times_days: np.ndarray,
    next_window_start_days: float,
    mature_count: int,
    min_mature: int = 50,
) -> dict:
    t = np.asarray(event_times_days, dtype=float)
    span_days = float(t.max() - t.min()) if t.size else 0.0
    gap = float(next_window_start_days - t.max()) if t.size else 0.0
    status = "ACTIVE_FEEDBACK" if mature_count >= min_mature else "ZERO_SUPPORT_CEILING"
    return {
        "dataset": dataset,
        "delta_days": float(delta_days),
        "span_days": span_days,
        "gap": gap,
        "mature_count": int(mature_count),
        "gating_status": status,
    }


def evaluate_window_rule(
    risk_scores: np.ndarray,
    cal_scores: np.ndarray,
    cal_labels: np.ndarray,
    mature_scores: np.ndarray | None,
    mature_labels: np.ndarray | None,
    cal_weights: np.ndarray | None,
    alpha: float,
    method: str,
    aci_alpha_t: float | None = None,
    gamma: float = 0.02,
    slack_scale: float = 0.5,
    min_mature: int = 50,
) -> tuple[np.ndarray, float]:
    scores = np.asarray(risk_scores, dtype=float)
    s_cal = np.asarray(cal_scores, dtype=float)
    y_cal = np.asarray(cal_labels, dtype=float)

    if method == "conformal_static":
        q = float(np.quantile(s_cal, np.clip(1.0 - alpha, 0.0, 1.0)))
        return scores <= q, alpha

    if method == "weighted_conformal":
        w = np.ones_like(s_cal) if cal_weights is None else np.clip(cal_weights, 1e-6, 50.0)
        order = np.argsort(s_cal)
        cdf = np.cumsum(w[order]) / np.sum(w[order])
        idx = int(np.searchsorted(cdf, np.clip(1.0 - alpha, 0.0, 1.0), side="left"))
        q = float(s_cal[order][min(idx, len(s_cal) - 1)])
        return scores <= q, alpha

    if method == "aci_delayed":
        cur_alpha = float(alpha if aci_alpha_t is None else aci_alpha_t)
        q = float(np.quantile(s_cal, np.clip(1.0 - cur_alpha, 0.0, 1.0)))
        approve = scores <= q
        if mature_labels is not None and len(mature_labels) >= min_mature:
            err_rate = float(np.mean(mature_labels))
            next_alpha = float(np.clip(cur_alpha + gamma * (alpha - err_rate), 1e-4, 0.5))
        else:
            next_alpha = cur_alpha
        return approve, next_alpha

    if method == "rolling_recal":
        if mature_scores is not None and mature_labels is not None and len(mature_labels) >= min_mature:
            pool_s = np.concatenate([s_cal, mature_scores])
            pool_y = np.concatenate([y_cal, mature_labels])
        else:
            pool_s, pool_y = s_cal, y_cal
        candidates = np.unique(np.quantile(pool_s, np.linspace(0.1, 0.99, 90)))
        chosen = float(np.quantile(s_cal, 1.0 - alpha))
        for tau in reversed(candidates):
            mask = pool_s <= tau
            if np.any(mask) and float(np.mean(pool_y[mask])) <= alpha:
                chosen = float(tau)
                break
        return scores <= chosen, alpha

    if method == "dg_crm":
        base_q = float(np.quantile(s_cal, np.clip(1.0 - alpha, 0.0, 1.0)))
        if mature_scores is None or mature_labels is None or len(mature_labels) < min_mature:
            return scores <= base_q, alpha
        n_m = len(mature_labels)
        slack = slack_scale * np.sqrt(np.log(2.0 / max(alpha, 1e-4)) / (2.0 * n_m))
        best_tau = base_q
        for tau in sorted(np.unique(np.quantile(scores, np.linspace(0.2, 0.99, 80)))):
            mask = mature_scores <= tau
            if np.any(mask) and float(np.mean(mature_labels[mask])) + slack <= alpha:
                best_tau = max(best_tau, float(tau))
        return scores <= best_tau, alpha

    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--disclosure-json", type=Path, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--delta-days", type=float, default=30.0)
    parser.add_argument("--alpha", type=float, default=0.005)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    cal = df[df["split"] == "calibration"]
    if cal.empty:
        raise SystemExit("Missing split == 'calibration' rows.")

    has_time = "event_time_days" in df.columns
    cal_t = cal["event_time_days"].to_numpy(dtype=float) if has_time else np.arange(len(cal), dtype=float)
    next_start = float(cal_t.max()) + args.delta_days if args.delta_days <= 14 else float(cal_t.max()) + 1.0

    methods = ["conformal_static", "weighted_conformal", "aci_delayed", "rolling_recal", "dg_crm"]
    rows = []
    disclosures = []

    for split, g in df.groupby("split", sort=False):
        if split in {"train", "calibration"}:
            continue
        scores = g["score"].to_numpy(dtype=float)
        labels = g["label"].to_numpy(dtype=float)
        g_t = g["event_time_days"].to_numpy(dtype=float) if has_time else np.full(len(g), next_start + args.delta_days)
        window_start = float(g_t.min()) if len(g_t) else next_start

        mature_mask = (cal_t + args.delta_days) <= window_start
        mature_scores = cal.loc[mature_mask, "score"].to_numpy(dtype=float)
        mature_labels = cal.loc[mature_mask, "label"].to_numpy(dtype=float)

        disc = compute_disclosure(
            dataset=args.dataset,
            delta_days=args.delta_days,
            event_times_days=cal_t,
            next_window_start_days=window_start,
            mature_count=int(np.sum(mature_mask)),
        )
        disc["split"] = split
        disclosures.append(disc)

        bins = np.linspace(0.0, 1.0, 11)
        c_hist, _ = np.histogram(cal["score"].to_numpy(dtype=float), bins=bins, density=True)
        t_hist, _ = np.histogram(scores, bins=bins, density=True)
        ratios = np.clip((t_hist + 1e-6) / (c_hist + 1e-6), 0.1, 10.0)
        c_bins = np.clip(np.digitize(cal["score"].to_numpy(dtype=float), bins) - 1, 0, len(ratios) - 1)
        cal_weights = ratios[c_bins]

        aci_alpha = args.alpha
        for method in methods:
            approve, aci_alpha = evaluate_window_rule(
                risk_scores=scores,
                cal_scores=cal["score"].to_numpy(dtype=float),
                cal_labels=cal["label"].to_numpy(dtype=float),
                mature_scores=mature_scores,
                mature_labels=mature_labels,
                cal_weights=cal_weights,
                alpha=args.alpha,
                method=method,
                aci_alpha_t=aci_alpha,
            )
            n_app = int(np.sum(approve))
            rows.append({
                "dataset": args.dataset,
                "split": split,
                "delta_days": args.delta_days,
                "gating_status": disc["gating_status"],
                "mature_count": disc["mature_count"],
                "method": method,
                "n_total": len(g),
                "n_approved": n_app,
                "approve_rate": float(n_app / max(len(g), 1)),
                "n_empty_approvals": int(n_app == 0),
                "approved_risk": float(np.mean(labels[approve])) if n_app > 0 else np.nan,
                "violates_alpha": bool(n_app > 0 and np.mean(labels[approve]) > args.alpha),
            })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.disclosure_json.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    args.disclosure_json.write_text(json.dumps(disclosures, indent=2))
    print(f"Wrote {len(rows)} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
