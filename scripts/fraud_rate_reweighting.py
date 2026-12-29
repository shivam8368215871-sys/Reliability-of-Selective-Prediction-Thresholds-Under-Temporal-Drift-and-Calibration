#!/usr/bin/env python3
"""Fraud-rate reweighting of approved risk, computed from audit_rows.csv files.

Run from the project root. For each case the observed approved risk is compared
with the risk at the calibration month's fraud rate, holding P(approve | class).
"""
from pathlib import Path
import numpy as np
import pandas as pd

B = 2000
SETS = {
    "BAF": dict(
        path="reports/baf_audit/audit_rows.csv",
        cal=(1411, 119323),
        hold_n=29831,
        windows={"test_w1": (1450, 108168), "test_w2": (1428, 96843)},
    ),
    "IEEE-CIS": dict(
        path="reports/ieee_audit/audit_rows.csv",
        cal=(3898, 98615),
        hold_n=24654,
        windows={"test_w1": (2850, 83571), "test_w2": (3213, 92427)},
    ),
}


def reweight(app_fraud, app_legit, pos, n, pi0):
    pos = np.asarray(pos, dtype=float)
    leg = np.asarray(n - pos, dtype=float)
    q1 = np.where(pos > 0, app_fraud / np.maximum(pos, 1.0), np.nan)
    q0 = np.where(leg > 0, app_legit / np.maximum(leg, 1.0), np.nan)
    num = pi0 * q1
    den = num + (1.0 - pi0) * q0
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def safe_quantile(arr, qs):
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return [np.nan for _ in qs]
    return np.quantile(valid, qs).tolist()


rng = np.random.default_rng(0)
out = []

for name, cfg in SETS.items():
    csv_path = Path(cfg["path"])
    if not csv_path.exists():
        print(f"[skip] {name}: missing {csv_path}")
        continue

    d = pd.read_csv(csv_path)
    d = d[d["rule"].isin(["point_cal", "point_sel", "point_pooled"])]
    d = d[~d["model"].str.startswith("mlp_compact")]
    if name == "IEEE-CIS":
        d = d[d["model"] == "hgb"]

    cpos, cn = cfg["cal"]
    pi0 = cpos / cn

    hold_df = d[d["split"] == "holdout"].copy()
    if hold_df.duplicated(["model", "seed", "rule"]).any():
        raise ValueError(f"{name}: duplicate holdout rows for (model, seed, rule)")
    hold = hold_df.set_index(["model", "seed", "rule"])

    for split, (pos, n) in cfg["windows"].items():
        sub = d[d["split"] == split]
        for r in sub.itertuples():
            key = (r.model, r.seed, r.rule)
            if key not in hold.index:
                continue
            h = hold.loc[key]

            n_app = int(np.clip(round(r.approve_rate * n), 0, n))
            bad = int(np.clip(round(r.risk * n_app), 0, min(n_app, pos)))
            good = n_app - bad
            leg_total = n - pos
            if good > leg_total:
                good = leg_total
                bad = max(0, n_app - good)

            matched = float(reweight(bad, good, pos, n, pi0))
            h_app = int(np.clip(round(h.approve_rate * cfg["hold_n"]), 0, cfg["hold_n"]))

            cells = np.array(
                [bad, good, max(0, pos - bad), max(0, leg_total - good)],
                dtype=float,
            )
            total_cells = cells.sum()
            cells = cells / total_cells if total_cells > 0 else np.full(4, 0.25)

            x = rng.multinomial(n, cells, size=B)
            bpos = x[:, 0] + x[:, 2]
            bpi0 = rng.binomial(cn, pi0, size=B) / cn
            bm = reweight(x[:, 0], x[:, 1], bpos, n, bpi0)

            bapp = x[:, 0] + x[:, 1]
            bobs = np.where(bapp > 0, x[:, 0] / np.where(bapp > 0, bapp, 1), np.nan)

            if h_app > 0:
                bh = rng.binomial(h_app, np.clip(h.risk, 0.0, 1.0), size=B) / h_app
            else:
                bh = np.full(B, np.nan)

            rate_lo, rate_hi = safe_quantile(bobs - bm, [0.025, 0.975])
            within_lo, within_hi = safe_quantile(bm - bh, [0.025, 0.975])

            out.append(dict(
                dataset=name, model=r.model, seed=r.seed, rule=r.rule, split=split,
                holdout=h.risk, observed=r.risk, matched=matched,
                rate_part=r.risk - matched, rate_lo=rate_lo, rate_hi=rate_hi,
                within_part=matched - h.risk, within_lo=within_lo, within_hi=within_hi,
                n_bootstrap_nan_rate=int((~np.isfinite(bobs - bm)).sum()),
            ))

res = pd.DataFrame(out)
out_path = Path("reports/fraud_rate_reweighting.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(out_path, index=False)

res["rate_up"] = res["rate_lo"] > 0
res["rate_down"] = res["rate_hi"] < 0
res["within_up"] = res["within_lo"] > 0
res["within_down"] = res["within_hi"] < 0

g = res.groupby(["dataset", "split"])
print((g[["holdout", "observed", "matched", "rate_part", "within_part"]].mean() * 100).round(3).to_string())
print(g[["rate_up", "rate_down", "within_up", "within_down"]].sum().to_string())
print(g.size())
