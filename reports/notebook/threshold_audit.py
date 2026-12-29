#!/usr/bin/env python3
"""Threshold rules, remedies and change-in-risk intervals for any dataset.

Needs <pred-dir>/<model>_{calibration,test_w1,test_w2}.npz (key "probs") and
<labels-dir>/{calibration,test_w1,test_w2}.parquet (column "fraud_bool"),
with fallback to <split>.npz if parquet is absent.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

# Settings: fix these before looking at test results.
ALPHA, MARGIN_ALPHA, DELTA, GAMMA = 0.005, 0.004, 0.10, 1.0
SEEDS, N_BOOT = range(5), 2000
SPLITS = ("calibration", "test_w1", "test_w2")


def point_tau(s, y, alpha):
    """Largest cutoff whose approved fraud rate is <= alpha (-inf: approve none)."""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    if s.size == 0:
        return -np.inf
    order = np.argsort(s, kind="stable")
    s, y = s[order], y[order]
    risk = np.cumsum(y) / np.arange(1, len(s) + 1)
    end = np.r_[s[1:] != s[:-1], True]
    ok = np.flatnonzero((risk <= alpha) & end)
    return float(s[ok[-1]]) if ok.size else -np.inf


def ltt_tau(s_grid, s, y, alpha, delta):
    """Learn then Test: fixed-sequence binomial tests, strict to loose.
    The grid comes from s_grid, which must not overlap the testing data (s, y)."""
    s_grid = np.asarray(s_grid, dtype=float)
    if s_grid.size == 0 or len(s) == 0:
        return -np.inf
    best = -np.inf
    for tau in np.unique(np.quantile(s_grid, np.linspace(0.30, 0.999, 150))):
        approved = s <= tau
        n, k = int(approved.sum()), int(y[approved].sum())
        if n == 0 or binom.cdf(k, n, alpha) > delta:
            break
        best = float(tau)
    return best


def counts(s, y, tau):
    approved = s <= tau
    n_app, bad = int(approved.sum()), int(y[approved].sum())
    return n_app, bad, len(s)


def risk_of(c):
    return c[1] / c[0] if c[0] else np.nan


def boot_risk(c, rng, n_boot=N_BOOT):
    """Transaction bootstrap of approved risk, drawn from the three cell counts."""
    n_app, bad, n = c
    if n <= 0:
        return np.full(n_boot, np.nan)
    p = np.array([bad, n_app - bad, n - n_app], dtype=float) / n
    p = np.clip(p, 0.0, 1.0)
    p_sum = p.sum()
    if p_sum <= 0:
        return np.full(n_boot, np.nan)
    p /= p_sum
    draw = rng.multinomial(n, p, size=n_boot)
    k = draw[:, 0] + draw[:, 1]
    return np.divide(draw[:, 0], k, out=np.full(n_boot, np.nan), where=k > 0)


def load_labels(labels_dir, split):
    pq = labels_dir / f"{split}.parquet"
    if pq.exists():
        return pd.read_parquet(pq, columns=["fraud_bool"])["fraud_bool"].to_numpy(float)
    npz = labels_dir / f"{split}.npz"
    if npz.exists():
        return np.load(npz)["fraud_bool"].reshape(-1).astype(float)
    raise FileNotFoundError(f"Missing labels for {split} in {labels_dir}")


def load(pred_dir, labels_dir, model, split):
    pred_path = pred_dir / f"{model}_{split}.npz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions: {pred_path}")
    s = np.load(pred_path)["probs"].reshape(-1).astype(float)
    y = load_labels(labels_dir, split)
    assert len(s) == len(y), f"{model} {split}: {len(s)} scores, {len(y)} labels"
    return s, y


def audit(data, model, seeds=SEEDS, n_boot=N_BOOT, alpha=ALPHA):
    s_m, y_m = data["calibration"]
    s6, y6 = data["test_w1"]
    s7, y7 = data["test_w2"]
    rows, n = [], len(s_m)
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(n)
        cal, sel, hold = np.split(perm, [n // 2, int(0.75 * n)])
        both = np.r_[cal, sel]
        slices = {"cal": cal, "sel": sel, "pooled": both}
        taus = {}  # rule -> (tau for Month 6, tau for Month 7)
        for name, idx in slices.items():
            for prefix, a in (("point", alpha), ("margin", MARGIN_ALPHA)):
                t = point_tau(s_m[idx], y_m[idx], a)
                taus[f"{prefix}_{name}"] = (t, t)
        t = ltt_tau(s_m[cal], s_m[sel], y_m[sel], alpha, DELTA)
        taus["ltt"] = (t, t)
        # Monthly updates. Assumes all Month 6 labels are known before Month 7.
        base = point_tau(s_m[both], y_m[both], alpha)
        taus["rolling"] = (base, point_tau(s6, y6, alpha))
        r6 = risk_of(counts(s6, y6, base))
        a7 = alpha if np.isnan(r6) else float(np.clip(alpha + GAMMA * (alpha - r6), 0.001, 0.01))
        taus["aci_style"] = (base, point_tau(s_m[both], y_m[both], a7))

        rng = np.random.default_rng(1000 + seed)
        for rule, (t6, t7) in taus.items():
            h = counts(s_m[hold], y_m[hold], t6)
            hb = boot_risk(h, rng, n_boot=n_boot)
            for split, s, y, tau in (
                ("holdout", s_m[hold], y_m[hold], t6),
                ("test_w1", s6, y6, t6),
                ("test_w2", s7, y7, t7),
            ):
                c = counts(s, y, tau)
                b = hb if split == "holdout" else boot_risk(c, rng, n_boot=n_boot)
                lo, hi = (np.nanquantile(b, [0.025, 0.975]) if c[0] else (np.nan, np.nan))
                row = dict(
                    model=model,
                    seed=seed,
                    rule=rule,
                    split=split,
                    tau=tau,
                    approve_rate=(c[0] / c[2]) if c[2] else np.nan,
                    risk=risk_of(c),
                    risk_lo=lo,
                    risk_hi=hi,
                )
                if split != "holdout" and c[0] and h[0]:
                    d = b - hb
                    row["change"] = risk_of(c) - risk_of(h)
                    row["change_lo"], row["change_hi"] = np.nanquantile(d, [0.025, 0.975])
                rows.append(row)
    return rows


def summarise(df, alpha=ALPHA):
    out = df.copy()
    for col in ("change", "change_lo", "change_hi"):
        if col not in out:
            out[col] = np.nan
    out = out.assign(
        empty=out.risk.isna(),
        above=(out.risk > alpha).where(out.risk.notna()),
        clearly_above=(out.risk_lo > alpha).where(out.risk.notna()),
        rose_clearly=(out.change_lo > 0).where(out.change.notna()),
    )
    cols = ["approve_rate", "risk", "change", "empty", "above", "clearly_above", "rose_clearly"]
    return out.groupby(["rule", "split"])[cols].mean().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-seeds", type=int, default=len(SEEDS))
    ap.add_argument("--alpha", type=float, default=ALPHA)
    a = ap.parse_args()

    models = sorted(
        p.name[: -len("_calibration.npz")]
        for p in a.pred_dir.glob("*_calibration.npz")
    )
    models = [m for m in models if m not in a.exclude]
    assert models, f"No *_calibration.npz files in {a.pred_dir}"

    seeds = range(a.n_seeds)
    rows = []
    for m in models:
        rows += audit(
            {k: load(a.pred_dir, a.labels_dir, m, k) for k in SPLITS},
            m,
            seeds=seeds,
            n_boot=a.n_boot,
            alpha=a.alpha,
        )
        print("done", m)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / "audit_rows.csv", index=False)
    summary = summarise(df, alpha=a.alpha)
    summary.to_csv(a.out_dir / "audit_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    x = df[df.rule.isin(["point_cal", "point_sel", "point_pooled"]) & (df.split == "test_w2")]
    x = x[x.change.notna()]
    print(f"Month 7 point rules: rise clear of zero in {(x.change_lo > 0).sum()} of {len(x)} cases")


if __name__ == "__main__":
    main()
