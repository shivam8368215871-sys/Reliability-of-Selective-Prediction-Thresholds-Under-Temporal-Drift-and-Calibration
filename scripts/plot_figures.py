#!/usr/bin/env python3
"""Generate manuscript figures for SAER (risk by month and reweighting split)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

out_dir = Path("paper/figures")
out_dir.mkdir(parents=True, exist_ok=True)

# Figure 1: Risk by month (BAF remedies + IEEE-CIS hgb)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

periods_baf = ["Holdout", "Month 6\n(test_w1)", "Month 7\n(test_w2)"]
x_baf = np.arange(len(periods_baf))
remedies = {
    "Point (pooled)": [0.500, 0.525, 0.645],
    "Margin 0.4%": [0.422, 0.408, 0.560],
    "Learn then Test*": [0.424, 0.429, 0.534],
    "Rolling": [0.500, 0.525, 0.623],
    "ACI-style": [0.500, 0.525, 0.613],
}
markers = ["o", "s", "^", "D", "P"]
colors = ["#1f4e78", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f"]

for (label, vals), mk, col in zip(remedies.items(), markers, colors):
    lw = 2.4 if label == "Point (pooled)" else 1.6
    ax1.plot(x_baf, vals, marker=mk, linewidth=lw, markersize=6, color=col, label=label)

ax1.axhline(0.500, color="#c62828", linestyle="--", linewidth=1.4, label="Target α = 0.50%")
ax1.set_title("BAF Remedies (8 models, pooled)", fontweight="bold")
ax1.set_xticks(x_baf)
ax1.set_xticklabels(periods_baf)
ax1.set_ylabel("Approved Fraud Risk (%)")
ax1.set_ylim(0.35, 0.72)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

periods_ieee = ["Holdout", "Month 4", "Month 5"]
x_ieee = np.arange(len(periods_ieee))
ieee_series = {
    "Point, pooled": [0.501, 0.515, 0.517],
    "Margin 0.4%, pooled": [0.428, 0.413, 0.429],
    "Learn then Test*": [0.457, 0.459, 0.456],
}
for (label, vals), mk, col in zip(ieee_series.items(), ["o", "s", "^"], ["#1f4e78", "#2e7d32", "#ef6c00"]):
    ax2.plot(x_ieee, vals, marker=mk, linewidth=1.8, markersize=6, color=col, label=label)

ax2.axhline(0.500, color="#c62828", linestyle="--", linewidth=1.4, label="Target α = 0.50%")
ax2.set_title("IEEE-CIS (hgb only, caveated)", fontweight="bold")
ax2.set_xticks(x_ieee)
ax2.set_xticklabels(periods_ieee)
ax2.set_ylabel("Approved Fraud Risk (%)")
ax2.set_ylim(0.35, 0.72)
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

fig.suptitle("Approved Fraud Risk Across Evaluation Windows vs. 0.50% Target", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(out_dir / "fig_risk_by_month.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2: Reweighting split (prefer CSV if available, otherwise Table 4 values)
csv_path = Path("reports/fraud_rate_reweighting.csv")
order = [
    ("BAF", "test_w1", "BAF\nMonth 6\n(n=120)"),
    ("BAF", "test_w2", "BAF\nMonth 7\n(n=120)"),
    ("IEEE-CIS", "test_w1", "IEEE-CIS\nMonth 4\n(n=15)"),
    ("IEEE-CIS", "test_w2", "IEEE-CIS\nMonth 5\n(n=15)"),
]

if csv_path.exists():
    r = pd.read_csv(csv_path)
    labels, rate_part, within_part, total_delta = [], [], [], []
    for ds, sp, lbl in order:
        sub = r[(r["dataset"] == ds) & (r["split"] == sp)]
        rp = float((sub["observed"] - sub["matched"]).mean() * 100.0)
        wp = float((sub["matched"] - sub["holdout"]).mean() * 100.0)
        td = float((sub["observed"] - sub["holdout"]).mean() * 100.0)
        labels.append(lbl)
        rate_part.append(rp)
        within_part.append(wp)
        total_delta.append(td)
    rate_part = np.array(rate_part)
    within_part = np.array(within_part)
    total_delta = np.array(total_delta)
else:
    labels = [lbl for _, _, lbl in order]
    rate_part = np.array([0.062, 0.128, -0.086, -0.075])
    within_part = np.array([-0.043, 0.014, 0.087, 0.081])
    total_delta = rate_part + within_part

fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
x = np.arange(len(labels))
width = 0.48

pos_rate = np.maximum(rate_part, 0)
neg_rate = np.minimum(rate_part, 0)
pos_within = np.maximum(within_part, 0)
neg_within = np.minimum(within_part, 0)

ax.bar(x, pos_rate, width, color="#d95f02", label="Rate part (fraud-rate shift)")
ax.bar(x, pos_within, width, bottom=pos_rate, color="#1b9e77", label="Within part (conditional approval shift)")
ax.bar(x, neg_rate, width, color="#d95f02")
ax.bar(x, neg_within, width, bottom=neg_rate, color="#1b9e77")

ax.scatter(x, total_delta, color="#111111", zorder=5, s=45, label="Net change (observed − holdout)")
ax.axhline(0, color="#333333", linewidth=1.0)

for i, d in enumerate(total_delta):
    offset = 0.014 if d >= 0 else -0.024
    ax.text(i, d + offset, f"{d:+.3f} pp", ha="center", va="bottom" if d >= 0 else "top", fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Risk Change from Holdout (percentage points)")
ax.set_title("Decomposition of Approved-Risk Drift: Fraud Rate vs. Within-Class Approval", fontweight="bold")
ax.set_ylim(-0.14, 0.19)
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

fig.tight_layout()
fig.savefig(out_dir / "fig_reweighting_split.pdf", bbox_inches="tight")
plt.close(fig)
print("Wrote paper/figures/fig_risk_by_month.pdf and paper/figures/fig_reweighting_split.pdf")
