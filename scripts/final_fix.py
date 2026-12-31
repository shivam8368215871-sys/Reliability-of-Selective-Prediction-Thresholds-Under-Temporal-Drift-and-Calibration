#!/usr/bin/env python3
"""Run from the repo root: fixes the compact-MLP text and Figure 2, then redraws figures."""
import re, subprocess, sys
from pathlib import Path

def edit(path, pattern, new):
    p = Path(path)
    t, n = re.subn(pattern, lambda m: new, p.read_text(encoding="utf-8"))
    if n != 1:
        sys.exit(f"{path}: expected 1 match, found {n} for {pattern!r}")
    p.write_text(t, encoding="utf-8")

m, s = "paper/main.tex", "scripts/plot_figures.py"
edit(m, r"We evaluated ten Phase~3 baseline configurations:", "We ran ten Phase~3 baseline configurations (nine distinct fitted models, as explained below):")
edit(m, r"two compact MLPs are excluded as described below\.", "the two compact MLP runs are excluded.")
edit(m, r"\\paragraph\{Post-hoc exclusions\.\}\s*We exclude both[^\n]*",
     r"\paragraph{Post-hoc exclusions.} We exclude both compact MLP runs. The scikit-learn implementation did not apply class weights, so the weighted run fell back to the unweighted one and the two are identical. That model also failed to learn a useful ranking (ROC-AUC about $0.52$ to $0.53$ on calibration and both later months). This exclusion was made after inspecting the results.")
edit(m, r"retrospective post-hoc exclusion of \\texttt\{mlp\\_compact\\_unweighted\}.*?from the primary operating summaries",
     r"post-hoc exclusion of the two identical compact MLP runs, which performed near chance")
edit(m, r"10-model Phase~3 suite|10-model Phase 3 suite", "Phase~3 suite of nine distinct models")
edit(m, r"(?: Note: BAF Month~7 net change rounds to .*?from paired deltas\.)", "")
edit(s, r"for i, d in enumerate\(total_delta\):\n(?:    .*\n)+",
     'for i, d in enumerate(total_delta):\n'
     '    top = max(rate_part[i], 0) + max(within_part[i], 0)\n'
     '    ax.text(i, top + 0.008, f"net {d:+.3f} pp", ha="center", va="bottom", fontsize=9, fontweight="bold")\n')
edit(s, r"ax\.set_ylim\(-0\.14, 0\.19\)", "ax.set_ylim(-0.14, 0.22)")
subprocess.run([sys.executable, s], check=True)
