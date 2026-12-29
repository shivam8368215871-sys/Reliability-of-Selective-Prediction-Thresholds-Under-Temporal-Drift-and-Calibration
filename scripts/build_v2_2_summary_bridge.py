#!/usr/bin/env python3
"""Bridge existing v2.1 BAF and IEEE-CIS summary artifacts into reports/v2_2_paper/."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def main() -> None:
    out_dir = Path("reports/v2_2_paper")
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "BAF_v2_1": Path("reports/v2_1/pooled_summary_labeled.csv"),
        "IEEE_CIS_shift": Path("reports/v2_1_ieee_cis_shift/pooled_summary_labeled.csv"),
        "IEEE_CIS_d14": Path("reports/v2_1_ieee_cis_shift_d14/pooled_summary_labeled.csv"),
        "IEEE_CIS_d30": Path("reports/v2_1_ieee_cis_shift_d30/pooled_summary_labeled.csv"),
    }

    frames = []
    for label, path in sources.items():
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        df = pd.read_csv(path)
        df.insert(0, "source_bundle", label)
        frames.append(df)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(out_dir / "cross_dataset_pooled_summary.csv", index=False)
        print(f"Wrote {out_dir / 'cross_dataset_pooled_summary.csv'} ({len(combined)} rows)")

    disc_sources = {
        "BAF_v2_1": Path("reports/v2_1/disclosures.json"),
        "IEEE_CIS_v2_1": Path("reports/v2_1_ieee_cis/disclosures.json"),
    }
    disclosures = {}
    for k, p in disc_sources.items():
        if p.exists():
            disclosures[k] = json.loads(p.read_text())
    (out_dir / "disclosures_parity.json").write_text(json.dumps(disclosures, indent=2))
    print(f"Wrote {out_dir / 'disclosures_parity.json'}")

    diag = Path("reports/phase6_diagnosis/phase6_failure_attribution.csv")
    if diag.exists():
        pd.read_csv(diag).to_csv(out_dir / "phase6_failure_attribution_copy.csv", index=False)


if __name__ == "__main__":
    main()
