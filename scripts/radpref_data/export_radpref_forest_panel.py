#!/usr/bin/env python3
"""Export Fig. 2d RadPref forest panel CSV (revision branch; same rule as published).

Reuses loaders/alignment from run_radpref_paired_stats.py.
Writes ONLY:
  outputs/radpref/clinical_alignment_stats/panel_radpref_forest_per_rater_final.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from clinical_stats.bootstrap_utils import (  # noqa: E402
    bootstrap_metric_replicates,
    make_indices,
    mean_per_rater_from_matrix,
    percentile_ci,
)
from radpref_data.run_radpref_paired_stats import (  # noqa: E402
    ALL_METRICS,
    build_alignment_matrix,
    interrater_pct_on_cases,
    load_case_table,
    load_metric_diffs,
    load_rater_prefs,
)

OUT = (
    REPO
    / "outputs/radpref/clinical_alignment_stats/panel_radpref_forest_per_rater_final.csv"
)
N_BOOT = 2000
SEED = 42
RATER_KEYS = ["rater_1", "rater_2", "rater_3"]


def per_rater_pcts(mat: np.ndarray) -> dict[str, float]:
    """Column-wise alignment % (NaNs = skipped rater ties)."""
    counts = np.sum(~np.isnan(mat), axis=0)
    matches = np.nansum(mat, axis=0)
    pct = np.divide(
        100.0 * matches,
        counts,
        out=np.full(mat.shape[1], np.nan, dtype=float),
        where=counts > 0,
    )
    return {RATER_KEYS[i]: float(pct[i]) for i in range(3)}


def main() -> None:
    cases = load_case_table()
    rater_prefs = load_rater_prefs(cases["case_id"].values)
    metric_diffs = load_metric_diffs(cases)
    matrices = {
        m: build_alignment_matrix(metric_diffs[m], rater_prefs) for m in ALL_METRICS
    }

    n_cases = len(cases)
    idx = make_indices(n_cases, N_BOOT, SEED)
    boot = bootstrap_metric_replicates(matrices, idx, mean_per_rater_from_matrix)

    # Inter-rater: mean over 3 pairs of top-1 agreement on decisive pairs
    # (same as interrater_pct_on_cases over all cases)
    all_idx = np.arange(n_cases)
    ir_point = interrater_pct_on_cases(rater_prefs, all_idx)
    ir_reps = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        ir_reps[b] = interrater_pct_on_cases(rater_prefs, idx[b])
    # Forest schema uses a single inter_rater_pct (published ~96.2); use point.
    # (CI available but not a column in the requested schema.)

    rows = []
    for m in ALL_METRICS:
        mat = matrices[m]
        mean = mean_per_rater_from_matrix(mat)
        lo, hi = percentile_ci(boot[m])
        rp = per_rater_pcts(mat)
        rows.append(
            {
                "metric": m,
                "mean": float(mean),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "inter_rater_pct": float(ir_point),
                "rater_1": rp["rater_1"],
                "rater_2": rp["rater_2"],
                "rater_3": rp["rater_3"],
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing {OUT}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    print(df.to_csv(index=False), end="")
    print("---")
    print(f"inter_rater_pct={ir_point:.4f} (published 96.2)")
    print(f"ir bootstrap CI [{percentile_ci(ir_reps)[0]:.4f}, {percentile_ci(ir_reps)[1]:.4f}]")
    icare = float(df.loc[df.metric == "ICARE_AVG", "mean"].iloc[0])
    pred = float(df.loc[df.metric == "ICARE_PREDEFINED", "mean"].iloc[0])
    print(f"ICARE_AVG={icare:.4f} (expect ~85.32) delta={abs(icare - 85.32):.6f}")
    print(f"ICARE_PREDEFINED={pred:.4f} (expect ~88.47) delta={abs(pred - 88.47):.6f}")
    if abs(icare - 85.32) > 0.02 or abs(pred - 88.47) > 0.02:
        raise SystemExit("Point estimates do not match expected 85.32 / 88.47")
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()
