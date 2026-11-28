#!/usr/bin/env python3
"""ReXVal pairwise alignment under RadPref tie / mismatch rules.

Standalone additional analysis. Imports existing loaders / bootstrap helpers
read-only; does not modify any other script or prior result files.

Writes exclusively under:
  outputs/rexval/rexval_test_200/clinical_alignment_stats/pairwise_tiemismatch/

Rules (match RadPref)
---------------------
- Units: 50 studies × C(4,2)=6 candidate pairs × 6 raters.
- Rater preference: fewer clinically significant errors; equal errors → skip.
- Metric preference: higher score; metric tie → mismatch (0).
- Alignment: per-rater mean over usable pairs, then mean over 6 raters.
- CI: case/study bootstrap, 2,000 replicates, seed 42.
- Paired ICARE / ICARE-PRE vs baselines: 10,000 shared study resamples, seed 42.
- Inter-rater: per rater-pair % agreement on jointly decisive candidate-pairs,
  then mean over the 15 rater pairs (RadPref code pattern); study bootstrap CI.
- Chance line: 50%.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from clinical_stats.bootstrap_utils import (  # noqa: E402
    assert_finite_replicates,
    make_indices,
    mean_per_rater_from_matrix,
    paired_comparison_table,
    percentile_ci,
)
from rexval_data.run_rexval_alignment_stats import (  # noqa: E402
    ALL_METRICS,
    BASELINE_METRICS,
    PROPOSED,
    load_study_tables,
)

OUT_DIR = (
    REPO_ROOT
    / "outputs/rexval/rexval_test_200/clinical_alignment_stats/pairwise_tiemismatch"
)
HASH_ROOTS = [
    REPO_ROOT / "outputs",
    REPO_ROOT / "results/revision_r2",
]
N_BOOT_CI = 2000
N_BOOT_PAIRED = 10000
SEED = 42
CHANCE_PCT = 50.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_hashes(roots: Sequence[Path], exclude_under: Path | None = None) -> Dict[str, str]:
    """SHA-256 of every regular file under roots, paths relative to REPO_ROOT."""
    out: Dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if exclude_under is not None:
                try:
                    path.relative_to(exclude_under)
                    continue
                except ValueError:
                    pass
            rel = str(path.relative_to(REPO_ROOT))
            out[rel] = _sha256_file(path)
    return out


def write_hash_file(path: Path, hashes: Dict[str, str]) -> None:
    lines = [f"{digest}  {rel}" for rel, digest in sorted(hashes.items())]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip()
        )
    except Exception:
        return "UNKNOWN"


def per_rater_pcts(matrix: np.ndarray) -> np.ndarray:
    """Column-wise alignment %; NaNs = skipped rater ties. Shape (n_raters,)."""
    matrix = np.asarray(matrix, dtype=float)
    counts = np.sum(~np.isnan(matrix), axis=0)
    matches = np.nansum(matrix, axis=0)
    return np.divide(
        100.0 * matches,
        counts,
        out=np.full(matrix.shape[1], np.nan, dtype=float),
        where=counts > 0,
    )


def build_alignment_tensor(
    E: np.ndarray, scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """RadPref-rule alignment for one metric.

    Returns
    -------
    align : float ndarray [S, P, R]
        1 match / 0 mismatch / nan skipped (rater equal errors).
    metric_tied : bool ndarray [S, P]
        True when the two candidate metric scores are equal.
    """
    S, C, R = E.shape
    assert scores.shape == (S, C)
    pairs = list(itertools.combinations(range(C), 2))
    P = len(pairs)
    align = np.full((S, P, R), np.nan, dtype=float)
    metric_tied = np.zeros((S, P), dtype=bool)

    for p, (i, j) in enumerate(pairs):
        si = scores[:, i]
        sj = scores[:, j]
        # +1 prefer i, -1 prefer j, 0 metric tie
        m_pref = np.sign(si - sj)
        metric_tied[:, p] = m_pref == 0
        for r in range(R):
            ei = E[:, i, r]
            ej = E[:, j, r]
            decisive = ei != ej
            # fewer errors → preferred (+1 for i, -1 for j)
            r_pref = np.sign(ej - ei)  # ei < ej → +1 (prefer i)
            col = np.full(S, np.nan, dtype=float)
            # metric tie counts as mismatch
            tied = decisive & (m_pref == 0)
            matched = decisive & (m_pref != 0) & (m_pref == r_pref)
            mismatched = decisive & (m_pref != 0) & (m_pref != r_pref)
            col[tied] = 0.0
            col[matched] = 1.0
            col[mismatched] = 0.0
            align[:, p, r] = col
    return align, metric_tied


def flatten_studies(align: np.ndarray, study_idx: np.ndarray) -> np.ndarray:
    """Stack [n_studies_boot, P, R] → [n_studies_boot * P, R]."""
    sub = align[study_idx]
    return sub.reshape(-1, sub.shape[-1])


def alignment_point(align: np.ndarray, study_idx: np.ndarray) -> float:
    return mean_per_rater_from_matrix(flatten_studies(align, study_idx))


def usable_and_tie_stats(
    align: np.ndarray, metric_tied: np.ndarray
) -> Tuple[int, float]:
    """n usable rater–pairs and metric-tie rate among those usable cells."""
    usable = ~np.isnan(align)
    n_usable = int(usable.sum())
    if n_usable == 0:
        return 0, float("nan")
    # broadcast metric_tied [S,P] → [S,P,R]
    tied_cells = usable & metric_tied[:, :, None]
    tie_rate = float(tied_cells.sum() / n_usable)
    return n_usable, tie_rate


def interrater_pct_on_studies(E: np.ndarray, study_idx: np.ndarray) -> float:
    """RadPref-style: per rater-pair agreement on jointly decisive cand-pairs,
    then mean over rater pairs that have ≥1 usable observation.
    """
    S, C, R = E.shape
    pairs = list(itertools.combinations(range(C), 2))
    rater_pairs = list(itertools.combinations(range(R), 2))
    agrees: List[float] = []
    for r1, r2 in rater_pairs:
        match = []
        for s in study_idx:
            for i, j in pairs:
                e1i, e1j = E[s, i, r1], E[s, j, r1]
                e2i, e2j = E[s, i, r2], E[s, j, r2]
                if e1i == e1j or e2i == e2j:
                    continue
                p1 = 1 if e1i < e1j else -1
                p2 = 1 if e2i < e2j else -1
                match.append(p1 == p2)
        if match:
            agrees.append(float(np.mean(match) * 100.0))
    return float(np.mean(agrees)) if agrees else float("nan")


def bootstrap_alignment(
    align: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    reps = np.empty(indices.shape[0], dtype=float)
    for b in range(indices.shape[0]):
        reps[b] = alignment_point(align, indices[b])
    return reps


def main() -> None:
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise SystemExit(
            f"Refusing to write into non-empty output dir {OUT_DIR} "
            "(new folder only; do not overwrite)."
        )

    # --- hashes of existing artefacts before creating any new outputs ---
    hashes_before = snapshot_hashes(HASH_ROOTS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_hash_file(OUT_DIR / "hashes_before.txt", hashes_before)

    studies, E, scores, raters = load_study_tables()
    S, C, R = E.shape
    assert S == 50 and C == 4 and R == 6, (S, C, R)
    assert len(raters) == 6
    n_cand_pairs = len(list(itertools.combinations(range(C), 2)))
    assert n_cand_pairs == 6

    all_idx = np.arange(S, dtype=int)
    idx_ci = make_indices(S, N_BOOT_CI, SEED)
    idx_paired = make_indices(S, N_BOOT_PAIRED, SEED)

    tensors: Dict[str, np.ndarray] = {}
    tied_flags: Dict[str, np.ndarray] = {}
    points: Dict[str, float] = {}
    per_rater: Dict[str, np.ndarray] = {}
    n_usable: Dict[str, int] = {}
    tie_rate: Dict[str, float] = {}

    for m in ALL_METRICS:
        align, mtied = build_alignment_tensor(E, scores[m])
        tensors[m] = align
        tied_flags[m] = mtied
        points[m] = alignment_point(align, all_idx)
        per_rater[m] = per_rater_pcts(flatten_studies(align, all_idx))
        n_u, t_rate = usable_and_tie_stats(align, mtied)
        n_usable[m] = n_u
        tie_rate[m] = t_rate

    # Alignment CIs (2,000)
    boot_ci: Dict[str, np.ndarray] = {
        m: bootstrap_alignment(tensors[m], idx_ci) for m in ALL_METRICS
    }
    assert_finite_replicates(boot_ci, "ReXVal pairwise_tiemismatch CI")

    # Paired comparisons (10,000 shared indices)
    boot_paired: Dict[str, np.ndarray] = {
        m: bootstrap_alignment(tensors[m], idx_paired) for m in ALL_METRICS
    }
    assert_finite_replicates(boot_paired, "ReXVal pairwise_tiemismatch paired")

    # Inter-rater point + CI
    ir_point = interrater_pct_on_studies(E, all_idx)
    ir_boot = np.array(
        [interrater_pct_on_studies(E, idx_ci[b]) for b in range(N_BOOT_CI)],
        dtype=float,
    )
    ir_lo, ir_hi = percentile_ci(ir_boot)

    # --- alignment_ci.csv ---
    rows_ci = []
    for m in ALL_METRICS:
        lo, hi = percentile_ci(boot_ci[m])
        rows_ci.append(
            {
                "metric": m,
                "mean": points[m],
                "ci_lo": lo,
                "ci_hi": hi,
                "n_usable_rater_pairs": n_usable[m],
                "tie_rate": tie_rate[m],
            }
        )
    ci_df = pd.DataFrame(rows_ci).sort_values("mean", ascending=False).reset_index(
        drop=True
    )
    ci_df.to_csv(OUT_DIR / "alignment_ci.csv", index=False)

    # --- paired_differences.csv ---
    paired_df = paired_comparison_table(
        points,
        boot_paired,
        PROPOSED,
        BASELINE_METRICS,
        dataset="ReXVal:pairwise_tiemismatch",
    )
    paired_df.to_csv(OUT_DIR / "paired_differences.csv", index=False)

    # --- forest panel CSV ---
    forest_rows = []
    for m in ALL_METRICS:
        lo, hi = percentile_ci(boot_ci[m])
        row = {
            "metric": m,
            "mean": points[m],
            "ci_lo": lo,
            "ci_hi": hi,
            "inter_rater_pct": ir_point,
        }
        for k in range(R):
            row[f"rater_{k + 1}"] = float(per_rater[m][k])
        forest_rows.append(row)
    forest_df = pd.DataFrame(forest_rows)
    forest_df.to_csv(
        OUT_DIR / "panel_rexval_forest_per_rater_pairwise_tiemismatch.csv",
        index=False,
    )

    # --- metadata ---
    meta = {
        "protocol": "pairwise_tiemismatch",
        "chance_pct": CHANCE_PCT,
        "commit": git_commit(),
        "command": "python scripts/rexval_data/run_rexval_pairwise_tiemismatch.py",
        "worktree": str(REPO_ROOT),
        "out_dir": str(OUT_DIR),
        "n_studies": S,
        "n_candidates": C,
        "n_candidate_pairs": n_cand_pairs,
        "n_raters": R,
        "rater_index_order": [int(x) for x in raters],
        "n_boot_ci": N_BOOT_CI,
        "n_boot_paired": N_BOOT_PAIRED,
        "seed": SEED,
        "metrics": ALL_METRICS,
        "inter_rater_pct": ir_point,
        "inter_rater_ci_lo": ir_lo,
        "inter_rater_ci_hi": ir_hi,
        "rules": {
            "rater_equal_errors": "skip",
            "metric_tie": "mismatch (0)",
            "alignment": "per-rater mean over usable pairs, then mean over raters",
            "bootstrap_unit": "study",
            "inter_rater": (
                "per rater-pair % agreement on jointly decisive candidate-pairs; "
                "mean over rater pairs with ≥1 usable observation"
            ),
        },
        "inputs": {
            "loader": "rexval_data.run_rexval_alignment_stats.load_study_tables",
            "note": "Inputs resolved inside loader (eval / predefined / baselines / labels).",
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "run_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    # --- hashes after: existing files must be unchanged ---
    hashes_after_all = snapshot_hashes(HASH_ROOTS)
    write_hash_file(OUT_DIR / "hashes_after.txt", hashes_after_all)

    changed = []
    for rel, digest in hashes_before.items():
        if rel not in hashes_after_all:
            changed.append(f"MISSING after: {rel}")
        elif hashes_after_all[rel] != digest:
            changed.append(f"CHANGED: {rel}")
    # New files must live only under OUT_DIR
    new_files = sorted(set(hashes_after_all) - set(hashes_before))
    illegal_new = [
        p for p in new_files if not p.startswith(str(OUT_DIR.relative_to(REPO_ROOT)))
    ]
    if changed or illegal_new:
        raise SystemExit(
            "Existing artefact integrity check failed:\n"
            + "\n".join(changed + [f"NEW outside target: {p}" for p in illegal_new])
        )

    # --- console report ---
    print("=== alignment_ci.csv (sorted by mean) ===")
    print(ci_df.to_string(index=False))
    print("\n=== paired_differences.csv ===")
    print(paired_df.to_string(index=False))
    print(
        f"\ninter_rater_pct={ir_point:.6f}  CI=[{ir_lo:.6f}, {ir_hi:.6f}]  "
        f"(n_boot={N_BOOT_CI}, seed={SEED})"
    )
    print("\nn_usable_rater_pairs / tie_rate by metric:")
    for m in ALL_METRICS:
        print(f"  {m:16s}  n={n_usable[m]:5d}  tie_rate={tie_rate[m]:.6f}")
    print(f"\nExisting-file hashes unchanged: YES ({len(hashes_before)} files checked)")
    print(f"New files only under: {OUT_DIR.relative_to(REPO_ROOT)}")
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
