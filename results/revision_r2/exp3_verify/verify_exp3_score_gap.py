#!/usr/bin/env python3
"""Independent Exp 3 recompute + compare (read-only on existing Exp 3 artefacts).

Writes exclusively under results/revision_r2/exp3_verify/.
Reuses RadPref / ReXVal loaders by import only; does not import or edit
scripts/clinical_stats/run_exp3_score_gap.py.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
# When run from results/revision_r2/exp3_verify/, parents[3] == repo root.
# Fallback if installed differently:
if not (REPO / "scripts").is_dir():
    REPO = Path(__file__).resolve().parents[2]
    if not (REPO / "scripts").is_dir():
        REPO = Path("/gpfs/data/oermannlab/users/rd3571/ICARE_score_rev_stats")

OUT = REPO / "results/revision_r2/exp3_verify"
EXISTING = REPO / "results/revision_r2/exp3"
HASH_ROOTS = [REPO / "outputs", REPO / "results/revision_r2"]

sys.path.insert(0, str(REPO / "scripts"))

from radpref_data.run_radpref_paired_stats import (  # noqa: E402
    load_case_table,
    load_metric_diffs,
    load_rater_prefs,
)
from rexval_data.run_rexval_alignment_stats import (  # noqa: E402
    ALL_METRICS,
    load_study_tables,
)

DISPLAY = {
    "ICARE_AVG": "ICARE (2025)",
    "ICARE_PREDEFINED": "ICARE-Predefined (2025)",
    "BLEU": "BLEU-2 (2002)",
    "SembScore": "SembScore (2020)",
    "BERTScore": "BERTScore (2019)",
    "GREEN": "GREEN (2024)",
    "RadCliQ-v1": "1/RadCliQ-v1 (2022)",
    "RadGraph": "RadGraph (2022)",
    "AlignScore": "AlignScore (2023)",
    "CRIMSON": "CRIMSON (2026)",
}

# Input paths (same constants as loaders / Fig. 2e / RadPref)
BASE = Path("/gpfs/data/oermannlab/users/rd3571")
INPUT_FILES = {
    "radpref_csv": BASE / "cxr_report_datasets/radpref/radpref_icare.csv",
    "radpref_ann_u1": BASE / "CRIMSON/RadPref/radiologist_annotations/user_1.json",
    "radpref_ann_u2": BASE / "CRIMSON/RadPref/radiologist_annotations/user_2.json",
    "radpref_ann_u3": BASE / "CRIMSON/RadPref/radiologist_annotations/user_3.json",
    "rexval_labels": (
        BASE
        / "cxr_report_datasets/rexval_physionet_labels"
        / "physionet.org/files/rexval-dataset/1.0.0"
        / "6_valid_raters_per_rater_error_categories.csv"
    ),
    "rexval_csv": BASE / "cxr_report_datasets/rexval/RexVal_test_icare_200.csv",
    "icare_avg_gt_radpref": BASE
    / "ICARE_score/outputs/radpref/eval_seed_123/shuffled_ans_choices_data"
    / "gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv",
    "icare_avg_gen_radpref": BASE
    / "ICARE_score/outputs/radpref/eval_seed_123/shuffled_ans_choices_data"
    / "gen_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv",
    "icare_pred_radpref": BASE
    / "ICARE_score/outputs/radpref/predefined/eval_seed_123/mcqa_eval"
    / "mcq_eval_report_level_stats.csv",
    "icare_avg_gt_rexval": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/eval_seed_123/shuffled_ans_choices_data"
    / "gt_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv",
    "icare_avg_gen_rexval": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/eval_seed_123/shuffled_ans_choices_data"
    / "gen_reports_as_ref/mcqa_eval/mcq_eval_report_level_stats.csv",
    "icare_pred_rexval": BASE
    / "ICARE_score/outputs/rexval/predefined/eval_seed_123/mcqa_eval"
    / "mcq_eval_report_level_stats.csv",
    "rexval_crimson": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/baselines/crimson_results.json",
    "rexval_green": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/baselines/green"
    / "rexval_prepared_green_results.csv",
    "rexval_align": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/baselines/alignscore"
    / "rexval_prepared_alignscore_results.csv",
    "rexval_rrg": BASE
    / "ICARE_score/outputs/rexval/rexval_test_200/baselines/rexval_test_200"
    / "rexval_prepared_results.csv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_hashes(exclude_under: Path | None = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for root in HASH_ROOTS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if exclude_under is not None:
                try:
                    p.relative_to(exclude_under)
                    continue
                except ValueError:
                    pass
            out[str(p.relative_to(REPO))] = sha256_file(p)
    return out


def write_hash_file(path: Path, hashes: Dict[str, str]) -> None:
    path.write_text(
        "".join(f"{digest}  {rel}\n" for rel, digest in sorted(hashes.items())),
        encoding="utf-8",
    )


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def classify(doctor: float, metric: float) -> str:
    """Clinician equal → Indecision; else metric tie → Misalignment; else match/mismatch."""
    if doctor == 0:
        return "Indecision"
    if metric == 0:
        return "Misalignment"
    if doctor == metric:
        return "Alignment"
    return "Misalignment"


def robust_qcut(series: pd.Series, q: int = 5) -> pd.Series:
    """Same binning as run_exp3_score_gap.robust_qcut."""
    binned = pd.qcut(series, q=q, duplicates="drop")
    n = binned.cat.categories.size
    labels = [f"Q{i + 1}" for i in range(n)]
    return pd.qcut(series, q=q, duplicates="drop", labels=labels)


def triptych_from_rows(rows: List[dict]) -> pd.DataFrame:
    by_metric: Dict[str, list] = {}
    for r in rows:
        by_metric.setdefault(r["metric_key"], []).append(r)
    out_rows = []
    for key, items in by_metric.items():
        display = DISPLAY[key]
        gaps = np.array([it["gap"] for it in items], dtype=float)
        doctors = np.array([it["doctor"] for it in items], dtype=float)
        metrics = np.array([it["metric_pref"] for it in items], dtype=float)
        labels = [classify(d, m) for d, m in zip(doctors, metrics)]
        df = pd.DataFrame({"gap": gaps, "label": labels})
        df["quintile"] = robust_qcut(df["gap"], q=5)
        counts = (
            df.groupby(["quintile", "label"], observed=True)
            .size()
            .unstack(fill_value=0)
        )
        for c in ("Alignment", "Misalignment", "Indecision"):
            if c not in counts.columns:
                counts[c] = 0
        tot = counts.sum(axis=1)
        for q in counts.index.astype(str):
            n = int(tot.loc[q])
            out_rows.append(
                {
                    "metric": display,
                    "quintile": q,
                    "indecision": round(float(counts.loc[q, "Indecision"] / n), 6),
                    "alignment": round(float(counts.loc[q, "Alignment"] / n), 6),
                    "misalignment": round(float(counts.loc[q, "Misalignment"] / n), 6),
                    "n": n,
                }
            )
    return pd.DataFrame(out_rows)


def build_radpref_rows() -> Tuple[List[dict], dict]:
    cases = load_case_table()
    prefs = load_rater_prefs(cases["case_id"].to_numpy())
    diffs = load_metric_diffs(cases)
    rows: List[dict] = []
    for key, diff in diffs.items():
        m_pref = np.sign(diff).astype(float)
        gap = np.abs(diff).astype(float)
        for rname, rp in prefs.items():
            for i in range(len(diff)):
                rows.append(
                    {
                        "metric_key": key,
                        "gap": float(gap[i]),
                        "doctor": float(rp[i]),
                        "metric_pref": float(m_pref[i]),
                    }
                )
    n_cases = len(cases)
    n_raters = 3
    cfg = {
        "dataset": "RadPref",
        "unit": "(case, rater) per metric; single C1–C2 pair per case",
        "rows_per_metric": n_cases * n_raters,
        "n_cases": n_cases,
        "n_raters": n_raters,
        "n_pairs_per_sample": 1,
        "score_gap": "|metric(C1) - metric(C2)|",
        "clinician_tie": "equal 1–5 ratings → Indecision",
        "metric_tie": "decisive rater + equal metric scores → Misalignment",
        "alignment": "metric preference matches clinician preference",
        "misalignment": "decisive rater and metric disagree, or metric tie",
        "binning": "pd.qcut(gap, q=5, duplicates='drop') then Q1..Qn",
    }
    return rows, cfg


def build_rexval_rows() -> Tuple[List[dict], dict]:
    _studies, E, scores, raters = load_study_tables()
    S, C, R = E.shape
    assert C == 4 and S == 50 and R == 6
    pairs = list(combinations(range(C), 2))
    assert len(pairs) == 6
    rows: List[dict] = []
    for key in ALL_METRICS:
        sc = scores[key]
        for s in range(S):
            for a, b in pairs:
                gap = float(abs(sc[s, a] - sc[s, b]))
                if sc[s, a] > sc[s, b]:
                    m_pref = 1.0
                elif sc[s, a] < sc[s, b]:
                    m_pref = -1.0
                else:
                    m_pref = 0.0
                for ri in range(R):
                    ea, eb = float(E[s, a, ri]), float(E[s, b, ri])
                    if ea < eb:
                        d_pref = 1.0
                    elif ea > eb:
                        d_pref = -1.0
                    else:
                        d_pref = 0.0
                    rows.append(
                        {
                            "metric_key": key,
                            "gap": gap,
                            "doctor": d_pref,
                            "metric_pref": m_pref,
                        }
                    )
    cfg = {
        "dataset": "ReXVal",
        "unit": "(study, candidate-pair, rater) per metric; all C(4,2)=6 pairs",
        "rows_per_metric": S * len(pairs) * R,
        "n_studies": S,
        "n_raters": R,
        "n_pairs_per_sample": len(pairs),
        "score_gap": "|score[a] - score[b]| for each candidate pair",
        "clinician_tie": "equal clinically significant error counts → Indecision",
        "metric_tie": "decisive rater + equal metric scores → Misalignment",
        "alignment": "metric preference matches clinician preference (fewer errors)",
        "misalignment": "decisive rater and metric disagree, or metric tie",
        "binning": "pd.qcut(gap, q=5, duplicates='drop') then Q1..Qn",
    }
    return rows, cfg


def compare_tables(
    recomputed: pd.DataFrame, existing: pd.DataFrame, dataset: str
) -> Tuple[pd.DataFrame, float, str]:
    keys = ["metric", "quintile"]
    rate_cols = ["indecision", "alignment", "misalignment"]
    a = recomputed.set_index(keys).sort_index()
    b = existing.set_index(keys).sort_index()
    if list(a.index) != list(b.index):
        only_a = sorted(set(a.index) - set(b.index))
        only_b = sorted(set(b.index) - set(a.index))
        raise SystemExit(
            f"{dataset}: index mismatch only_recomputed={only_a[:5]} only_existing={only_b[:5]}"
        )
    rows = []
    max_abs = 0.0
    for idx in a.index:
        for col in rate_cols + ["n"]:
            va = float(a.loc[idx, col])
            vb = float(b.loc[idx, col])
            d = abs(va - vb)
            max_abs = max(max_abs, d)
            rows.append(
                {
                    "dataset": dataset,
                    "metric": idx[0],
                    "quintile": idx[1],
                    "column": col,
                    "recomputed": va,
                    "existing": vb,
                    "abs_diff": d,
                }
            )
    detail = pd.DataFrame(rows)
    # rates are rounded to 6 decimals in both pipelines; n is integer
    status = "MATCH" if max_abs < 1e-9 else "MISMATCH"
    return detail, max_abs, status


def main() -> None:
    if OUT.exists():
        allowed = {Path(__file__).name, "__pycache__"}
        extras = [x.name for x in OUT.iterdir() if x.name not in allowed]
        if extras:
            raise SystemExit(f"Refusing non-empty output dir {OUT}: {extras}")

    hashes_before = snapshot_hashes(exclude_under=OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    write_hash_file(OUT / "hashes_before.txt", hashes_before)

    input_hashes = {
        name: {"path": str(path), "sha256": sha256_file(path), "exists": path.is_file()}
        for name, path in INPUT_FILES.items()
    }
    (OUT / "input_file_hashes.json").write_text(
        json.dumps(input_hashes, indent=2) + "\n", encoding="utf-8"
    )

    rp_rows, rp_cfg = build_radpref_rows()
    rx_rows, rx_cfg = build_rexval_rows()
    assert len(rp_rows) == rp_cfg["rows_per_metric"] * len(DISPLAY)
    assert len(rx_rows) == rx_cfg["rows_per_metric"] * len(ALL_METRICS)

    rp_trip = triptych_from_rows(rp_rows)
    rx_trip = triptych_from_rows(rx_rows)
    rp_trip.to_csv(OUT / "radpref_panel_triptych_recomputed.csv", index=False)
    rx_trip.to_csv(OUT / "rexval_panel_triptych_recomputed.csv", index=False)

    rp_exist = pd.read_csv(EXISTING / "radpref_panel_triptych.csv")
    rx_exist = pd.read_csv(EXISTING / "rexval_panel_triptych.csv")
    rp_detail, rp_max, rp_status = compare_tables(rp_trip, rp_exist, "RadPref")
    rx_detail, rx_max, rx_status = compare_tables(rx_trip, rx_exist, "ReXVal")
    detail = pd.concat([rp_detail, rx_detail], ignore_index=True)
    detail.to_csv(OUT / "comparison_detail.csv", index=False)

    # Max abs diff per metric × quintile × rate (exclude n from the headline rate table)
    rate_detail = detail[detail["column"].isin(["indecision", "alignment", "misalignment"])]
    summary = (
        rate_detail.groupby(["dataset", "metric", "quintile", "column"], as_index=False)[
            "abs_diff"
        ]
        .max()
        .rename(columns={"abs_diff": "max_abs_diff"})
    )
    summary.to_csv(OUT / "comparison_max_abs_by_cell.csv", index=False)

    overall = "MATCH" if rp_status == "MATCH" and rx_status == "MATCH" else "MISMATCH"

    def icare_q(df: pd.DataFrame, dataset: str) -> List[dict]:
        sub = df[df["metric"] == "ICARE (2025)"]
        rows = []
        for q in ["Q1", "Q5"]:
            r = sub[sub["quintile"] == q].iloc[0]
            rows.append(
                {
                    "dataset": dataset,
                    "metric": "ICARE (2025)",
                    "quintile": q,
                    "indecision": float(r["indecision"]),
                    "alignment": float(r["alignment"]),
                    "misalignment": float(r["misalignment"]),
                    "n": int(r["n"]),
                }
            )
        return rows

    icare = pd.DataFrame(icare_q(rp_trip, "RadPref") + icare_q(rx_trip, "ReXVal"))
    icare.to_csv(OUT / "icare_q1_q5.csv", index=False)

    config = {
        "radpref": rp_cfg,
        "rexval": rx_cfg,
        "metrics": list(DISPLAY.keys()),
        "existing_csv": {
            "radpref": str(EXISTING / "radpref_panel_triptych.csv"),
            "rexval": str(EXISTING / "rexval_panel_triptych.csv"),
        },
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    report = {
        "commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "radpref": {"status": rp_status, "max_abs_diff": rp_max},
        "rexval": {"status": rx_status, "max_abs_diff": rx_max},
        "icare_q1_q5": icare.to_dict(orient="records"),
        "rows_per_metric": {
            "radpref": rp_cfg["rows_per_metric"],
            "rexval": rx_cfg["rows_per_metric"],
        },
    }
    (OUT / "verification_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    hashes_after = snapshot_hashes(exclude_under=OUT)
    # also record that OUT files exist, but integrity is on pre-existing trees
    write_hash_file(OUT / "hashes_after.txt", hashes_after)

    changed = [k for k, v in hashes_before.items() if hashes_after.get(k) != v]
    missing = [k for k in hashes_before if k not in hashes_after]
    new_outside = sorted(
        k
        for k in set(hashes_after) - set(hashes_before)
        if not k.startswith(str(OUT.relative_to(REPO)))
    )
    if changed or missing or new_outside:
        raise SystemExit(
            "Existing artefact integrity failed: "
            + json.dumps(
                {
                    "changed": changed[:20],
                    "missing": missing[:20],
                    "new_outside": new_outside[:20],
                }
            )
        )

    print(json.dumps(report, indent=2))
    print(f"EXISTING_HASHES_UNCHANGED checked={len(hashes_before)}")
    print(f"OVERALL={overall}")
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()
