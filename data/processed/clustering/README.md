# Frozen clustering inputs (paper-aligned)

These files reproduce Fig. 4, Extended Data Figs. A10–A11, and Tables A6–A7 without
re-running KMeans. They contain aggregate scores, cluster IDs, and short concept
labels only — not full MCQ text or patient reports.

Optional re-clustering: use `cluster_k_sensitivity.py` with `--model-seeds all`.
KMeans is pinned to a single OpenMP thread inside `cluster_questions` via
`threadpoolctl`; results can still differ slightly across machines or SLURM nodes.

| Subfolder | Contents |
|-----------|----------|
| `k_sensitivity/` | `scores_K{10,15,20,25,30}.csv`, `cluster_names_K*.json` |
| `hungarian/` | `assignments_K{10,15,25,30}.csv`, `concept_matching_hungarian.csv` |
| `seed_consistency/` | `scores_by_eval_seed.csv` (five eval seeds, K=20) |

Additional small tables used by supplementary figure scripts (no `clustered_questions_*.csv`):

| File | Role |
|------|------|
| `k_sensitivity/consistency_by_K.csv` | A10 metrics |
| `k_sensitivity/concept_tracking.csv` | Concept–cluster tracking (no report text) |
| `k_sensitivity/correspondence_K*.csv` | K→K20 Hungarian correspondence matrices |
| `k_sensitivity/k20_cluster_unique_sizes.csv` | Unique-question counts per K=20 cluster |
| `seed_consistency/across_seed_summary.csv` | A11 Fig. A / Table A |
| `seed_consistency/label_consistency.csv` | A11 Table A labels |
| `seed_consistency/report_jaccard_summary.csv` | A11 Table A Jaccard summary |
| `seed_consistency/report_jaccard.csv` | A11 Table A Jaccard detail (IDs only) |
