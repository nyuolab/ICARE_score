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
