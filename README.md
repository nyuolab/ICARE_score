# ICARE: Clinically Grounded Agent-based Report Evaluation

ICARE is an interpretable, LLM-based metric for radiology report generation. Given a ground-truth and a generated report, the pipeline generates multiple-choice questions, filters them for report-dependency, and measures how consistently an LLM answers those questions against each report. Higher agreement indicates higher clinical fidelity to the reference.

**Preprint:** [arXiv:2508.02808](https://arxiv.org/abs/2508.02808)  
**Journal:** Nature Communications (DOI placeholder — see `CITATION.cff`)

---

## Overview

This repository provides the ICARE evaluation pipeline, frozen paper reproduction tables (`data/processed/`), and scripts to regenerate Source Data figures and tables that do not depend on external Colab notebooks. Clustering and clinical-alignment results are shipped as versioned CSV/JSON under `data/processed/clustering/` and `data/processed/results/`.

---

## Environment setup

- **Python:** 3.8.20 (matches lab env `rrg-eval-clean`). `requirements.txt` is a `pip freeze` from that environment (conda-only and local path entries removed).

```bash
python -m venv .venv
source .venv/bin/activate   # or: conda create -n icare python=3.8.20 pip && conda activate icare
pip install -r requirements.txt
```

- **Optional:** `black` and `ruff` for formatting checks on edited files.

---

## Data access

| Dataset | Access | Used for |
|--------|--------|----------|
| **IU-Xray** | [NLM Open-i (Indiana University Chest X-ray collection)](https://openi.nlm.nih.gov/) — public download | Fig. 3, Extended Data perturbation/stability |
| **RadPref** | Study-specific release (see paper) | Fig. 2d, Extended Data A2/A5 |
| **ReXVal** | [PhysioNet ReXVal](https://doi.org/10.13026/2fp8-qr71) — PhysioNet credentialing required | Fig. 2e, Extended Data A8/A5 |
| **MIMIC-CXR–based RRG baselines** | [PhysioNet MIMIC-CXR](https://physionet.org/content/mimic-cxr/) — credentialing required | CheXpertPlus / MIMIC candidate report CSVs for IU-Xray baseline comparisons (not required for frozen Source Data) |

Regenerating **per-report ICARE scores** (LLM `mcqa_eval` outputs) requires a separate run of the ICARE pipeline on those datasets; those trees are not stored in this repo. Frozen alignment and Source Data tables that appear in the paper are under `data/processed/results/`.

Set paths when re-running clinical alignment (optional):

- `ICARE_DATA_ROOT` — directory that contains `outputs/radpref`, `outputs/rexval`, `cxr_report_datasets`, and related evaluation outputs (historically a sibling checkout of the deployment repo).
- `RRGEVAL_BASE_DATA_PATH` — root of RRG evaluation assets (for Extended Data Fig. A5 PDF export only).

---

## LLM endpoint (`.env`)

ICARE queries **Llama 3.3 70B Instruct** (or compatible OpenAI-style API). Copy `.env.example` to `.env` and set:

- `ICARE_LOCAL_API_BASE` — e.g. `http://localhost:8000/v1`
- `ICARE_LOCAL_MODEL` — e.g. `meta-llama/Llama-3.3-70B-Instruct`

See **Quickstart** below for hosting with vLLM.

---

## Quickstart (sample reports)

1. **Host the model** (example: vLLM on 2×80 GB GPUs or AWQ on 1×40 GB):

```bash
pip install -r scripts/local_llm/requirements_local_llm.txt
bash scripts/local_llm/launch_vllm_server.sh
```

2. **Run the example evaluator** on bundled sample CSVs under `scripts/example_test/`.

3. **Inspect outputs** — per-report `mcq_eval_report_level_stats.csv` and agreement summaries under the run output directory.

Production settings use `--num_questions 40` (IU-Xray) or `60` (RadPref/ReXVal) and multiple evaluation seeds; see dataset shell scripts under `scripts/iuxray_data/`, `scripts/radpref_data/`, and `scripts/rexval_data/`.

---

## Reproducing paper Source Data

From the repository root:

```bash
export PYTHON=/path/to/python  # optional; defaults in script to your env
bash scripts/reproduce_paper.sh
python scripts/export_source_data.py
```

Compare to the reference pack with `verify_source_data.py` (maintained outside the repo under your `sd_ref/Source Data` directory).

**Expected runtime:** ~15–45 minutes on a single CPU node if all figure scripts run (clustering plots write large PNGs). Steps that need external `mcqa_eval` trees or RRG evaluation outputs are **skipped** with a `skipped: needs <path>` message; frozen tables under `data/processed/` still allow export and verification.

**Skipped without external LLM outputs (typical fresh clone):**

- RadPref / ReXVal paired alignment regeneration, correlation plots, score-gap recompute
- IU-Xray full quantitative/BT pipeline (requires baseline bundles)
- Controlled perturbation figure (requires local perturbation eval tree)
- Extended Data A5 PDF export (requires `RRGEVAL_BASE_DATA_PATH/outputs`)

**Always runs from frozen data:** IU-Xray Fig. 3b/A5 table build, Fig. 3a from frozen BT CSV, clustering supplementary figures, score-gap triptych figures from frozen CSVs, Source Data export.

---

## Frozen clustering

K-means question clustering and LLM cluster naming can differ slightly across machines and library versions. **Paper values use frozen files** in `data/processed/clustering/` (scores, Hungarian matching, K-sensitivity tables, seed-consistency summaries). Do not expect bit-identical re-clustering without these files.

---

## `export_source_data.py`

Writes 22 in-scope CSVs to `outputs/source_data/` (names match the journal Source Data bundle). Reads:

- Regenerated plots under `outputs/IU_xray/plots/` (Fig. 3a/3b, report stability)
- Frozen tables under `data/processed/results/` and `data/processed/clustering/`
- Clustering figure sidecar CSVs under `outputs/figures/*/paper_source_csv/`

Colab-only items are documented in the script header and skipped by the verifier.

---

## Figure / table → script → output

| Item | Regeneration | Primary script(s) | Output path (repo) |
|------|----------------|-------------------|---------------------|
| Fig. 2d | Frozen | — | `data/processed/results/radpref/panel_radpref_forest_per_rater.csv` |
| Fig. 2e | Frozen + optional regen | `scripts/rexval_data/run_rexval_pairwise_alignment.py` | `data/processed/results/rexval/panel_rexval_forest_per_rater_pairwise.csv` |
| Fig. 3a | Regenerated | `plot_bt_quantitative_results.py` | `outputs/IU_xray/plots/Fig3a_bradley_terry_rankings.csv` |
| Fig. 3b | Regenerated | `scripts/iuxray_data/build_iuxray_paper_csvs.py` | `outputs/IU_xray/plots/Fig3b_icare_score_distributions.csv` |
| Fig. 3c | Frozen | — | `data/processed/results/iuxray/controlled_perturbation_data.csv` |
| Fig. 4 | Export | `scripts/export_source_data.py` | from `data/processed/clustering/k_sensitivity/scores_K20.csv` |
| Ext. Fig. A2 | Optional PDF | `scripts/paper_figures/plot_extended_a2_a4.py` | `outputs/figures/extended_a2_a4/` |
| Ext. Fig. A4 perturbation | Frozen | — | `data/processed/results/iuxray/plots/perturbation_word_level/.../plot_data.csv` |
| Ext. Fig. A5 stability | Regenerated | `build_iuxray_paper_csvs.py` | `outputs/IU_xray/plots/FigA4_icare_report_level_stability.csv` |
| Ext. Fig. A8 | Frozen | — | `data/processed/results/rexval/panel_rexval_forest_per_rater_clinician_set.csv` |
| Ext. Fig. A9 | Frozen | `scripts/paper_figures/plot_score_gap_triptychs.py` (figures) | `data/processed/results/{radpref,rexval}/*_panel_triptych.csv` |
| Ext. Fig. A10–A11 | Regenerated | `plot_k_sensitivity.py`, `plot_seed_consistency.py` | `outputs/figures/*/paper_source_csv/` |
| Ext. Tab. A5 RadPref/ReXVal | Frozen | — | `data/processed/results/{radpref,rexval}/` paired CSVs |
| Ext. Tab. A6–A7 | Frozen | — | `data/processed/clustering/hungarian/concept_matching_hungarian.csv` |

**Plotted in Colab from the listed CSVs (notebooks / RRG-Pref data in a later release):**

| Item | Source CSV in export |
|------|----------------------|
| Fig. 2a | `Fig2a_score_gap_quintiles.csv` (not in repo export) |
| Fig. 2b | `Fig2b_rrgpref_alignment.csv` |
| Fig. 2c | `Fig2c_question_endorsement.csv` |
| Fig. 3a panels | values from `Fig3a_bradley_terry_rankings.csv` |
| Ext. Fig. A1 | `ExtFigA1_question_relevance_by_cluster.csv` |
| Ext. Fig. A3 | `ExtFigA3_rrgpref_pearson.csv` |
| Ext. Fig. A8 forest layout | `ExtFigA8_rexval_top1.csv` |
| Ext. Tab. A5 RRG-Pref | `ExtTabA5_rrgpref.csv` |

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Citation

See [CITATION.cff](CITATION.cff). If you use this code or frozen results, please cite the Nature Communications article (DOI to be added when available).