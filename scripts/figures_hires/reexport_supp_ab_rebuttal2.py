#!/usr/bin/env python3
"""Re-export Supp Fig A/B for print (~6.3 in / 16 cm text width) with readable fonts.

Copied from src/question_categorization_and_analysis/make_r2_supp_figures.py.
Visual changes only: figsize + font sizes / legend placement.
Writes exclusively under outputs/hires_rebuttal2/. Does not modify pipeline or stored results.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "hires_rebuttal2"
EXP4 = REPO_ROOT / "results" / "revision_r2" / "exp4"
EXP5 = REPO_ROOT / "results" / "revision_r2" / "exp5"
PRIOR_A = REPO_ROOT / "results/revision_r2/final/SourceData_R2_csv/FigA_panels_abc.csv"
PRIOR_B = REPO_ROOT / "results/revision_r2/final/SourceData_R2_csv/FigB_grid.csv"

MODEL_DISPLAY_NAMES = {
    "mimic-cxr-findings-baseline": "CheXpertPlus_MIMIC",
    "chexpert-mimic-cxr-findings-baseline": "CheXpertPlus_Chex_MIMIC",
    "maira-2": "MAIRA2",
}
MODEL_ORDER = [
    "mimic-cxr-findings-baseline",
    "chexpert-mimic-cxr-findings-baseline",
    "maira-2",
]

COLOR_BELOW = "#d62728"
COLOR_ABOVE = "#1f77b4"
COLOR_ON = "#7f7f7f"

FIG4_SIZE_DIVISOR = 30.0
MARKER_ALPHA = 0.7
MARKER_EDGECOLOR = "black"
MARKER_EDGEWIDTH = 0.5
FIG4_DIAG_LW = 1.5
FIG4_DIAG_ALPHA = 0.7
AX_LIM = (0.0, 1.0)
ERRORBAR_ZORDER = 2
MARKER_ZORDER = 3
LABEL_ZORDER = 4

KS_GRID = [10, 15, 20, 25, 30]

# Print real size (~16 cm / 6.3 in text width)
PRINT_W_IN = 6.3
# Fonts at that size
FS_TICK = 8
FS_AXIS = 9
FS_PANEL_TITLE = 9
FS_PANEL_LETTER = 10
FS_CLUSTER_ID = 7.5
FS_CORR = 8
FS_TABLE = 8
FS_LEGEND = 8

INPUT_FILES = [
    EXP5 / "model_seeds_all" / "across_seed_summary.csv",
    EXP5 / "model_seeds_all" / "scores_by_eval_seed.csv",
    EXP4 / "model_seeds_all" / "cluster_names_K10.json",
    EXP4 / "model_seeds_all" / "cluster_names_K15.json",
    EXP4 / "model_seeds_all" / "cluster_names_K20.json",
    EXP4 / "model_seeds_all" / "cluster_names_K25.json",
    EXP4 / "model_seeds_all" / "cluster_names_K30.json",
    EXP4 / "model_seeds_all" / "scores_K10.csv",
    EXP4 / "model_seeds_all" / "scores_K15.csv",
    EXP4 / "model_seeds_all" / "scores_K20.csv",
    EXP4 / "model_seeds_all" / "scores_K25.csv",
    EXP4 / "model_seeds_all" / "scores_K30.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_input_hashes(path: Path, tag: str) -> Dict[str, str]:
    rows = {}
    lines = [f"=== INPUT HASH {tag} ==="]
    for f in INPUT_FILES:
        digest = sha256_file(f)
        rows[str(f.relative_to(REPO_ROOT))] = digest
        lines.append(f"{digest}  {f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def display(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def load_names(exp4: Path, k: int) -> Dict[int, str]:
    for base in (exp4 / "model_seeds_all", exp4):
        p = base / f"cluster_names_K{k}.json"
        if p.is_file():
            raw = json.loads(p.read_text())
            return {int(k_): str(v) for k_, v in raw.items()}
    return {}


def side_of_diagonal(gt: float, gen: float) -> str:
    if not (np.isfinite(gt) and np.isfinite(gen)):
        return "undefined"
    if gt < gen:
        return "below"
    if gt > gen:
        return "above"
    return "on"


def side_color(side: str) -> str:
    return {"below": COLOR_BELOW, "above": COLOR_ABOVE, "on": COLOR_ON}.get(side, COLOR_ON)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": FS_TICK,
            "font.weight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 100,
            "savefig.dpi": 600,
        }
    )


def fig4_point_sizes(counts) -> np.ndarray:
    return np.asarray(counts, dtype=float) / FIG4_SIZE_DIVISOR


def style_axes(
    ax,
    *,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    show_xticklabels: bool = True,
    show_yticklabels: bool = True,
) -> None:
    ax.set_xlim(*AX_LIM)
    ax.set_ylim(*AX_LIM)
    ax.grid(True)
    ax.tick_params(axis="both", which="major", labelsize=FS_TICK, pad=2)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_weight("bold")
        lab.set_fontsize(FS_TICK)
    yticks = [t for t in ax.get_yticks() if abs(t) > 1e-12]
    yticks = [t for t in yticks if AX_LIM[0] - 1e-9 <= t <= AX_LIM[1] + 1e-9]
    ax.set_yticks(yticks)
    if show_xlabel:
        ax.set_xlabel("ICARE-GEN", fontsize=FS_AXIS, weight="bold", labelpad=4)
    else:
        ax.set_xlabel("")
    if show_ylabel:
        ax.set_ylabel("ICARE-GT", fontsize=FS_AXIS, weight="bold", labelpad=4)
    else:
        ax.set_ylabel("")
    if not show_xticklabels:
        ax.tick_params(axis="x", labelbottom=False)
    if not show_yticklabels:
        ax.tick_params(axis="y", labelleft=False)


def draw_diagonal(ax) -> None:
    ax.plot([0, 1], [0, 1], "k--", linewidth=FIG4_DIAG_LW, alpha=FIG4_DIAG_ALPHA, zorder=1)


def panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.18,
        1.06,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=FS_PANEL_LETTER,
        fontweight="bold",
        clip_on=False,
    )


def label_clusters(ax, xs, ys, labels) -> None:
    for x, y, lab in zip(xs, ys, labels):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ax.annotate(
            str(int(lab)),
            (float(x), float(y)),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=FS_CLUSTER_ID,
            weight="bold",
            ha="left",
            alpha=0.8,
            zorder=LABEL_ZORDER,
            clip_on=False,
        )


def add_correlation_box(ax, xs, ys) -> None:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    mask = np.isfinite(xs) & np.isfinite(ys)
    if mask.sum() < 2:
        return
    corr = float(np.corrcoef(xs[mask], ys[mask])[0, 1])
    ax.text(
        0.05,
        0.95,
        f"Correlation: {corr:.3f}",
        transform=ax.transAxes,
        fontsize=FS_CORR,
        weight="bold",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8, pad=0.25),
        verticalalignment="top",
        zorder=6,
    )


def colour_legend_handles():
    return [
        Patch(
            facecolor=COLOR_BELOW,
            edgecolor=MARKER_EDGECOLOR,
            linewidth=MARKER_EDGEWIDTH,
            label="Below diagonal (ICARE-GT < ICARE-GEN)",
        ),
        Patch(
            facecolor=COLOR_ABOVE,
            edgecolor=MARKER_EDGECOLOR,
            linewidth=MARKER_EDGEWIDTH,
            label="Above diagonal (ICARE-GT > ICARE-GEN)",
        ),
    ]


def scatter_points(ax, xs, ys, counts, colors, *, edgecolors=MARKER_EDGECOLOR, linewidths=MARKER_EDGEWIDTH):
    sizes = fig4_point_sizes(counts)
    ax.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        alpha=MARKER_ALPHA,
        edgecolors=edgecolors,
        linewidths=linewidths,
        zorder=MARKER_ZORDER,
    )


def draw_table(ax, names: Dict[int, str]) -> None:
    ax.axis("off")
    ax.text(-0.05, 1.02, "(d)", fontsize=FS_PANEL_LETTER, fontweight="bold", transform=ax.transAxes)
    table_data = [[str(i), names.get(i, "")] for i in range(20)]
    table = ax.table(
        cellText=table_data,
        colLabels=["ID", "Cluster Name"],
        loc="center",
        cellLoc="left",
        bbox=[0.0, 0.02, 1.0, 0.96],
        colWidths=[0.18, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FS_TABLE)
    table.scale(1.0, 1.15)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", fontsize=FS_TABLE)
            cell.set_facecolor("#E6E6E6")
            cell._text.set_horizontalalignment("center")
            if col == 0:
                cell.get_text().set_text("Cluster ID")
        else:
            cell.set_text_props(weight="bold", fontsize=FS_TABLE)
            if col == 0:
                cell._text.set_horizontalalignment("center")
            else:
                cell._text.set_horizontalalignment("left")
                cell.get_text().set_wrap(True)
                cur = cell.get_text().get_text()
                if len(cur) > 50:
                    cell.get_text().set_text(cur[:47] + "...")
        cell.PAD = 0.05


def save_fig(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.pdf')} and .png")


def pooled_n_gt_exp5(exp5: Path) -> pd.DataFrame:
    sc = pd.read_csv(exp5 / "model_seeds_all" / "scores_by_eval_seed.csv")
    g = sc.groupby(["Model", "Cluster"], as_index=False)["n_gt"].sum()
    return g.rename(columns={"n_gt": "pooled_n_gt"})


def load_scores(exp4: Path, k: int) -> pd.DataFrame:
    return pd.read_csv(exp4 / "model_seeds_all" / f"scores_K{k}.csv")


def build_fig_a(names: Dict[int, str]) -> Tuple[pd.DataFrame, plt.Figure]:
    summ = pd.read_csv(EXP5 / "model_seeds_all" / "across_seed_summary.csv")
    pooled = pooled_n_gt_exp5(EXP5)
    summ = summ.merge(pooled, on=["Model", "Cluster"], how="left")

    # Real print width 6.3 in; height keeps stacked 3 panels + table + legend
    fig_h = PRINT_W_IN * (28.9 / 24.0) * 0.72  # compact but readable
    fig = plt.figure(figsize=(PRINT_W_IN, fig_h))
    gs = GridSpec(
        4,
        2,
        figure=fig,
        width_ratios=[1.45, 1.0],
        height_ratios=[1, 1, 1, 0.28],
        hspace=0.28,
        wspace=0.22,
        left=0.10,
        right=0.98,
        top=0.96,
        bottom=0.02,
    )
    letters = ["a", "b", "c"]
    source_rows: List[dict] = []

    for idx, model in enumerate(MODEL_ORDER):
        ax = fig.add_subplot(gs[idx, 0])
        sub = summ[summ.Model == model].copy()
        xs = sub.GEN_mean.to_numpy(dtype=float)
        ys = sub.GT_mean.to_numpy(dtype=float)
        labs = [int(c) for c in sub.Cluster]
        cnt = sub.pooled_n_gt.fillna(sub.mean_n_gt).to_numpy(dtype=float)
        colors = [side_color(side_of_diagonal(g, e)) for g, e in zip(ys, xs)]

        for _, r in sub.iterrows():
            side = side_of_diagonal(r.GT_mean, r.GEN_mean)
            ax.errorbar(
                r.GEN_mean,
                r.GT_mean,
                xerr=r.GEN_sd,
                yerr=r.GT_sd,
                fmt="none",
                ecolor=side_color(side),
                elinewidth=0.6,
                capsize=1.0,
                alpha=0.85,
                zorder=ERRORBAR_ZORDER,
            )
            source_rows.append(
                {
                    "panel": letters[idx],
                    "model": display(model),
                    "cluster_id": int(r.Cluster),
                    "cluster_name": names.get(int(r.Cluster), r.cluster_name),
                    "ICARE_GEN_mean": r.GEN_mean,
                    "ICARE_GEN_sd": r.GEN_sd,
                    "ICARE_GT_mean": r.GT_mean,
                    "ICARE_GT_sd": r.GT_sd,
                    "pooled_n_gt": float(r.pooled_n_gt) if pd.notna(r.pooled_n_gt) else float(r.mean_n_gt),
                    "side_of_diagonal": side,
                    "marker_size_pt2": float(
                        fig4_point_sizes(
                            [r.pooled_n_gt if pd.notna(r.pooled_n_gt) else r.mean_n_gt]
                        )[0]
                    ),
                }
            )

        scatter_points(ax, xs, ys, cnt, colors)
        label_clusters(ax, xs, ys, labs)
        draw_diagonal(ax)
        style_axes(ax)
        ax.set_title(display(model), fontsize=FS_PANEL_TITLE, weight="bold", pad=6)
        panel_letter(ax, letters[idx])
        add_correlation_box(ax, xs, ys)

    ax_table = fig.add_subplot(gs[0:3, 1])
    draw_table(ax_table, names)

    leg_ax = fig.add_subplot(gs[3, :])
    leg_ax.axis("off")
    err_proxy = Line2D(
        [0], [0], color="0.25", lw=1.0, label="Error bars: SD across 5 evaluation seeds"
    )
    # Single row under all panels (fits at 8 pt on 6.3 in)
    leg_ax.legend(
        handles=colour_legend_handles() + [err_proxy],
        loc="center",
        ncol=1,
        frameon=False,
        fontsize=FS_LEGEND,
        handletextpad=0.4,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    return pd.DataFrame(source_rows), fig


def build_fig_b(names20: Dict[int, str]) -> Tuple[pd.DataFrame, plt.Figure]:
    scores_by_k = {k: load_scores(EXP4, k) for k in KS_GRID}
    nrows, ncols = len(KS_GRID), len(MODEL_ORDER)
    # Real print width 6.3 in for the 5x3 grid
    panel_w = PRINT_W_IN / ncols
    panel_h = panel_w / 1.55
    fig_h = nrows * panel_h + 0.55
    fig = plt.figure(figsize=(PRINT_W_IN, fig_h))
    gs = GridSpec(
        nrows,
        ncols,
        figure=fig,
        hspace=0.22,
        wspace=0.12,
        left=0.10,
        right=0.99,
        top=0.92,
        bottom=0.04,
    )
    fig.legend(
        handles=colour_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.55, 0.995),
        ncol=2,
        frameon=True,
        fontsize=FS_LEGEND,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    source_d: List[dict] = []

    for ri, k in enumerate(KS_GRID):
        sk = scores_by_k[k]
        name_map = load_names(EXP4, k)
        for ci, model in enumerate(MODEL_ORDER):
            ax = fig.add_subplot(gs[ri, ci])
            sub = sk[sk.Model == model].copy()
            xs = sub.GEN.to_numpy(dtype=float)
            ys = sub.GT.to_numpy(dtype=float)
            labs = [int(c) for c in sub.Cluster]
            cnt = sub.n_gt.to_numpy(dtype=float)
            colors = [side_color(side_of_diagonal(g, e)) for g, e in zip(ys, xs)]

            scatter_points(ax, xs, ys, cnt, colors, edgecolors="none", linewidths=0)
            label_clusters(ax, xs, ys, labs)
            draw_diagonal(ax)
            style_axes(
                ax,
                show_xlabel=(ri == nrows - 1),
                show_ylabel=(ci == 0),
                show_xticklabels=(ri == nrows - 1),
                show_yticklabels=(ci == 0),
            )
            if ri == 0:
                ax.set_title(display(model), fontsize=FS_PANEL_TITLE, weight="bold", pad=4)
            if ci == 0:
                if k == 20:
                    ax.set_ylabel(
                        f"K = {k} (Fig. 4)\nICARE-GT",
                        fontsize=FS_AXIS,
                        weight="bold",
                        labelpad=4,
                    )
                else:
                    ax.set_ylabel(
                        f"K = {k}\nICARE-GT",
                        fontsize=FS_AXIS,
                        weight="bold",
                        labelpad=4,
                    )
            add_correlation_box(ax, xs, ys)

            for _, r in sub.iterrows():
                side = side_of_diagonal(r.GT, r.GEN)
                source_d.append(
                    {
                        "K": k,
                        "model": display(model),
                        "cluster_id": int(r.Cluster),
                        "cluster_name": name_map.get(int(r.Cluster), ""),
                        "ICARE_GEN": r.GEN,
                        "ICARE_GT": r.GT,
                        "n_gt": int(r.n_gt),
                        "n_gen": int(r.n_gen),
                        "side_of_diagonal": side,
                        "marker_size_pt2": float(fig4_point_sizes([r.n_gt])[0]),
                    }
                )

    return pd.DataFrame(source_d), fig


def max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    aa = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    bb = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    if len(aa) != len(bb):
        return float("inf")
    mask = np.isfinite(aa) | np.isfinite(bb)
    if not mask.any():
        return 0.0
    return float(np.nanmax(np.abs(aa[mask] - bb[mask])))


def verify_unchanged(src_a: pd.DataFrame, src_b: pd.DataFrame) -> None:
    prior_a = pd.read_csv(PRIOR_A)
    prior_b = pd.read_csv(PRIOR_B)
    a = src_a.sort_values(["panel", "model", "cluster_id"]).reset_index(drop=True)
    pa = prior_a.sort_values(["panel", "model", "cluster_id"]).reset_index(drop=True)
    b = src_b.sort_values(["K", "model", "cluster_id"]).reset_index(drop=True)
    pb = prior_b.sort_values(["K", "model", "cluster_id"]).reset_index(drop=True)

    diffs = {
        "A.ICARE_GEN_mean": max_abs_diff(a["ICARE_GEN_mean"], pa["ICARE_GEN_mean"]),
        "A.ICARE_GT_mean": max_abs_diff(a["ICARE_GT_mean"], pa["ICARE_GT_mean"]),
        "A.ICARE_GEN_sd": max_abs_diff(a["ICARE_GEN_sd"], pa["ICARE_GEN_sd"]),
        "A.ICARE_GT_sd": max_abs_diff(a["ICARE_GT_sd"], pa["ICARE_GT_sd"]),
        "A.pooled_n_gt": max_abs_diff(a["pooled_n_gt"], pa["pooled_n_gt"]),
        "B.ICARE_GEN": max_abs_diff(b["ICARE_GEN"], pb["ICARE_GEN"]),
        "B.ICARE_GT": max_abs_diff(b["ICARE_GT"], pb["ICARE_GT"]),
        "B.n_gt": max_abs_diff(b["n_gt"], pb["n_gt"]),
    }
    print("=== plotted-value check vs prior SourceData (make_r2_supp_figures) ===")
    for k, v in diffs.items():
        print(f"  max_abs_diff {k} = {v}")
    worst = max(diffs.values())
    print(f"  WORST max_abs_diff = {worst}")
    if worst != 0.0:
        raise SystemExit(f"Plotted values changed (max abs diff={worst})")
    print("  CONFIRM: plotted values unchanged (max abs diff = 0)")


def main() -> int:
    if any(OUT_DIR.glob("SuppFig*.pdf")) or any(OUT_DIR.glob("SuppFig*.png")):
        # allow re-run only if user clears; still refuse overwrite of existing figs
        existing = list(OUT_DIR.glob("SuppFigA*")) + list(OUT_DIR.glob("SuppFigB*"))
        if existing:
            print(f"Note: rewriting figures in {OUT_DIR} (visual-only re-export)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    names20 = load_names(EXP4, 20)
    if not names20:
        raise SystemExit("cluster_names_K20.json not found")

    src_a, fig_a = build_fig_a(names20)
    save_fig(fig_a, OUT_DIR / "SuppFigA_exp5_seed_consistency")
    src_a.to_csv(OUT_DIR / "SuppFigA_plotted_values.csv", index=False)

    src_b, fig_b = build_fig_b(names20)
    save_fig(fig_b, OUT_DIR / "SuppFigB_exp4_k_sensitivity")
    src_b.to_csv(OUT_DIR / "SuppFigB_plotted_values.csv", index=False)

    verify_unchanged(src_a, src_b)
    print(f"OUT_DIR={OUT_DIR}")
    print(f"figsize A={PRINT_W_IN}in wide; fonts tick={FS_TICK} title={FS_PANEL_TITLE} letter={FS_PANEL_LETTER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
