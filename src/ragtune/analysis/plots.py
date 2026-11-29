"""Figures for the GA vs random search comparison (static PNGs for the report).

Palette: validated categorical slots 1-2 of the reference palette on the
light surface (GA = blue, random = orange; CVD dE 24.7, normal dE 33.6).
Text uses neutral ink, never the series color; grid and axes are recessive;
every multi-series chart has a legend plus direct labels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
COLORS = {"ga": "#2a78d6", "random": "#eb6834"}
LABELS = {"ga": "Genetic algorithm", "random": "Random search"}
METHODS = ("ga", "random")


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
        "font.family": "sans-serif",
    })


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def convergence_plot(curves: dict, budgets: list[int], path: Path):
    """curves[method] = {"gap": (mean, lo, hi), "hit": (mean, lo, hi)} over 1..max budget."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("gap", "Gap to grid optimum (tuning nDCG@5)", "Mean gap, lower is better"),
              ("hit", "Runs that have found an optimal config", "Share of runs")]
    for ax, (key, title, ylabel) in zip(axes, panels):
        for m in METHODS:
            mean, lo, hi = curves[m][key]
            x = np.arange(1, len(mean) + 1)
            ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COLORS[m], linewidth=2, label=LABELS[m])
            if key == "hit":  # gap curves end too close together to label; the legend covers them
                ax.annotate(LABELS[m], (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK_2)
        for b in budgets[:-1]:
            ax.axvline(b, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.text(b, 1.0, f" {b}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=INK_2)
        ax.set_title(title)
        ax.set_xlabel("Unique configurations evaluated")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, len(mean) * (1.18 if key == "hit" else 1.02))
        ax.set_ylim(bottom=0)
        if key == "hit":
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].legend(loc="upper right")
    fig.text(0.0, -0.04, "Lines: mean over 100 seeded runs; bands: 95% bootstrap CI. "
             "Dashed lines mark the 28 and 57 budgets.", fontsize=8, color=INK_2)
    fig.tight_layout()
    _save(fig, path)


def _grouped_positions(n_groups: int, width: float = 0.34):
    centres = np.arange(n_groups)
    return {"ga": centres - width / 2 - 0.02, "random": centres + width / 2 + 0.02}, centres, width


def distribution_plot(runs: pd.DataFrame, value: str, title: str, ylabel: str, path: Path,
                      ref_lines: list[tuple[float, str]] = ()):
    """Box plots per budget, GA vs random, with the mean as a diamond."""
    _style()
    budgets = sorted(runs.budget.unique())
    pos, centres, width = _grouped_positions(len(budgets))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in METHODS:
        data = [runs[(runs.budget == b) & (runs.method == m)][value].to_numpy() for b in budgets]
        ax.boxplot(data, positions=pos[m], widths=width, patch_artist=True, showfliers=True,
                   boxprops=dict(facecolor=COLORS[m], alpha=0.35, edgecolor=COLORS[m], linewidth=1.2),
                   medianprops=dict(color=COLORS[m], linewidth=2),
                   whiskerprops=dict(color=COLORS[m], linewidth=1.2),
                   capprops=dict(color=COLORS[m], linewidth=1.2),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=COLORS[m],
                                   markeredgecolor=SURFACE, alpha=0.6))
        ax.scatter(pos[m], [d.mean() for d in data], marker="D", s=36, color=COLORS[m],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"{LABELS[m]} (diamond = mean)")
    for y, text in ref_lines:
        ax.axhline(y, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(len(budgets) - 0.5, y, f" {text}", va="bottom", ha="right", fontsize=8, color=INK_2)
    ax.set_xticks(centres, [f"{b} evals" for b in budgets])
    ax.set_xlabel("Budget (unique configurations)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    _save(fig, path)


def hit_rate_plot(summary: pd.DataFrame, path: Path):
    _style()
    budgets = sorted(summary.budget.unique())
    pos, centres, width = _grouped_positions(len(budgets))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in METHODS:
        s = summary[summary.method == m].set_index("budget").loc[budgets]
        ax.bar(pos[m], s.hit_rate, width=width, color=COLORS[m], label=LABELS[m],
               edgecolor=SURFACE, linewidth=2)
        ax.errorbar(pos[m], s.hit_rate, yerr=[s.hit_rate - s.hit_rate_lo, s.hit_rate_hi - s.hit_rate],
                    fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
        for x, h, hi in zip(pos[m], s.hit_rate, s.hit_rate_hi):
            ax.text(x, hi + 0.02, f"{h:.0%}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(centres, [f"{b} evals" for b in budgets])
    ax.set_xlabel("Budget (unique configurations)")
    ax.set_ylabel("Share of runs that found an optimal config")
    ax.set_title("Optimum hit rate (95% Wilson CI)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, path)
