"""Per-budget summaries with confidence intervals, and convergence curves.

- Means and medians get percentile-bootstrap CIs (seeded Generator).
- Hit rate (share of runs whose chosen config is a grid optimum) gets a
  Wilson score interval.
- Convergence curves come from run trajectories: gap to the grid optimum and
  hit rate after each unique evaluation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(
    x: Sequence[float], stat: Callable[[np.ndarray], float], n_boot: int,
    rng: np.random.Generator, alpha: float = 0.05,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.apply_along_axis(stat, 1, x[idx])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        raise ValueError("n must be > 0")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def summarize(runs: pd.DataFrame, n_boot: int, seed: int, alpha: float = 0.05) -> pd.DataFrame:
    """One row per (budget, method) from runs_summary.csv rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for (budget, method), g in runs.groupby(["budget", "method"], sort=True):
        gap, test = g["gap"].to_numpy(), g["best_test"].to_numpy()
        hits = int(g["hit_optimum"].sum())
        gm_lo, gm_hi = bootstrap_ci(gap, np.mean, n_boot, rng, alpha)
        gd_lo, gd_hi = bootstrap_ci(gap, np.median, n_boot, rng, alpha)
        t_lo, t_hi = bootstrap_ci(test, np.mean, n_boot, rng, alpha)
        h_lo, h_hi = wilson_ci(hits, len(g), alpha)
        rows.append({
            "budget": budget, "method": method, "n_runs": len(g),
            "gap_mean": gap.mean(), "gap_mean_lo": gm_lo, "gap_mean_hi": gm_hi,
            "gap_median": float(np.median(gap)), "gap_median_lo": gd_lo, "gap_median_hi": gd_hi,
            "hit_rate": hits / len(g), "hit_rate_lo": h_lo, "hit_rate_hi": h_hi,
            "rank_median": float(g["rank"].median()),
            "best_test_mean": test.mean(), "best_test_lo": t_lo, "best_test_hi": t_hi,
            "evals_to_best_mean": g["evals_to_best"].mean(),
            "revisits_mean": g["n_revisits"].mean(),
            "call_limited": int((g["stopped_by"] == "call_limit").sum()),
        })
    return pd.DataFrame(rows)


def convergence(records: Sequence[dict], best_tuning: float, budget: int) -> dict[str, np.ndarray]:
    """Gap and hit indicator after each unique evaluation, stacked over runs.

    Returns {"gap": (n_runs, budget), "hit": (n_runs, budget)}. All records
    must have at least `budget` unique evaluations.
    """
    best = np.array([r["trajectory"]["best_tuning"][:budget] for r in records], dtype=float)
    if best.shape[1] != budget:
        raise ValueError(f"records have fewer than {budget} unique evaluations")
    return {"gap": best_tuning - best, "hit": (best == best_tuning).astype(float)}


def mean_band(curves: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = 0.05):
    """Mean over runs per column with a percentile-bootstrap band (resampling runs)."""
    n = curves.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = curves[idx].mean(axis=1)  # (n_boot, budget)
    return (curves.mean(axis=0),
            np.quantile(boot_means, alpha / 2, axis=0),
            np.quantile(boot_means, 1 - alpha / 2, axis=0))
