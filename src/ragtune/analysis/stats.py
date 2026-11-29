"""GA vs random search tests at each budget.

- Gap: Mann-Whitney U (pre-registered test), reported two-sided and
  one-sided (H1: GA gap is smaller). Holm correction across the budgets.
  Effect size: Cliff's delta = P(GA gap < random gap) - P(GA gap > random gap),
  so positive means GA is better.
- Hit rate: Fisher's exact test on (hit, miss) counts, two-sided.
- Held-out test nDCG of the chosen config: Mann-Whitney U, two-sided;
  Cliff's delta positive means GA's chosen configs score higher on test.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def cliffs_delta_lower_is_better(a: Sequence[float], b: Sequence[float]) -> float:
    """P(a < b) - P(a > b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a[:, None] - b[None, :]
    return float((diff < 0).mean() - (diff > 0).mean())


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def compare(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per budget comparing GA against random search."""
    rows = []
    for budget, g in runs.groupby("budget", sort=True):
        ga, rnd = g[g.method == "ga"], g[g.method == "random"]
        u_two = stats.mannwhitneyu(ga.gap, rnd.gap, alternative="two-sided")
        u_one = stats.mannwhitneyu(ga.gap, rnd.gap, alternative="less")
        ga_hits, rnd_hits = int(ga.hit_optimum.sum()), int(rnd.hit_optimum.sum())
        fisher = stats.fisher_exact([[ga_hits, len(ga) - ga_hits], [rnd_hits, len(rnd) - rnd_hits]])
        t_two = stats.mannwhitneyu(ga.best_test, rnd.best_test, alternative="two-sided")
        rows.append({
            "budget": budget, "n_ga": len(ga), "n_random": len(rnd),
            "gap_U": float(u_two.statistic),
            "gap_p_two_sided": float(u_two.pvalue),
            "gap_p_one_sided": float(u_one.pvalue),
            "gap_cliffs_delta": cliffs_delta_lower_is_better(ga.gap, rnd.gap),
            "hit_ga": ga_hits, "hit_random": rnd_hits,
            "hit_odds_ratio": float(fisher.statistic), "hit_p_fisher": float(fisher.pvalue),
            "test_U": float(t_two.statistic),
            "test_p_two_sided": float(t_two.pvalue),
            "test_cliffs_delta": -cliffs_delta_lower_is_better(ga.best_test, rnd.best_test),
        })
    out = pd.DataFrame(rows)
    for col in ("gap_p_two_sided", "gap_p_one_sided", "hit_p_fisher", "test_p_two_sided"):
        out[col + "_holm"] = holm(out[col])
    return out
