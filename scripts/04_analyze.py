"""Step 4: analyze GA vs random search.

Reads results/tables/runs_summary.csv and the run records in results/runs/
(re-create them with scripts/03_run_experiments.py if missing). Writes:
  results/tables/summary_by_budget.csv   gap mean/median, hit rate, test nDCG, with CIs
  results/tables/stats_by_budget.csv     Mann-Whitney U, Fisher, Cliff's delta, Holm-adjusted p
  results/figures/convergence.png        gap and hit rate vs unique evaluations
  results/figures/gap_by_budget.png
  results/figures/hit_rate.png
  results/figures/test_ndcg.png          held-out score of each method's chosen config

  .venv/Scripts/python scripts/04_analyze.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragtune.analysis.gaps import convergence, mean_band, summarize  # noqa: E402
from ragtune.analysis.plots import convergence_plot, distribution_plot, hit_rate_plot  # noqa: E402
from ragtune.analysis.stats import compare  # noqa: E402
from ragtune.lookup import LookupTable  # noqa: E402
from ragtune.space import SearchSpace  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    a = cfg["analysis"]
    n_boot, seed, alpha = a["bootstrap_resamples"], a["bootstrap_seed"], a["alpha"]
    tables, figures = ROOT / "results" / "tables", ROOT / "results" / "figures"

    space = SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")
    table = LookupTable.from_csv(ROOT / "results" / "lookup_table" / "lookup_table.csv", space)
    runs = pd.read_csv(tables / "runs_summary.csv")
    budgets = sorted(runs.budget.unique().tolist())

    summary = summarize(runs, n_boot, seed, alpha)
    summary.to_csv(tables / "summary_by_budget.csv", index=False, float_format="%.6f")
    tests = compare(runs)
    tests.to_csv(tables / "stats_by_budget.csv", index=False, float_format="%.6g")

    # Convergence from the largest-budget runs: with a fixed seed, a smaller
    # budget's trajectory is the prefix of the larger one's (both methods).
    max_b = budgets[-1]
    rng = np.random.default_rng(seed)
    curves = {}
    for m in ("ga", "random"):
        recs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((ROOT / "results" / "runs" / m / f"b{max_b}").glob("seed_*.json"))]
        if not recs:
            sys.exit(f"No run records for {m} b{max_b}; run scripts/03_run_experiments.py first.")
        c = convergence(recs, table.best_tuning, max_b)
        curves[m] = {k: mean_band(c[k], n_boot, rng, alpha) for k in ("gap", "hit")}
        # check the prefix property against the smaller-budget runs' recorded results
        for b in budgets[:-1]:
            small = runs[(runs.method == m) & (runs.budget == b)].sort_values("seed")
            if not np.allclose(c["gap"][:, b - 1], small.gap.to_numpy()):
                sys.exit(f"{m}: budget-{b} results are not the prefix of budget-{max_b} trajectories")

    convergence_plot(curves, budgets, figures / "convergence.png")
    distribution_plot(runs, "gap", "Gap to grid optimum by budget", "Gap (tuning nDCG@5), lower is better",
                      figures / "gap_by_budget.png")
    hit_rate_plot(summary, figures / "hit_rate.png")
    opt_test = max(table.test(c) for c in space.valid_configs() if c.key in table.optimal_keys)
    best_test = max(table.test(c) for c in space.valid_configs())
    distribution_plot(runs, "best_test", "Held-out test nDCG@5 of each run's chosen config",
                      "Test nDCG@5, higher is better", figures / "test_ndcg.png",
                      ref_lines=[(best_test, f"best test score in grid ({best_test:.3f})"),
                                 (opt_test, f"tuning-optimal config ({opt_test:.3f})")])

    pd.set_option("display.width", 200)
    cols = ["budget", "method", "gap_mean", "gap_mean_lo", "gap_mean_hi", "gap_median",
            "hit_rate", "hit_rate_lo", "hit_rate_hi", "rank_median", "best_test_mean"]
    print(summary[cols].round(4).to_string(index=False))
    print()
    cols = ["budget", "gap_p_two_sided_holm", "gap_p_one_sided_holm", "gap_cliffs_delta",
            "hit_ga", "hit_random", "hit_p_fisher_holm", "test_p_two_sided_holm", "test_cliffs_delta"]
    print(tests[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nWrote {tables.relative_to(ROOT)}/summary_by_budget.csv, stats_by_budget.csv and 4 figures in "
          f"{figures.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
