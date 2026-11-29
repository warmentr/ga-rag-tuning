"""Run one (method, budget, seed) and log its trajectory.

Both methods get an identical `BudgetedEvaluator` (same table, budget, and
max_calls = ga_params.max_calls(budget)) and `numpy.random.default_rng(seed)`.
A run record holds the settings, `BudgetedEvaluator.result()`, how the run
stopped, and the trajectory (one entry per unique evaluation).
"""

from __future__ import annotations

import time

import numpy as np

from .lookup import BudgetedEvaluator, LookupTable
from .search.ga import GAParams, genetic_algorithm
from .search.random_search import random_search
from .space import SearchSpace

METHODS = ("random", "ga")


def run_one(
    method: str,
    budget_fraction: float,
    seed: int,
    space: SearchSpace,
    table: LookupTable,
    ga_params: GAParams,
) -> dict:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    budget = space.budget(budget_fraction)
    evaluator = BudgetedEvaluator(table, budget, max_calls=ga_params.max_calls(budget))
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    if method == "random":
        random_search(space, evaluator, rng)
        info = {"stopped_by": "budget", "generations": None}
    else:
        _, info = genetic_algorithm(space, evaluator, rng, ga_params)
    seconds = time.perf_counter() - t0

    return {
        "method": method,
        "budget_fraction": budget_fraction,
        "budget": budget,
        "seed": seed,
        **evaluator.result(),
        **info,
        "seconds": seconds,
        "trajectory": {
            "key": [s.key for s in evaluator.trajectory],
            "tuning": [s.tuning for s in evaluator.trajectory],
            "best_tuning": [s.best_tuning for s in evaluator.trajectory],
            "n_calls": [s.n_calls for s in evaluator.trajectory],
        },
    }
