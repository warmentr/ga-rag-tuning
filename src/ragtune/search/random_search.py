"""Random search baseline.

Draws configs uniformly from the valid space (`SearchSpace.sample`: uniform
genome + the shared `repair`) and evaluates each through the shared
`BudgetedEvaluator` until the unique-evaluation budget is spent. Duplicate
draws are free revisits under the budget rule, so the run always ends with
exactly `budget` unique configs, i.e. a uniform random sample without
replacement. With the same rng seed, a larger budget's run extends a smaller
budget's run (same first draws).
"""

from __future__ import annotations

import numpy as np

from ..lookup import BudgetedEvaluator
from ..space import SearchSpace


def random_search(space: SearchSpace, evaluator: BudgetedEvaluator, rng: np.random.Generator) -> BudgetedEvaluator:
    """Run until the evaluator's budget is exhausted; returns the evaluator."""
    while not evaluator.exhausted:
        evaluator.evaluate(space.sample(rng))
    return evaluator
