"""Genetic algorithm (LEAP) over the same space, evaluator, and repair as random search.

Settings come from config/ga_params.yaml (frozen before any comparison).
Generational EA, population N; per offspring: tournament selection -> clone
-> uniform crossover -> randint mutation -> shared repair -> evaluate; then
elitist survival of the best k parents.

Stopping: the run ends when the shared `BudgetedEvaluator` raises
`BudgetExhausted` (budget spent, possibly mid-generation) or
`CallLimitReached` (total calls hit max_calls: the population kept
producing already-seen configs). The latter is recorded in the returned info.

Randomness: initialization and repair use the run's explicit numpy
Generator. LEAP's operators draw from the global `random` and `np.random`
modules, so the run seeds both from the Generator and restores their prior
state afterwards. Runs are deterministic given the Generator's seed.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..lookup import BudgetedEvaluator, BudgetExhausted, CallLimitReached
from ..space import SearchSpace


@dataclass(frozen=True)
class GAParams:
    population_size: int
    expected_num_mutations: float
    p_xover: float
    p_swap: float
    tournament_k: int
    elitism: int
    max_calls_per_budget: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GAParams":
        c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        expected = {
            "mutation.operator": (c["mutation"]["operator"], "mutate_randint"),
            "crossover.operator": (c["crossover"]["operator"], "uniform"),
            "selection.operator": (c["selection"]["operator"], "tournament"),
            "initialization": (c["initialization"], "uniform_repair"),
            "invalid_children": (c["invalid_children"], "repair"),
        }
        for name, (got, want) in expected.items():
            if got != want:
                raise ValueError(f"ga_params {name} = {got!r}; only {want!r} is implemented")
        return cls(
            population_size=c["population_size"],
            expected_num_mutations=c["mutation"]["expected_num_mutations"],
            p_xover=c["crossover"]["p_xover"],
            p_swap=c["crossover"]["p_swap"],
            tournament_k=c["selection"]["k"],
            elitism=c["elitism"],
            max_calls_per_budget=c["stopping"]["max_calls_per_budget"],
        )

    def max_calls(self, budget: int) -> int:
        return self.max_calls_per_budget * budget


@contextmanager
def _seeded_globals(rng: np.random.Generator):
    """Seed `random` and `np.random` from rng for LEAP; restore their state on exit."""
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(int(rng.integers(2**32)))
    np.random.seed(int(rng.integers(2**32)))
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def genetic_algorithm(
    space: SearchSpace,
    evaluator: BudgetedEvaluator,
    rng: np.random.Generator,
    params: GAParams,
) -> tuple[BudgetedEvaluator, dict]:
    """Run the GA until the evaluator stops it. Returns (evaluator, info)."""
    from leap_ec import context as leap_context
    from leap_ec import ops
    from leap_ec.algorithm import generational_ea
    from leap_ec.decoder import IdentityDecoder
    from leap_ec.int_rep.ops import mutate_randint
    from leap_ec.problem import ScalarProblem
    from leap_ec.representation import Representation

    class LookupProblem(ScalarProblem):
        def __init__(self):
            super().__init__(maximize=True)

        def evaluate(self, phenome):
            return evaluator.evaluate(space.decode(phenome))

    def initialize():
        return np.array(space.repair(space.random_genome(rng), rng), dtype=int)

    def repair(next_individual):
        for ind in next_individual:
            ind.genome = np.array(space.repair(ind.genome, rng), dtype=int)
            yield ind

    bounds = [(0, n - 1) for n in space.cardinalities]  # inclusive, as LEAP expects
    pipeline = [
        lambda pop: ops.tournament_selection(pop, k=params.tournament_k),
        ops.clone,
        ops.UniformCrossover(p_xover=params.p_xover, p_swap=params.p_swap),
        mutate_randint(bounds=bounds, expected_num_mutations=params.expected_num_mutations),
        repair,
        ops.evaluate,
        ops.pool(size=params.population_size),
    ]

    stopped_by = None
    with _seeded_globals(rng):
        try:
            generational_ea(
                max_generations=10**9,  # stopping is by budget / call limit only
                pop_size=params.population_size,
                problem=LookupProblem(),
                representation=Representation(initialize=initialize, decoder=IdentityDecoder()),
                pipeline=pipeline,
                k_elites=params.elitism,
                context=leap_context,
            )
        except BudgetExhausted:
            stopped_by = "budget"
        except CallLimitReached:
            stopped_by = "call_limit"
    if stopped_by is None:
        raise RuntimeError("GA ended without exhausting its budget or call limit")
    generations = leap_context["leap"]["generation"]
    return evaluator, {"stopped_by": stopped_by, "generations": generations}
