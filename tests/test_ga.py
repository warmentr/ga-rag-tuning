"""GA tests on SYNTHETIC lookup tables only: the real table must not be used
for GA runs until config/ga_params.yaml is committed (frozen)."""

import random
from pathlib import Path

import numpy as np
import pytest

from ragtune.lookup import BudgetedEvaluator, LookupTable
from ragtune.search.ga import GAParams, genetic_algorithm
from ragtune.space import SearchSpace

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")


@pytest.fixture(scope="module")
def params():
    return GAParams.from_yaml(ROOT / "config" / "ga_params.yaml")


@pytest.fixture(scope="module")
def table(space):
    # smooth synthetic landscape: higher gene indices are better
    tuning = {c.key: float(sum(space.encode(c))) for c in space.valid_configs()}
    return LookupTable(space, tuning, {k: -v for k, v in tuning.items()})


def run(space, table, params, budget, seed, max_calls=None):
    ev = BudgetedEvaluator(table, budget, max_calls=max_calls or params.max_calls(budget))
    return genetic_algorithm(space, ev, np.random.default_rng(seed), params)


def test_params_match_frozen_config(params):
    assert params == GAParams(population_size=10, expected_num_mutations=1, p_xover=0.5,
                              p_swap=0.5, tournament_k=3, elitism=1, max_calls_per_budget=20)
    assert params.max_calls(28) == 560


@pytest.mark.parametrize("budget", [28, 57, 114])
def test_spends_exactly_budget(space, table, params, budget):
    ev, info = run(space, table, params, budget, 1)
    assert info["stopped_by"] == "budget"
    assert ev.n_unique == budget and ev.exhausted
    assert all(space.is_valid(space.decode(space.encode(c))) for c in ev._seen)


def test_deterministic_given_seed(space, table, params):
    a, ia = run(space, table, params, 57, 11)
    b, ib = run(space, table, params, 57, 11)
    assert [s.key for s in a.trajectory] == [s.key for s in b.trajectory]
    assert a.n_calls == b.n_calls and ia == ib


def test_different_seeds_differ(space, table, params):
    a, _ = run(space, table, params, 28, 1)
    b, _ = run(space, table, params, 28, 2)
    assert [s.key for s in a.trajectory] != [s.key for s in b.trajectory]


def test_global_rng_state_restored(space, table, params):
    random.seed(123)
    np.random.seed(123)
    py, npy = random.getstate(), np.random.get_state()
    run(space, table, params, 28, 3)
    assert random.getstate() == py
    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
               for x, y in zip(np.random.get_state(), npy))


def test_call_limit_stops_and_is_reported(space, table, params):
    ev, info = run(space, table, params, 114, 4, max_calls=15)
    assert info["stopped_by"] == "call_limit"
    assert ev.n_calls == 15 and ev.n_unique < 114


def test_improves_on_initial_population(space, table, params):
    # on a smooth synthetic landscape, evolution should beat its own random start
    gains = []
    for seed in range(20):
        ev, _ = run(space, table, params, 57, seed)
        init_best = max(s.tuning for s in ev.trajectory[: params.population_size])
        gains.append(ev.best[1] - init_best)
    assert np.mean(gains) > 0


def test_rejects_unimplemented_operator(tmp_path):
    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "ga_params.yaml").read_text())
    cfg["crossover"]["operator"] = "one_point"
    p = tmp_path / "ga.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        GAParams.from_yaml(p)
