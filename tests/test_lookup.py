from pathlib import Path

import numpy as np
import pytest

from ragtune.lookup import BudgetedEvaluator, BudgetExhausted, CallLimitReached, LookupTable
from ragtune.space import Config, SearchSpace

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "lookup_table" / "lookup_table.csv"


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")


@pytest.fixture(scope="module")
def table(space):
    # synthetic: tuning score = index / 1000 except two tied optima; test = 1 - tuning
    configs = space.valid_configs()
    tuning = {c.key: i / 1000 for i, c in enumerate(configs)}
    tuning[configs[3].key] = tuning[configs[7].key] = 0.9
    test = {k: 1 - v for k, v in tuning.items()}
    return LookupTable(space, tuning, test)


def cfg(space, i):
    return space.valid_configs()[i]


def test_table_validates_coverage(space):
    keys = [c.key for c in space.valid_configs()]
    with pytest.raises(ValueError):
        LookupTable(space, {k: 0.0 for k in keys[:-1]}, {k: 0.0 for k in keys})
    with pytest.raises(ValueError):
        LookupTable(space, {**{k: 0.0 for k in keys}, "bogus": 1.0}, {k: 0.0 for k in keys})


def test_table_best_optima_rank(space, table):
    assert table.best_tuning == 0.9
    assert table.optimal_keys == {cfg(space, 3).key, cfg(space, 7).key}
    assert table.rank(0.9) == 1
    assert table.rank(0.569) == 3    # two optima strictly better; 0.569 is the top non-optimum
    assert table.rank(-1.0) == len(table) + 1  # every config strictly better


def test_unique_budget_and_free_revisits(space, table):
    ev = BudgetedEvaluator(table, budget=3)
    ev.evaluate(cfg(space, 10))
    ev.evaluate(cfg(space, 10))          # revisit: free
    ev.evaluate(cfg(space, 20))
    assert (ev.n_unique, ev.n_calls, ev.n_revisits, ev.remaining) == (2, 3, 1, 1)
    ev.evaluate(cfg(space, 30))
    assert ev.exhausted
    assert ev.evaluate(cfg(space, 20)) == table.tuning(cfg(space, 20))  # revisit after exhaustion ok
    with pytest.raises(BudgetExhausted):
        ev.evaluate(cfg(space, 40))
    assert ev.n_unique == 3


def test_best_tie_keeps_first_found(space, table):
    ev = BudgetedEvaluator(table, budget=5)
    for i in (50, 7, 3, 60):
        ev.evaluate(cfg(space, i))
    assert ev.best[0] == cfg(space, 7)
    r = ev.result()
    assert r["hit_optimum"] and r["gap"] == 0.0 and r["rank"] == 1
    assert r["evals_to_best"] == 2
    assert r["best_test"] == pytest.approx(0.1)


def test_trajectory_and_curves(space, table):
    ev = BudgetedEvaluator(table, budget=4)
    for i in (100, 50, 200, 100, 150):
        ev.evaluate(cfg(space, i))
    assert ev.best_so_far().tolist() == pytest.approx([0.1, 0.1, 0.2, 0.2])
    assert ev.gap_curve().tolist() == pytest.approx([0.8, 0.8, 0.7, 0.7])
    assert [s.n_calls for s in ev.trajectory] == [1, 2, 3, 5]
    r = ev.result()
    assert (r["best_key"], r["n_unique"], r["n_revisits"]) == (cfg(space, 200).key, 4, 1)
    assert r["gap"] == pytest.approx(0.7) and not r["hit_optimum"]


def test_rejects_invalid_config(table):
    with pytest.raises(ValueError):
        BudgetedEvaluator(table, budget=2).evaluate(Config(128, 128, "bm25", False, 5))


def test_call_limit(space, table):
    ev = BudgetedEvaluator(table, budget=5, max_calls=3)
    for _ in range(3):
        ev.evaluate(cfg(space, 0))
    with pytest.raises(CallLimitReached):
        ev.evaluate(cfg(space, 0))


@pytest.mark.parametrize("budget", [0, 571])
def test_budget_bounds(table, budget):
    with pytest.raises(ValueError):
        BudgetedEvaluator(table, budget=budget)


def test_result_before_any_eval(table):
    with pytest.raises(RuntimeError):
        BudgetedEvaluator(table, budget=2).result()


@pytest.mark.skipif(not TABLE.exists(), reason="lookup table not built")
def test_real_table_loads(space):
    t = LookupTable.from_csv(TABLE, space)
    assert len(t) == 570
    assert t.best_tuning == pytest.approx(0.516847, abs=1e-6)
    assert len(t.optimal_keys) == 4
    assert all(k.startswith("cs512_ov0_dense_rr0_") for k in t.optimal_keys)
    full = BudgetedEvaluator(t, budget=570)
    for c in space.valid_configs():
        full.evaluate(c)
    assert full.result()["gap"] == 0.0
