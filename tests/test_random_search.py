from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ragtune.lookup import BudgetedEvaluator, LookupTable
from ragtune.search.random_search import random_search
from ragtune.space import SearchSpace

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")


@pytest.fixture(scope="module")
def table(space):
    configs = space.valid_configs()
    tuning = {c.key: i / len(configs) for i, c in enumerate(configs)}
    return LookupTable(space, tuning, dict(tuning))


def run(space, table, budget, seed):
    return random_search(space, BudgetedEvaluator(table, budget), np.random.default_rng(seed))


@pytest.mark.parametrize("budget", [1, 28, 57, 114, 570])
def test_spends_exactly_budget(space, table, budget):
    ev = run(space, table, budget, 1)
    assert ev.n_unique == budget and ev.exhausted
    assert len({s.key for s in ev.trajectory}) == budget


def test_deterministic_given_seed(space, table):
    a, b = run(space, table, 57, 7), run(space, table, 57, 7)
    assert [s.key for s in a.trajectory] == [s.key for s in b.trajectory]
    assert a.result() == b.result()


def test_different_seeds_differ(space, table):
    a, b = run(space, table, 28, 1), run(space, table, 28, 2)
    assert [s.key for s in a.trajectory] != [s.key for s in b.trajectory]


def test_larger_budget_extends_smaller(space, table):
    small = [s.key for s in run(space, table, 28, 3).trajectory]
    big = [s.key for s in run(space, table, 114, 3).trajectory]
    assert big[:28] == small


def test_full_budget_finds_optimum(space, table):
    r = run(space, table, 570, 5).result()
    assert r["gap"] == 0.0 and r["hit_optimum"]


def test_first_draw_uniform_over_valid(space, table):
    n = 20_000
    counts = Counter(run(space, table, 1, s).trajectory[0].key for s in range(n))
    # every chunking equally likely (19 chunkings x 30 configs each)
    by_chunking = Counter(k.split("_")[0] + "_" + k.split("_")[1] for k in counts.elements())
    expected = n / 19
    assert len(by_chunking) == 19
    assert all(abs(v - expected) / expected < 0.1 for v in by_chunking.values())
