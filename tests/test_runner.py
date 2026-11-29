from pathlib import Path

import numpy as np
import pytest

from ragtune.lookup import LookupTable
from ragtune.runner import run_one
from ragtune.search.ga import GAParams
from ragtune.space import SearchSpace

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup():
    space = SearchSpace.from_yaml(ROOT / "config" / "search_space.yaml")
    tuning = {c.key: float(sum(space.encode(c))) for c in space.valid_configs()}  # synthetic
    table = LookupTable(space, tuning, {k: -v for k, v in tuning.items()})
    return space, table, GAParams.from_yaml(ROOT / "config" / "ga_params.yaml")


@pytest.mark.parametrize("method", ["random", "ga"])
def test_record_shape_and_consistency(setup, method):
    space, table, params = setup
    r = run_one(method, 0.10, 7, space, table, params)
    assert (r["method"], r["budget"], r["seed"]) == (method, 57, 7)
    t = r["trajectory"]
    assert len(t["key"]) == r["n_unique"] == 57
    assert t["best_tuning"] == list(np.maximum.accumulate(t["tuning"]))
    assert r["best_tuning"] == t["best_tuning"][-1]
    assert r["gap"] == table.best_tuning - r["best_tuning"]
    assert r["stopped_by"] == "budget"


@pytest.mark.parametrize("method", ["random", "ga"])
def test_deterministic(setup, method):
    space, table, params = setup
    a = run_one(method, 0.05, 3, space, table, params)
    b = run_one(method, 0.05, 3, space, table, params)
    a.pop("seconds")
    b.pop("seconds")
    assert a == b


def test_bad_method(setup):
    with pytest.raises(ValueError):
        run_one("hillclimb", 0.05, 1, *setup)
