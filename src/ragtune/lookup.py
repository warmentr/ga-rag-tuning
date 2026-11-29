"""Lookup-table access and the unique-evaluation budget counter.

Both search methods evaluate configs only through `BudgetedEvaluator`, so the
fairness rule lives in one place:
- The budget counts UNIQUE configs. The first evaluation of a config costs 1;
  revisits are free and return the remembered score.
- Requesting a new config when the budget is spent raises `BudgetExhausted`.
- Methods see only tuning nDCG. Test nDCG is used only in `result()`, to
  report the held-out score of the config the method chose.
- The chosen config is the best tuning score found; among ties, the one
  found first.
- Invalid configs are rejected (methods must call `SearchSpace.repair` first).
- Optional `max_calls` caps total calls (unique + revisits), as a guard
  against a method that keeps revisiting without spending budget.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .space import Config, SearchSpace


class BudgetExhausted(Exception):
    """A new config was requested after the unique-evaluation budget was spent."""


class CallLimitReached(Exception):
    """Total calls (unique + revisits) hit `max_calls`."""


class LookupTable:
    def __init__(self, space: SearchSpace, tuning: dict[str, float], test: dict[str, float]):
        valid = {c.key for c in space.valid_configs()}
        for name, scores in (("tuning", tuning), ("test", test)):
            if set(scores) != valid:
                missing, extra = valid - set(scores), set(scores) - valid
                raise ValueError(f"{name} scores must cover exactly the valid configs "
                                 f"(missing {len(missing)}, extra {len(extra)})")
        self.space = space
        self._tuning = dict(tuning)
        self._test = dict(test)
        self.best_tuning = max(self._tuning.values())
        self.optimal_keys = frozenset(k for k, v in self._tuning.items() if v == self.best_tuning)
        self._sorted_tuning = np.sort(np.fromiter(self._tuning.values(), dtype=float))

    @classmethod
    def from_csv(cls, path: str | Path, space: SearchSpace) -> "LookupTable":
        tuning, test = {}, {}
        with Path(path).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tuning[row["key"]] = float(row["tuning_ndcg"])
                test[row["key"]] = float(row["test_ndcg"])
        return cls(space, tuning, test)

    def __len__(self) -> int:
        return len(self._tuning)

    def tuning(self, config: Config) -> float:
        return self._tuning[config.key]

    def test(self, config: Config) -> float:
        return self._test[config.key]

    def rank(self, tuning_score: float) -> int:
        """1 + number of configs with a strictly better tuning score (ties share a rank)."""
        n_better = len(self._sorted_tuning) - np.searchsorted(self._sorted_tuning, tuning_score, side="right")
        return int(n_better) + 1


@dataclass(frozen=True)
class Step:
    """State after one unique evaluation."""

    n_unique: int
    n_calls: int
    key: str
    tuning: float
    best_tuning: float


@dataclass
class BudgetedEvaluator:
    table: LookupTable
    budget: int
    max_calls: int | None = None
    _seen: dict[Config, float] = field(default_factory=dict, init=False, repr=False)
    _best: tuple[Config, float] | None = field(default=None, init=False, repr=False)
    n_calls: int = field(default=0, init=False)
    trajectory: list[Step] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        if self.budget < 1:
            raise ValueError(f"budget must be >= 1, got {self.budget}")
        if self.budget > len(self.table):
            raise ValueError(f"budget {self.budget} exceeds the {len(self.table)} valid configs")

    # ---- state ---------------------------------------------------------------

    @property
    def n_unique(self) -> int:
        return len(self._seen)

    @property
    def n_revisits(self) -> int:
        return self.n_calls - self.n_unique

    @property
    def remaining(self) -> int:
        return self.budget - self.n_unique

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0

    def seen(self, config: Config) -> bool:
        return config in self._seen

    @property
    def best(self) -> tuple[Config, float]:
        if self._best is None:
            raise RuntimeError("nothing evaluated yet")
        return self._best

    # ---- evaluation ------------------------------------------------------------

    def evaluate(self, config: Config) -> float:
        """Tuning nDCG of `config`; costs one unit of budget the first time only."""
        if self.max_calls is not None and self.n_calls >= self.max_calls:
            raise CallLimitReached(f"reached max_calls={self.max_calls}")
        if config in self._seen:
            self.n_calls += 1
            return self._seen[config]
        if not self.table.space.is_valid(config):
            raise ValueError(f"invalid config {config.key}; repair it before evaluating")
        if self.exhausted:
            raise BudgetExhausted(f"budget of {self.budget} unique evaluations is spent")
        score = self.table.tuning(config)
        self.n_calls += 1
        self._seen[config] = score
        if self._best is None or score > self._best[1]:  # strict: ties keep the first found
            self._best = (config, score)
        self.trajectory.append(Step(self.n_unique, self.n_calls, config.key, score, self._best[1]))
        return score

    # ---- reporting -------------------------------------------------------------

    def best_so_far(self) -> np.ndarray:
        """Best tuning score after each unique evaluation (length n_unique)."""
        return np.array([s.best_tuning for s in self.trajectory])

    def gap_curve(self) -> np.ndarray:
        """Gap to the grid optimum after each unique evaluation."""
        return self.table.best_tuning - self.best_so_far()

    def result(self) -> dict:
        config, tuning = self.best
        return {
            "budget": self.budget,
            "n_unique": self.n_unique,
            "n_calls": self.n_calls,
            "n_revisits": self.n_revisits,
            "best_key": config.key,
            "best_tuning": tuning,
            "best_test": self.table.test(config),
            "gap": self.table.best_tuning - tuning,
            "rank": self.table.rank(tuning),
            "hit_optimum": config.key in self.table.optimal_keys,
            "evals_to_best": next(s.n_unique for s in self.trajectory if s.key == config.key),
        }
