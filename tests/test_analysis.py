import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ragtune.analysis.gaps import bootstrap_ci, convergence, mean_band, wilson_ci
from ragtune.analysis.stats import cliffs_delta_lower_is_better, compare, holm


def test_wilson_known_values():
    lo, hi = wilson_ci(16, 100)  # standard Wilson 95% for 16/100
    assert lo == pytest.approx(0.1007, abs=1e-3) and hi == pytest.approx(0.2448, abs=1e-3)
    lo, hi = wilson_ci(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.35


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.arange(100.0)
    a = bootstrap_ci(x, np.mean, 2000, np.random.default_rng(0))
    b = bootstrap_ci(x, np.mean, 2000, np.random.default_rng(0))
    assert a == b and a[0] < 49.5 < a[1]


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.2, 0.01]) == pytest.approx([0.2, 0.02])


def test_cliffs_delta():
    assert cliffs_delta_lower_is_better([0, 0], [1, 1]) == 1.0
    assert cliffs_delta_lower_is_better([1, 1], [0, 0]) == -1.0
    assert cliffs_delta_lower_is_better([0, 1], [0, 1]) == 0.0


def test_compare_directions():
    rows = []
    for b in (28, 57):
        for s in range(30):
            rows.append(dict(budget=b, method="ga", gap=0.0 if s % 3 else 0.01, hit_optimum=bool(s % 3), best_test=0.5))
            rows.append(dict(budget=b, method="random", gap=0.02, hit_optimum=False, best_test=0.4))
    out = compare(pd.DataFrame(rows))
    assert (out.gap_cliffs_delta == 1.0).all() and (out.test_cliffs_delta == 1.0).all()
    assert (out.gap_p_one_sided < 1e-6).all()
    assert (out.gap_p_two_sided_holm >= out.gap_p_two_sided).all()
    # matches scipy directly
    g = pd.DataFrame(rows)
    g = g[g.budget == 28]
    p = stats.mannwhitneyu(g[g.method == "ga"].gap, g[g.method == "random"].gap).pvalue
    assert out.gap_p_two_sided.iloc[0] == pytest.approx(p)


def test_convergence_and_band():
    recs = [{"trajectory": {"best_tuning": [0.1, 0.5, 0.5]}}, {"trajectory": {"best_tuning": [0.5, 0.5, 0.5]}}]
    c = convergence(recs, 0.5, 3)
    assert np.allclose(c["gap"], [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert c["hit"].tolist() == [[0, 1, 1], [1, 1, 1]]
    mean, lo, hi = mean_band(c["hit"], 500, np.random.default_rng(0))
    assert mean.tolist() == [0.5, 1.0, 1.0] and (lo <= mean).all() and (mean <= hi).all()
    with pytest.raises(ValueError):
        convergence(recs, 0.5, 4)
