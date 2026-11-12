"""Example 8: an in-house library that Claude cannot know (labnorm.py next to this file, unpublished).

The control case for experiment E3 (PLAN.md §12.3, point 5): with the script only (S) there is no
memory of the library to fall back on. Test inputs use the main rules (trimmed mean, MAD spread,
soft clipping of outliers); the fallbacks (median centre for 2–3 rows, mean-deviation spread when
most values are equal, spread 1 for a constant column) appear only in discovery and holdout inputs.
See examples/own_numpy/target.py for the meaning of the functions below.
"""

import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from labnorm import normalise  # noqa: E402


def run(X):
    return normalise(X)


def _matrix(rng, n, d, outliers=True, ties=(), constant=()):
    X = rng.normal(10.0, 2.0, (n, d))
    if outliers:  # a tenth of each column far out: soft clipping
        for j in range(d):
            rows = rng.choice(n, max(1, n // 10), replace=False)
            X[rows, j] += rng.choice([-1.0, 1.0], rows.size) * rng.uniform(15.0, 40.0, rows.size)
    for j in ties:  # more than half of the values equal: the median deviation is 0
        X[: n // 2 + 1, j] = 7.0
    for j in constant:
        X[:, j] = 3.25
    return {"X": X}


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (2, 3, 5, 8, 9, 50, 200) if edge_cases else (9, 50, 200):
        for d in (1, 3):
            cases.append(_matrix(rng, n, d, outliers=False))
            cases.append(_matrix(rng, n, d))
            if edge_cases:
                cases.append(_matrix(rng, n, d, ties=(0,), constant=(d - 1,) if d > 1 else ()))
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_matrix(rng, n, d) for n, d in ((20, 3), (50, 4), (150, 2), (10, 5), (100, 3), (33, 6))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_matrix(rng, n, d) for n, d in ((40, 3), (120, 4), (64, 2))]
    edge = [
        _matrix(rng, 30, 3, ties=(1,)),  # mean-deviation spread
        _matrix(rng, 25, 3, constant=(0, 2)),  # spread 1
        _matrix(rng, 3, 4, outliers=False),  # median centre
        _matrix(rng, 2, 2, outliers=False),  # median centre, two rows
    ]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    with_nan = _matrix(rng, 20, 3)
    with_nan["X"][4, 1] = np.nan
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first three cases are unchanged
    return [with_nan, {"X": np.full((5, 2), np.inf)}, _matrix(rng, 1, 3, outliers=False),
            {"X": more.normal(size=6)}, {"X": np.empty((0, 3))}, {"X": more.normal(size=(2, 3, 2))},
            {"X": np.full((4, 2), -np.inf)}]
