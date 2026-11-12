"""Example 2: scikit-learn StandardScaler.fit_transform (library Python code, no native core).

See examples/own_numpy/target.py for the meaning of the functions below.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def run(X):
    return StandardScaler().fit_transform(X)


def _matrix(rng, n, d, scale=1.0, constant_columns=()):
    X = rng.normal(5.0, 3.0 * scale, (n, d))
    for j in constant_columns:  # zero variance: scikit-learn sets the scale to 1
        X[:, j] = 2.5
    return {"X": X}


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (1, 2, 10, 150, 500) if edge_cases else (2, 10, 150, 500):
        for d in (1, 4, 12):
            cases.append(_matrix(rng, n, d))
            cases.append(_matrix(rng, n, d, scale=1e4))
            if edge_cases:
                cases.append(_matrix(rng, n, d, constant_columns=(0,)))
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_matrix(rng, n, d) for n, d in ((20, 3), (50, 4), (150, 4), (10, 8), (100, 2), (30, 6))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_matrix(rng, n, d) for n, d in ((40, 5), (200, 3), (75, 10))]
    edge = [
        _matrix(rng, 30, 4, constant_columns=(1, 3)),
        _matrix(rng, 1, 4),
        _matrix(rng, 50, 3, scale=1e4),
    ]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    with_nan = _matrix(rng, 20, 3)
    with_nan["X"][[2, 7], 1] = np.nan  # scikit-learn ignores NaN in the statistics and keeps it in the output
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first two cases are unchanged
    return [with_nan, {"X": np.full((4, 2), np.inf)},
            {"X": np.empty((0, 3))}, {"X": more.normal(size=5)}, {"X": more.normal(size=(2, 3, 2))},
            {"X": np.empty((5, 0))}, {"X": np.full((3, 2), -np.inf)}]
