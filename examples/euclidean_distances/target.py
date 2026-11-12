"""Example 4: scikit-learn euclidean_distances(X, Y).

scikit-learn computes sqrt(|x|^2 - 2 x.y + |y|^2) and clips small negative
values to 0, so identical rows give exactly 0 or a tiny positive number.
See examples/own_numpy/target.py for the meaning of the functions below.
"""

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


def run(X, Y):
    return euclidean_distances(X, Y)


def _pair(rng, n, m, d, scale=1.0, shared_rows=0):
    X = rng.normal(0.0, scale, (n, d))
    Y = rng.normal(0.0, scale, (m, d))
    Y[:shared_rows] = X[:shared_rows]  # identical rows in X and Y
    return {"X": X, "Y": Y}


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n, m in ((1, 1), (5, 3), (40, 60), (300, 200)) if edge_cases else ((5, 3), (40, 60), (300, 200)):
        for d in (1, 3, 10):
            cases.append(_pair(rng, n, m, d))
            if edge_cases:
                cases.append(_pair(rng, n, m, d, scale=1e3, shared_rows=min(n, m)))
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_pair(rng, n, m, d) for n, m, d in ((10, 8, 3), (30, 20, 4), (50, 50, 2), (5, 40, 6), (25, 15, 10), (60, 30, 3))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_pair(rng, n, m, d) for n, m, d in ((20, 25, 5), (80, 40, 3), (12, 12, 8))]
    edge = [_pair(rng, 15, 10, 4, shared_rows=10), _pair(rng, 1, 1, 1), _pair(rng, 30, 20, 3, scale=1e3, shared_rows=5)]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    mismatch = {"X": rng.normal(size=(5, 3)), "Y": rng.normal(size=(4, 2))}  # different numbers of features
    with_nan = _pair(rng, 6, 4, 3)
    with_nan["X"][1, 0] = np.nan
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first two cases are unchanged
    with_inf = _pair(more, 5, 4, 2)
    with_inf["Y"][2, 1] = np.inf
    return [mismatch, with_nan,
            {"X": np.empty((0, 3)), "Y": more.normal(size=(4, 3))}, {"X": more.normal(size=3), "Y": more.normal(size=(4, 3))},
            with_inf, {"X": np.empty((3, 0)), "Y": np.empty((4, 0))}]
