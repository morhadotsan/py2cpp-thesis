"""Example 6: scikit-learn silhouette_score(X, labels), as in the original K-Means script.

A sample that is alone in its cluster gets a silhouette value of 0.
See examples/own_numpy/target.py for the meaning of the functions below.
"""

import numpy as np
from sklearn.metrics import silhouette_score


def run(X, labels):
    return silhouette_score(X, labels)


def _clusters(rng, n, d, k, singletons=0):
    centers = rng.normal(0.0, 4.0, (k, d))
    labels = np.concatenate([np.arange(k), rng.integers(0, k - singletons, n - k)])  # every label used
    X = centers[labels] + rng.normal(0.0, 1.0, (n, d))
    return {"X": X, "labels": labels.astype(np.int64)}


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (3, 10, 150, 600) if edge_cases else (10, 150, 600):
        for d in (1, 2, 4):
            for k in (2, 3, 6):
                if k < n:
                    cases.append(_clusters(rng, n, d, k))
                    if edge_cases:
                        cases.append(_clusters(rng, n, d, k, singletons=1))
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_clusters(rng, n, d, k) for n, d, k in ((30, 2, 3), (150, 4, 3), (60, 3, 4), (100, 2, 5), (40, 5, 2), (80, 4, 6))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_clusters(rng, n, d, k) for n, d, k in ((90, 3, 3), (200, 2, 4), (45, 6, 5))]
    edge = [_clusters(rng, 50, 3, 4, singletons=2), _clusters(rng, 3, 2, 2), _clusters(rng, 400, 2, 2)]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    one_label = _clusters(rng, 20, 2, 1)  # silhouette needs 2 <= labels < samples
    every_sample_alone = _clusters(rng, 6, 2, 6)
    with_nan = _clusters(rng, 30, 2, 3)
    with_nan["X"][3, 0] = np.nan
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first three cases are unchanged
    short_labels = _clusters(more, 20, 2, 3)
    short_labels["labels"] = short_labels["labels"][:19]
    with_inf = _clusters(more, 20, 2, 3)
    with_inf["X"][2, 1] = np.inf
    one_d = _clusters(more, 20, 2, 3)
    one_d["X"] = one_d["X"][:, 0]
    return [one_label, every_sample_alone, with_nan, short_labels, with_inf, one_d,
            {"X": np.empty((0, 2)), "labels": np.empty(0, dtype=np.int64)}]
