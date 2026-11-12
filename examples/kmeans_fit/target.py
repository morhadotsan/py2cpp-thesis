"""Example 7: scikit-learn KMeans.fit with supplied initial centres (Lloyd's algorithm).

With init=<centres> and n_init=1 nothing is random. The core is compiled Cython
(lloyd_iter_chunked_dense). It also moves the centre of a cluster that lost all its
points to the point farthest from its centre (_relocate_empty_clusters_dense).
scikit-learn scales tol by the mean variance of X, centres X before the loop, and stops
when no label changes or when the centres move less than the scaled tol.
OpenMP is limited to one thread so that partial sums are added in a fixed order.
See examples/own_numpy/target.py for the meaning of the functions below.
"""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def run(X, init, max_iter, tol):
    with threadpool_limits(limits=1, user_api="openmp"):
        model = KMeans(n_clusters=len(init), init=init, n_init=1, max_iter=int(max_iter), tol=float(tol)).fit(X)
    return model.labels_, model.cluster_centers_, model.inertia_, model.n_iter_


def _blobs(rng, n, d, k, max_iter=300, tol=1e-4):
    centers = rng.normal(0.0, 5.0, (k, d))
    X = centers[rng.integers(0, k, n)] + rng.normal(0.0, 1.0, (n, d))
    init = X[rng.choice(n, k, replace=False)].copy()  # k different points of X
    return {"X": X, "init": init, "max_iter": max_iter, "tol": tol}


def _empty_cluster(rng, n=60, d=2):
    # The last centre is far from every point: its cluster is empty after the first step and is moved.
    case = _blobs(rng, n, d, 3)
    case["init"][2] = 1000.0
    return case


def _duplicate_init(rng):
    # Two equal centres: every point goes to the first one, so the second cluster is empty.
    case = _blobs(rng, 50, 3, 4)
    case["init"][3] = case["init"][1]
    return case


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (10, 150, 700):  # more than 256 rows uses several chunks
        for d in (1, 2, 4):
            for k in (2, 3, 6) if not edge_cases else (1, 2, 3, 6):
                cases.append(_blobs(rng, n, d, k))
    if edge_cases:
        cases += [_empty_cluster(rng), _empty_cluster(rng, 300, 3), _duplicate_init(rng)]
        cases += [_blobs(rng, 100, 2, 4, max_iter=1), _blobs(rng, 100, 2, 4, max_iter=2, tol=0.0)]  # stops early
        cases += [_blobs(rng, 100, 2, 4, tol=10.0)]  # stops on the centre shift, not on equal labels
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_blobs(rng, n, d, k) for n, d, k in ((50, 2, 3), (150, 4, 3), (80, 3, 4), (120, 2, 5), (60, 5, 2), (300, 3, 4))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_blobs(rng, n, d, k) for n, d, k in ((90, 3, 3), (200, 2, 4), (40, 6, 5))]
    edge = [_empty_cluster(rng, 80, 3), _duplicate_init(rng), _blobs(rng, 60, 2, 1),
            _blobs(rng, 120, 3, 4, max_iter=2, tol=0.0), _blobs(rng, 120, 3, 4, tol=10.0)]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    too_few_samples = _blobs(rng, 6, 2, 3)
    too_few_samples["X"], too_few_samples["init"] = too_few_samples["X"][:2], rng.normal(size=(3, 2))
    with_nan = _blobs(rng, 30, 2, 3)
    with_nan["X"][5, 0] = np.nan
    mismatch = _blobs(rng, 30, 3, 3)
    mismatch["init"] = mismatch["init"][:, :2]  # centres with fewer features than X
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first three cases are unchanged
    with_inf = _blobs(more, 30, 2, 3)
    with_inf["X"][1, 1] = np.inf
    nan_init = _blobs(more, 30, 2, 3)
    nan_init["init"][0, 0] = np.nan
    no_iterations = _blobs(more, 30, 2, 3, max_iter=0)
    negative_tol = _blobs(more, 30, 2, 3, tol=-1.0)
    one_d = _blobs(more, 30, 2, 3)
    one_d["X"] = one_d["X"][:, 0]
    return [too_few_samples, with_nan, mismatch, with_inf, nan_init, no_iterations, negative_tol, one_d,
            {"X": np.empty((0, 2)), "init": more.normal(size=(2, 2)), "max_iter": 300, "tol": 1e-4}]
