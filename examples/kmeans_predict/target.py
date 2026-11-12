"""Example 5: scikit-learn KMeans.predict with supplied cluster centres.

The model is not fitted: its centres are set directly, so only the prediction
code runs. The core of prediction is compiled Cython (lloyd_iter_chunked_dense).
See examples/own_numpy/target.py for the meaning of the functions below.
"""

import numpy as np
from sklearn.cluster import KMeans


def run(X, centers):
    model = KMeans(n_clusters=len(centers))
    model.cluster_centers_ = centers
    model.n_features_in_ = centers.shape[1]
    model._n_threads = 1
    return model.predict(X)


def _blobs(rng, n, d, k, spread=1.0):
    centers = rng.normal(0.0, 5.0, (k, d))
    X = centers[rng.integers(0, k, n)] + rng.normal(0.0, spread, (n, d))
    return {"X": X, "centers": centers}


def _tie():
    # The middle point is exactly as far from both centres; the library's tie rule decides.
    return {"X": np.array([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]]), "centers": np.array([[0.0, 0.0], [2.0, 0.0]])}


def _duplicate_centres(rng):
    case = _blobs(rng, 40, 3, 3)
    case["centers"][2] = case["centers"][0]
    return case


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (1, 5, 150, 1000) if edge_cases else (5, 150, 1000):  # more than 256 rows uses several chunks
        for d in (1, 2, 4):
            for k in (1, 3, 8) if edge_cases else (3, 8):
                cases.append(_blobs(rng, n, d, k))
    if edge_cases:
        cases += [_tie(), _duplicate_centres(rng)]
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_blobs(rng, n, d, k) for n, d, k in ((50, 2, 3), (150, 4, 3), (80, 3, 4), (120, 2, 5), (60, 5, 2), (100, 4, 6))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_blobs(rng, n, d, k) for n, d, k in ((90, 3, 3), (200, 2, 4), (40, 6, 5))]
    edge = [_tie(), _duplicate_centres(rng), _blobs(rng, 600, 4, 1), _blobs(rng, 1, 3, 2)]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    mismatch = _blobs(rng, 20, 3, 2)
    mismatch["X"] = mismatch["X"][:, :2]  # X has fewer features than the centres
    with_nan = _blobs(rng, 20, 2, 3)
    with_nan["X"][4, 1] = np.nan
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first two cases are unchanged
    with_inf = _blobs(more, 20, 2, 3)
    with_inf["X"][3, 0] = -np.inf
    one_d = _blobs(more, 20, 2, 3)
    one_d["X"] = one_d["X"][:, 0]
    return [mismatch, with_nan, {"X": np.empty((0, 2)), "centers": more.normal(size=(3, 2))}, with_inf, one_d]
