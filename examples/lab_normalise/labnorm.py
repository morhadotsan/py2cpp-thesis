"""In-house column normalisation of a (fictional) lab. Unpublished: written for this thesis, so no model has seen it.

Each column is centred on a trimmed mean, divided by a robust spread and softly clipped.
"""

import numpy as np

CLIP = 4.0


def _centre(col):
    n = col.size
    s = np.sort(col)
    k = n // 8  # trim an eighth from each end
    if n - 2 * k < 4:  # too few values left: plain median
        return float(np.median(s))
    return float(np.mean(s[k:n - k]))


def _spread(col):
    dev = np.abs(col - np.median(col))
    mad = np.median(dev)
    if mad > 0:
        return 1.4826 * mad
    mean_dev = np.mean(dev)
    if mean_dev > 0:  # more than half of the values are equal
        return 1.2533 * mean_dev
    return 1.0  # constant column


def _soft_clip(z, clip):
    """Values beyond +-clip are compressed logarithmically instead of cut."""
    big = np.abs(z) > clip
    out = z.copy()
    out[big] = np.sign(z[big]) * (clip + np.log1p(np.abs(z[big]) - clip))
    return out


def normalise(X, clip=CLIP):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("normalise needs a 2-d array with at least 2 rows")
    if not np.all(np.isfinite(X)):
        raise ValueError("normalise does not accept NaN or infinite values")
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        out[:, j] = _soft_clip((col - _centre(col)) / _spread(col), clip)
    return out
