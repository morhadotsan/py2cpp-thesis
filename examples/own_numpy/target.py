"""Example 1: own NumPy functions (softmax and moving average).

Every example defines:
    run(**inputs)       the computation to convert to C++
    discovery_inputs(edge_cases=True)
                        many inputs, run under coverage only (step 1);
                        edge_cases=False leaves the edge cases out (experiment E5)
    test_inputs()       a few inputs whose outputs are recorded for repair (step 3)
    holdout_inputs()    a few different inputs, used once at the end (step 6)
    outside_inputs()    optional: inputs outside the supported range (the C++ should fail loudly)
Edge cases go into discovery and holdout inputs, not test inputs (PLAN.md, step 3).
"""

import numpy as np


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def moving_average(x, window):
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def run(x, window):
    return softmax(x), moving_average(x, window)


def _case(rng, n, window, scale=1.0):
    return {"x": rng.normal(0.0, scale, n), "window": window}


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = []
    for n in (1, 2, 5, 50, 200):
        for scale in (1.0, 1000.0):  # large values: softmax must subtract the maximum
            for window in sorted({1, max(1, n // 2), n}):
                if edge_cases or not (n < 5 or scale > 1 or window in (1, n)):
                    cases.append(_case(rng, n, window, scale))
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [_case(rng, n, w) for n, w in ((10, 3), (30, 5), (100, 7), (64, 4), (20, 2), (50, 10))]


def holdout_inputs():
    rng = np.random.default_rng(2)
    typical = [_case(rng, n, w) for n, w in ((40, 6), (75, 3), (15, 15))]
    edge = [_case(rng, 1, 1), _case(rng, 60, 1), _case(rng, 30, 8, scale=1000.0)]
    return typical + edge


def outside_inputs():
    rng = np.random.default_rng(3)
    # A window longer than x (np.convolve swaps its arguments), and an empty window (NumPy raises).
    more = np.random.default_rng(4)  # error checks added 12 Nov; the first two cases are unchanged
    return [_case(rng, 5, 8), _case(rng, 10, 0),
            {"x": np.empty(0), "window": 1}, _case(more, 10, -2), {"x": more.normal(size=(3, 4)), "window": 2},
            {"x": np.array([1.0, np.inf, 2.0]), "window": 2}, {"x": np.array([np.nan, 1.0, 2.0]), "window": 2}]
