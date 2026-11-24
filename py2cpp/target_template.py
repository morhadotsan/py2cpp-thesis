"""py2cpp project file: tells the converter what to translate into C++ and how to test the result.

Replace the example computation below with your own and adapt the inputs. Each input is a dict of the
keyword arguments of run(); values can be NumPy arrays, numbers or lists of floats or integers.

    run(**inputs)           the computation to convert; returns one array or a tuple of arrays
    discovery_inputs()      many varied inputs (20-60), edge cases included: they show which code is needed
    test_inputs()           about 6 ordinary inputs; Claude sees their results when a test fails
    holdout_inputs()        6-8 different inputs, edge cases included; never shown to Claude (hidden tests)
    outside_inputs()        optional: invalid inputs that Python refuses, such as NaN or a wrong shape;
                            the C++ program must refuse them too (negative tests)

Your own modules in this folder can be imported as usual, e.g.  from my_module import my_function
"""

import numpy as np


def run(x):
    # Replace with a call to your own code, e.g.  return my_function(x)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x must be a non-empty 1-d array")
    return np.cumsum(x) / np.arange(1, x.size + 1)  # running mean


def discovery_inputs(edge_cases=True):
    rng = np.random.default_rng(0)
    cases = [{"x": rng.normal(size=n)} for n in (1, 2, 5, 10, 50, 100, 500, 1000) for _ in range(3)]
    if edge_cases:
        cases += [{"x": np.zeros(5)}, {"x": np.full(4, 1e6)}]
    return cases


def test_inputs():
    rng = np.random.default_rng(1)
    return [{"x": rng.normal(size=n)} for n in (3, 7, 20, 50, 100, 500)]


def holdout_inputs():
    rng = np.random.default_rng(2)
    return [{"x": rng.uniform(-5.0, 5.0, size=n)} for n in (4, 9, 30, 200, 1000)] + [{"x": np.zeros(6)}]


def outside_inputs():
    return [{"x": np.array([])}, {"x": np.ones((3, 3))}]
