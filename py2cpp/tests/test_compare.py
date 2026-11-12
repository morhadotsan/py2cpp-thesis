"""compare(): exact integers, magnitude-adaptive float tolerance, clear failure reports."""

import numpy as np

from verify import compare

RTOL, FLOOR = 1e-9, 1e-12


def check(expected, actual):
    return compare(np.asarray(expected), np.asarray(actual), RTOL, FLOOR)


def test_identical_and_tiny_relative_error_pass():
    x = np.linspace(-5, 5, 11)
    assert check(x, x)["ok"]
    assert check(x, x * (1 + 1e-12))["ok"]


def test_relative_error_above_tolerance_fails_with_first_index():
    e = np.array([[1.0, 2.0], [3.0, 4.0]])
    a = e.copy()
    a[1, 0] *= 1 + 1e-6
    report = check(e, a)
    assert not report["ok"]
    assert report["n_bad"] == 1
    assert report["first_bad"]["index"] == [1, 0]
    assert report["max_rel_error"] > 1e-7


def test_tolerance_follows_size_of_the_result():
    # A tiny value inside a large-valued result is judged against the result's scale ...
    assert check([1e6, 1e-3], [1e6, 1e-3 + 1e-5])["ok"]
    # ... but on its own it is judged against its own size.
    assert not check([1e-3], [1e-3 + 1e-5])["ok"]


def test_floor_only_matters_when_everything_is_zero():
    assert check(np.zeros(3), np.full(3, 1e-13))["ok"]
    assert not check(np.zeros(3), np.full(3, 1e-9))["ok"]


def test_shape_and_kind_must_match():
    assert "shape" in check(np.zeros(3), np.zeros(4))["reason"]
    assert "kind" in check(np.zeros(3), np.zeros(3, dtype=np.int64))["reason"]


def test_integers_are_exact_and_width_may_differ():
    labels = np.array([0, 2, 1], dtype=np.int32)
    assert check(labels, labels.astype(np.int64))["ok"]
    assert not check(labels, np.array([0, 2, 2]))["ok"]


def test_nan_and_infinity():
    assert check([np.nan, np.inf, -np.inf], [np.nan, np.inf, -np.inf])["ok"]
    assert not check([np.inf], [-np.inf])["ok"]
    assert not check([1.0], [np.nan])["ok"]
    assert not check([np.nan], [1.0])["ok"]
