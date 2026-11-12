"""npy.hpp: a hand-written C++ program reads and writes .npy files that NumPy can load."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import verify

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
SOURCE = Path(__file__).parent / "cpp" / "roundtrip.cpp"


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    path = tmp_path_factory.mktemp("bin") / "roundtrip"
    ok, log = verify.compile_cpp(SOURCE, path)
    assert ok, log
    return path


def _inputs(folder, a=None):
    folder.mkdir()
    np.save(folder / "in_a.npy", np.arange(6, dtype=np.float64).reshape(2, 3) / 7 if a is None else a)
    np.save(folder / "in_b.npy", np.array([-3, 0, 2**40], dtype=np.int64))
    np.save(folder / "in_c.npy", np.int32(-7))
    np.save(folder / "in_d.npy", np.float64(1.25))
    np.save(folder / "in_e.npy", np.zeros((0, 3)))
    return folder


def test_round_trip(binary, tmp_path):
    case = _inputs(tmp_path / "case")
    code, log = verify.run_program(binary, case, tmp_path / "out")
    assert code == 0, log
    out = [np.load(tmp_path / "out" / f"out_{i}.npy") for i in range(5)]
    np.testing.assert_array_equal(out[0], np.load(case / "in_a.npy") * 2)
    np.testing.assert_array_equal(out[1], [-2, 1, 2**40 + 1])
    assert out[2].shape == () and out[2].dtype == np.int32 and out[2] == -7
    assert out[3].shape == () and out[3] == 1.75
    assert out[4].shape == (0, 3)
    assert [o.dtype for o in out] == [np.float64, np.int64, np.int32, np.float64, np.float64]


def test_wrong_dtype_is_rejected(binary, tmp_path):
    case = _inputs(tmp_path / "case", a=np.arange(6).reshape(2, 3))  # int64 instead of float64
    code, log = verify.run_program(binary, case, tmp_path / "out")
    assert code != 0 and "expected '<f8'" in log


def test_fortran_order_is_rejected(binary, tmp_path):
    case = _inputs(tmp_path / "case", a=np.asfortranarray(np.ones((2, 3))))
    code, log = verify.run_program(binary, case, tmp_path / "out")
    assert code != 0 and "Fortran order" in log


def test_fast_build_links_openblas_statically(tmp_path):
    """Setting F: a CBLAS program compiles with -O3 -march=native and needs no OpenBLAS at run time."""
    source = tmp_path / "blas.cpp"
    source.write_text('#include <cblas.h>\n#include <cstdio>\nint main() { double a[3] = {1, 2, 3}, b[3] = {4, 5, 6};\n'
                      '  std::printf("%g", cblas_ddot(3, a, 1, b, 1)); }\n')
    assert verify.compile_cpp(source, tmp_path / "blas", fast=True)[0]
    assert subprocess.run([tmp_path / "blas"], capture_output=True, text=True).stdout == "32"
    assert "blas" not in subprocess.run(["ldd", tmp_path / "blas"], capture_output=True, text=True).stdout
