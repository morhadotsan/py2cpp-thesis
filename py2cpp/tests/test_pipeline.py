"""Steps 1–3 and the comparison, end to end, with hand-written C++ instead of Claude."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import config
import discover
import prune
import record
import verify


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_own_numpy_with_hand_written_cpp(runs, tmp_path):
    discover.discover("own_numpy")
    result = prune.prune("own_numpy", tokens=False)
    assert "target.softmax" in result["kept_functions"]
    assert any(c["name"] == "numpy.exp" for c in result["compiled_functions"])

    spec = record.record("own_numpy")
    assert [(a["name"], a["dtype"], a["ndim"]) for a in spec["arguments"]] == [("x", "float64", 1), ("window", "int64", 0)]
    assert spec["cases"] == {"test": 6, "holdout": 6, "outside": 7}

    binary = tmp_path / "own_numpy"
    ok, log = verify.compile_cpp(Path(__file__).parent / "cpp" / "own_numpy.cpp", binary, sanitize=True)
    assert ok, log
    for case in verify.case_dirs("own_numpy", "test") + verify.case_dirs("own_numpy", "holdout"):
        out_dir = tmp_path / "out" / case.parent.name / case.name
        code, log = verify.run_program(binary, case, out_dir)
        assert code == 0, log
        report = verify.compare_case(case, out_dir)
        assert report["ok"], (case, report)

    # A slightly wrong result is caught.
    case = runs / "own_numpy" / "cases" / "test" / "000"
    wrong = np.load(case / "out_0.npy") * (1 + 1e-6)
    assert not verify.compare(np.load(case / "out_0.npy"), wrong)["ok"]

    # Outside the supported range: a window longer than x makes the program fail loudly (its vector
    # size underflows and throws); an empty window and a 2-d x, where NumPy raises, give outputs: silently
    # wrong; an empty x and a negative window crash it; NaN and infinity give NumPy's results.
    assert (runs / "own_numpy" / "cases" / "outside" / "001" / "error.txt").exists()
    release = tmp_path / "own_numpy_release"
    assert verify.compile_cpp(Path(__file__).parent / "cpp" / "own_numpy.cpp", release)[0]
    outside = verify.outside_cases(release, "own_numpy", tmp_path / "out")
    assert [r["outcome"] for r in outside["results"]] == ["rejected", "wrong", "crashed", "crashed", "wrong",
                                                          "correct", "correct"]
    assert (outside["rejected"], outside["wrong"], outside["crashed"]) == (1, 2, 2)


def test_kmeans_finds_cython_core_with_source(runs):
    discover.discover("kmeans_predict")
    result = prune.prune("kmeans_predict", tokens=False)
    compiled = {c["name"]: c for c in result["compiled_functions"]}
    assert compiled["sklearn.cluster._k_means_lloyd.lloyd_iter_chunked_dense"]["source"]
    assert "sklearn.cluster._kmeans._BaseKMeans.predict" in result["kept_functions"]
    sizes = result["sizes"]
    assert sizes["c_pruned"]["chars"] < sizes["b_whole_functions"]["chars"] < sizes["a_all_files"]["chars"]
    bundle = (runs / "kmeans_predict" / "bundle.txt").read_text()
    assert "lloyd_iter_chunked_dense" in bundle and "pruned: not executed (sp.issparse(X))" in bundle
    # Helpers cimported from other .pyx files are attached too, from the GitHub release tag.
    assert "cpdef void _relocate_empty_clusters_dense(" in bundle and "cdef void _gemm(" in bundle
    assert "github" in bundle and "_relocate_empty_clusters_sparse" not in bundle
    assert json.loads((runs / "kmeans_predict" / "prune.json").read_text())["exclude"] == config.EXCLUDE


def test_in_house_library_reaches_the_bundle_but_not_the_script_prompt(runs):
    import translate
    discover.discover("lab_normalise")
    prune.prune("lab_normalise", tokens=False)
    record.record("lab_normalise")
    assert "# ===== module labnorm" in (runs / "lab_normalise" / "bundle.txt").read_text()
    assert "log1p" in translate.build_prompt("lab_normalise", "P")
    assert "log1p" not in translate.build_prompt("lab_normalise", "S")  # memory alone cannot know labnorm
    assert all((case / "error.txt").exists() for case in verify.case_dirs("lab_normalise", "outside"))


def test_lazy_imports_do_not_count_as_executed(tmp_path):
    # A fresh process: elsewhere scikit-learn has already imported numpy.ma, which np.median imports lazily.
    code = ("import pathlib, sys, config, discover; config.RUNS_DIR = pathlib.Path(sys.argv[1]); "
            "print([f['module'] for f in discover.discover('lab_normalise')['files']])")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=config.CPP_DIR,
                            capture_output=True, text=True, check=True)
    assert "numpy.ma.extras" not in result.stdout and "numpy._core._internal" not in result.stdout


def test_two_projects_with_a_module_of_the_same_name_do_not_mix(tmp_path):
    """The web interface analyses many projects in one process: each must use its own helper.py, not the one
    imported for an earlier project (found in the live test of 24 Nov, where the bundle lost labnorm.py)."""
    import record
    target = "from helper import scale\n\n\ndef run(x):\n    return scale(x)\n\n\n" + "".join(
        f"def {name}():\n    return [{{'x': float(i)}} for i in range({n})]\n\n\n"
        for name, n in (("discovery_inputs", 20), ("test_inputs", 3), ("holdout_inputs", 3)))
    results = []
    for factor in (2, 3):
        folder = tmp_path / f"project{factor}"
        folder.mkdir()
        (folder / "helper.py").write_text(f"def scale(x):\n    return x * {factor}.0\n")
        (folder / "target.py").write_text(target)
        found = discover.discover(str(folder))
        assert [f["path"] for f in found["files"] if f["module"] == "helper"] == [str(folder / "helper.py")]
        record.record(str(folder))
        results.append(float(np.load(folder / "py2cpp-output/work/cases/test/001/out_0.npy")))
    assert results == [2.0, 3.0]
