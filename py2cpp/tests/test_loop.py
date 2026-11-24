"""Repair loop and holdout with scripted replies instead of Claude (no API calls)."""

import json
import shutil
from pathlib import Path

import pytest

import config
import discover
import experiment
import prune
import record
import translate
import verify

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
GOOD = (Path(__file__).parent / "cpp" / "own_numpy.cpp").read_text()
NO_MAX = GOOD.replace("std::exp(x[i] - m)", "std::exp(x[i])")  # overflows on large values (holdout edge case)


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "RUNS_DIR", runs)
        discover.discover("own_numpy")
        prune.prune("own_numpy", tokens=False)
        record.record("own_numpy")
    return runs


@pytest.fixture
def fake(cases, tmp_path, monkeypatch):
    """Copy the recorded cases and replace translate.ask with a script of replies."""
    runs = tmp_path / "runs"
    shutil.copytree(cases, runs)
    monkeypatch.setattr(config, "RUNS_DIR", runs)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    script, prompts = [], []

    def ask(messages, model=None, effort=None, label=""):
        prompts.append(messages[-1]["content"])
        text = script.pop(0)
        if isinstance(text, Exception):
            raise text
        return {"text": text, "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "served_by": "fake", "seconds": 0.0, "cost_usd": 0.0,
                "usage": {"input_tokens": 10, "output_tokens": 10, "cache_write_tokens": 0, "cache_read_tokens": 0}}

    monkeypatch.setattr(translate, "ask", ask)
    return script, prompts, tmp_path


def cpp(code):
    return f"Here it is.\n```cpp\n{code}\n```\n"


def test_compile_error_is_repaired(fake):
    script, prompts, tmp = fake
    script += [cpp("int main( {"), cpp(GOOD)]
    report = verify.translate_and_verify("own_numpy", "P")
    assert report["status"] == "accepted"
    assert [a["stage"] for a in report["attempts"]] == ["compile", "tests"]
    assert "did not compile" in prompts[1]
    assert (tmp / "results" / "own_numpy" / "accepted" / "prog.cpp").read_text().strip() == GOOD.strip()
    assert report["totals"]["first_attempt_ok"] is False and report["totals"]["holdout_ok"] is True
    assert report["totals"]["outside_wrong"] == 2  # an empty window and a 2-d x: NumPy raises, the program writes outputs


def test_missing_code_block_counts_as_an_attempt(fake):
    script, prompts, _ = fake
    script += ["I cannot see the code.", cpp(GOOD)]
    report = verify.translate_and_verify("own_numpy", "P")
    assert [a["stage"] for a in report["attempts"]] == ["response", "tests"]
    assert report["status"] == "accepted"


def test_same_code_twice_stops(fake):
    script, prompts, _ = fake
    wrong = GOOD.replace("v /= sum", "v /= (sum * 2)")
    script += [cpp(wrong), cpp(wrong)]
    report = verify.translate_and_verify("own_numpy", "P")
    assert report["status"] == "repeated_code"
    assert "test cases failed" in prompts[1] and "first difference" in prompts[1]


def test_repairs_are_limited(fake):
    script, _, _ = fake
    script += [cpp(f"int main() {{ return {i}; }}") for i in range(1, 4)]
    report = verify.translate_and_verify("own_numpy", "P", max_repairs=2)
    assert report["status"] == "repair_exhausted" and len(report["attempts"]) == 3


def test_holdout_failure_is_not_repaired(fake):
    script, prompts, tmp = fake
    script += [cpp(NO_MAX)]
    report = verify.translate_and_verify("own_numpy", "P")
    assert report["attempts"][0]["ok"]  # passes every test case
    assert report["status"] == "holdout_failed"
    assert len(prompts) == 1  # no repair after the holdout
    assert not (tmp / "results" / "own_numpy" / "accepted").exists()
    run_dir = config.RUNS_DIR / "own_numpy" / report["run"]
    assert json.loads((run_dir / "report.json").read_text())["holdout"]["passed"] < 6


def test_holdout_data_never_reaches_the_prompt(fake):
    script, prompts, _ = fake
    script += [cpp(GOOD.replace("v /= sum", "v /= (sum * 2)")), cpp(GOOD)]
    verify.translate_and_verify("own_numpy", "P")
    assert all("holdout" not in p for p in prompts)


def test_only_setting_p_is_exported(fake):
    script, _, tmp = fake
    script += [cpp(GOOD)]
    assert verify.translate_and_verify("own_numpy", "S")["status"] == "accepted"
    assert not (tmp / "results" / "own_numpy" / "accepted").exists()  # a baseline never replaces the P program


def test_batch_skips_finished_runs_and_stops_at_budget(fake):
    script, prompts, _ = fake
    script += [cpp(GOOD), translate.BudgetExceeded("cap reached")]
    assert experiment.run("t", ["P"], 2, ["own_numpy"]) is False  # trial 2 hit the budget
    script += [cpp(GOOD)]
    assert experiment.run("t", ["P"], 2, ["own_numpy"]) is True  # only trial 2 is run again
    assert len(prompts) == 3 and not script
    [row] = experiment.summary("t")
    assert (row["runs"], row["first_ok"], row["holdout_ok"], row["outside_wrong"]) == (2, 2, 2, 4)


def test_prompt_settings(cases, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", cases)
    s, w, p, p0 = (translate.build_prompt("own_numpy", x) for x in ("S", "W", "P", "P0"))
    assert "def softmax" in s and "_wrapreduction" not in s
    assert "_wrapreduction" in w and "_wrapreduction" in p
    assert "pruned: not executed" in p and "`window`: int64 (std::int64_t), scalar" in p
    # np.convolve's never-run branch `len(v) > len(a)` depends on data: kept in P, removed in P0.
    assert "'kept: not executed in discovery" in p and "'kept: not executed in discovery" not in p0
    assert "pruned: not executed (len(v) > len(a))" in p0


def test_budget_is_checked_before_calling(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(config, "BUDGET_USD", 0.0)
    with pytest.raises(translate.BudgetExceeded):
        translate.ask([{"role": "user", "content": "hello"}])


def test_connection_dropped_mid_stream_stops_the_batch_cleanly(fake):
    import httpx2
    script, prompts, _ = fake
    script += [httpx2.RemoteProtocolError("peer closed connection without sending complete message body")]
    assert experiment.run("t", ["P"], 1, ["own_numpy"]) is False
    script += [cpp(GOOD)]
    assert experiment.run("t", ["P"], 1, ["own_numpy"]) is True  # the interrupted run is done again
    assert experiment.summary("t")[0]["runs"] == 1


def test_bit_exact_counts_only_identical_outputs(monkeypatch, tmp_path):
    import numpy as np
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    value = np.array([0.1, 0.2, 0.3])
    for split, actual in (("test", value), ("holdout", np.nextafter(value, 1.0))):  # 1 ulp off: within tolerance
        case = tmp_path / "ex" / "cases" / split / "000"
        case.mkdir(parents=True)
        np.save(case / "out_0.npy", value)
        (tmp_path / "out" / split / "000").mkdir(parents=True)
        np.save(tmp_path / "out" / split / "000" / "out_0.npy", actual)
    assert verify.bit_exact("ex", tmp_path / "out") == {"exact": 1, "total": 2}


def test_ledger_line_without_newline_is_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    (tmp_path / translate.LEDGER).write_text('{"label": "by hand", "cost_usd": 0.25}')  # no final newline
    translate.record_spend({"label": "call", "cost_usd": 0.5})
    assert translate.spent() == 0.75


def test_extract_cpp():
    assert translate.extract_cpp("x\n```cpp\nint main(){}\n```") == "int main(){}\n"
    assert translate.extract_cpp("```cpp\na\n```\n```cpp\nb\n```") is None
    assert translate.extract_cpp("no code") is None


def test_speed_measures_a_program_and_compares_its_outputs(cases, monkeypatch, tmp_path):
    import speed
    monkeypatch.setattr(config, "RUNS_DIR", cases)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(speed, "REPEATS", 1)
    monkeypatch.setitem(speed.LARGE, "own_numpy", lambda t, rng: t._case(rng, 5_000, 10))
    accepted = tmp_path / "results" / "own_numpy" / "accepted"
    accepted.mkdir(parents=True)
    (accepted / "prog.cpp").write_text(GOOD)
    shutil.copy(config.CPP_DIR / "npy.hpp", accepted)
    (accepted / "build.sh").write_text("g++ -std=c++17 -O2 -I. prog.cpp -o prog\n")
    (accepted / "SOURCE_RUN").write_text("runs/own_numpy/hand-written\n")
    fast = tmp_path / "results" / "own_numpy" / "fast"  # setting F: built with -O3 and static OpenBLAS
    shutil.copytree(accepted, fast)
    (fast / "build.sh").write_text(f"g++ -std=c++17 -O3 -march=native -I. prog.cpp -o prog {config.OPENBLAS_LIB}\n")
    result = speed.measure("own_numpy", tmp_path / "work")
    assert result["large_shape"] == {"x": [5000]}
    for size in ("small", "large"):
        m = result[size]
        assert m["matches_python"] and m["cpp_s"] > 0 and m["python_one_s"] > 0
        assert m["fast_matches_python"] and m["cpp_fast_s"] > 0 and m["cpp_fast_threads_s"] > 0


def test_project_folder_is_converted_into_its_own_output_folder(tmp_path, monkeypatch):
    """A user's folder (here the starter target.py, importing a module from a subfolder) goes through every
    step; its data and the accepted program end up in <folder>/py2cpp-output, not in runs/ or results/."""
    project = tmp_path / "my project"
    (project / "mylib").mkdir(parents=True)
    (project / "mylib" / "stats.py").write_text(
        "import numpy as np\n\n\ndef running_mean(x):\n    x = np.asarray(x, dtype=float)\n"
        "    if x.ndim != 1 or x.size == 0:\n        raise ValueError('x must be a non-empty 1-d array')\n"
        "    return np.cumsum(x) / np.arange(1, x.size + 1)\n")
    template = (config.CPP_DIR / "target_template.py").read_text()
    start, end = template.index("def run(x):"), template.index("def discovery_inputs")
    (project / "target.py").write_text(template[:start].replace("import numpy as np", "import numpy as np\n\n"
                                       "from mylib.stats import running_mean") + "def run(x):\n    return "
                                       "running_mean(x)\n\n\n" + template[end:])
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(translate, "ask", lambda *a, **k: {
        "text": cpp((Path(__file__).parent / "cpp" / "template.cpp").read_text()), "content": [], "stop_reason":
        "end_turn", "served_by": "fake", "seconds": 0.0, "cost_usd": 0.0,
        "usage": {"input_tokens": 1, "output_tokens": 1, "cache_write_tokens": 0, "cache_read_tokens": 0}})
    example = str(project)

    found = discover.discover(example)
    assert [f["module"] for f in found["files"]][:2] == ["target", "mylib.stats"] and not found["errors"]
    result = prune.prune(example, tokens=False)
    assert "mylib.stats.running_mean" in result["kept_functions"]
    record.record(example)
    report = verify.translate_and_verify(example, "P")

    assert report["status"] == "accepted"
    assert report["holdout"]["outside"]["rejected"] == 2  # an empty and a 2-d x: refused like Python
    out = project / config.OUTPUT
    assert (out / "work" / "discovery.json").exists() and (out / "accepted" / "prog.cpp").exists()
    assert (out / "accepted" / "SOURCE_RUN").read_text().strip() == str(out / "work" / report["run"])
    assert not (tmp_path / "runs").exists() and not (tmp_path / "results").exists()
