"""Experiment E4: the accepted C++ programs against Python, on the same inputs. No API calls.

Usage: python py2cpp/speed.py [example ...]
Writes results/speed.json and prints a table. Run it on an otherwise idle machine.

Each input is timed REPEATS times after one discarded run; the median and the range are saved.
- C++: fresh process that loads the inputs, computes and saves the outputs. The release build of
  results/<example>/accepted/ (build.sh: g++ -O2, one thread), and -O3 -march=native for comparison.
- C++ fast (setting F, results/<example>/fast/ if present): OpenBLAS, -O3 -march=native, threads; timed
  with one thread (OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 1) and with all threads.
- Python cold: the same work in a fresh process, with imports, with one thread and default threads.
- Python warm: load, compute and save in a process that has already imported and run it once: the
  fair comparison of the work itself. "Compute" is run() alone, without file I/O.
All files are in RAM (/dev/shm): on a disk, the kernel stalls large writes unpredictably, which
changed one program's time from 1 s to almost 5 s. Real runs on a disk may therefore be slower.
Outputs on the large inputs are compared with Python's, which also tests the programs at sizes
they never saw during verification.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import config
import discover
import experiment
import verify

REPEATS = 5
TIMEOUT_S = 600
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

# Large inputs, built with each example's own generator. Fixed seed; the target files stay unchanged.
LARGE = {
    "own_numpy": lambda t, rng: t._case(rng, 1_000_000, 1_000),
    "standard_scaler": lambda t, rng: t._matrix(rng, 2_000_000, 20),
    "minmax_scaler": lambda t, rng: t._matrix(rng, 2_000_000, 20),
    "euclidean_distances": lambda t, rng: t._pair(rng, 5_000, 5_000, 20),
    "kmeans_predict": lambda t, rng: t._blobs(rng, 2_000_000, 20, 16),
    "silhouette_score": lambda t, rng: t._clusters(rng, 15_000, 10, 8),
    "kmeans_fit": lambda t, rng: t._blobs(rng, 1_000_000, 10, 16),
    "lab_normalise": lambda t, rng: t._matrix(rng, 1_000_000, 10),
}

# One Python process: argv = target.py, case folder, output folder, mode ("cold" or "warm"), repeats.
PYTHON = r"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
path, case, out, mode, repeats = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("target", path)
target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(target)

def cycle():
    args = {p.stem[3:]: np.load(p) for p in Path(case).glob("in_*.npy")}
    args = {k: v.item() if v.ndim == 0 else v for k, v in args.items()}
    start = time.perf_counter()
    result = target.run(**args)
    compute = time.perf_counter() - start
    for i, value in enumerate(result if isinstance(result, tuple) else (result,)):
        np.save(Path(out) / f"out_{i}.npy", np.array(value), allow_pickle=False)
    return compute

if mode == "warm":
    cycle()
    cycles, computes = [], []
    for _ in range(int(repeats)):
        start = time.perf_counter()
        computes.append(cycle())
        cycles.append(time.perf_counter() - start)
    print(json.dumps({"cycles": cycles, "computes": computes}))
else:
    cycle()
"""


def _timed(command, env):
    start = time.perf_counter()
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=TIMEOUT_S)
    if done.returncode != 0:
        raise RuntimeError(f"exit code {done.returncode}: {done.stderr[-300:]}")
    return time.perf_counter() - start, done.stdout


def _save(row, key, times):
    row[f"{key}_s"] = round(statistics.median(times), 4)
    row[f"{key}_range"] = [round(min(times), 4), round(max(times), 4)]


def _repeat(row, key, command, env):
    _timed(command, env)  # discarded: file caches and compiled Python files
    _save(row, key, [_timed(command, env)[0] for _ in range(REPEATS)])


def _python(example, case, out, mode, threads):
    env = {**os.environ, **(ONE_THREAD if threads == "one" else {})}
    path = config.EXAMPLES_DIR / example / "target.py"
    return [sys.executable, "-c", PYTHON, str(path), str(case), str(out), mode, str(REPEATS)], env


def _matches(out_py, out_cpp):
    match = [verify.compare(np.load(p), np.load(out_cpp / p.name)) for p in sorted(out_py.glob("out_*.npy"))]
    return all(m["ok"] for m in match), max((m.get("max_rel_error", 0.0) for m in match), default=0.0)


def measure_case(example, work, case, out):
    """All times for one input folder, and how the C++ outputs compare with Python's."""
    out_py = Path(out) / "py"
    out_py.mkdir(parents=True)
    row = {}
    programs = [("cpp", "prog", {}), ("cpp_native", "prog_native", {})]
    if (work / "fast" / "prog").exists():
        programs += [("cpp_fast", "fast/prog", ONE_THREAD), ("cpp_fast_threads", "fast/prog", {})]
    for key, program, env in programs:
        out_cpp = Path(out) / key
        out_cpp.mkdir()
        _repeat(row, key, [str(work / program), str(case), str(out_cpp)], env)
    for threads in ("one", "default"):
        command, env = _python(example, case, out_py, "cold", threads)
        _repeat(row, f"python_{threads}", command, env)
        command, env = _python(example, case, out_py, "warm", threads)
        times = json.loads(_timed(command, env)[1])
        _save(row, f"warm_{threads}", times["cycles"])
        _save(row, f"compute_{threads}", times["computes"])
    _timed(*_python(example, case, out_py, "cold", "one"))  # reference outputs: Python with one thread
    row["matches_python"], row["max_rel_error"] = _matches(out_py, Path(out) / "cpp")
    row["native_matches_python"], row["native_max_rel_error"] = _matches(out_py, Path(out) / "cpp_native")
    if "cpp_fast_s" in row:
        row["fast_matches_python"], row["fast_max_rel_error"] = _matches(out_py, Path(out) / "cpp_fast")
    return row


def measure(example, root):
    """Small recorded input and large generated input for one example."""
    work = Path(root) / example
    shutil.copytree(config.RESULTS_DIR / example / "accepted", work)
    subprocess.run(["sh", "build.sh"], cwd=work, check=True, capture_output=True)
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-I.", "prog.cpp", "-o", "prog_native"],
                   cwd=work, check=True, capture_output=True)
    fast = config.RESULTS_DIR / example / "fast"
    if fast.exists():
        shutil.copytree(fast, work / "fast")
        subprocess.run(["sh", "build.sh"], cwd=work / "fast", check=True, capture_output=True)
    target = discover.load_target(example)
    large = work / "large"
    large.mkdir()
    inputs = LARGE[example](target, np.random.default_rng(0))
    for name, value in inputs.items():
        np.save(large / f"in_{name}.npy", np.array(value, order="C"), allow_pickle=False)
    source = (work / "SOURCE_RUN").read_text().strip()
    return {
        "source_run": source,
        "fast_source_run": (fast / "SOURCE_RUN").read_text().strip() if fast.exists() else None,
        "large_shape": {k: list(np.shape(v)) for k, v in inputs.items() if np.ndim(v)},
        "small": measure_case(example, work, verify.case_dirs(example, "holdout")[0], work / "out_small"),
        "large": measure_case(example, work, large, work / "out_large"),
    }


def print_table(results):
    print(f"\n{'example':<22}{'input':<7}{'C++ -O2':>9}{'-O3 native':>12}{'Py cold':>9}{'Py warm':>9}{'warm/C++':>10}"
          f"{'Py default':>12}{'fast 1 thr':>11}{'fast all':>9}  matches Python (max rel. error)")
    for example, r in results.items():
        for size in ("small", "large"):
            m = r[size]
            print(f"{example:<22}{size:<7}{m['cpp_s']:>9.3f}{m['cpp_native_s']:>12.3f}{m['python_one_s']:>9.3f}"
                  f"{m['warm_one_s']:>9.3f}{m['warm_one_s'] / m['cpp_s']:>10.2f}{m['warm_default_s']:>12.3f}"
                  f"{m.get('cpp_fast_s', float('nan')):>11.3f}{m.get('cpp_fast_threads_s', float('nan')):>9.3f}  "
                  f"{m['matches_python']} ({m['max_rel_error']:.1e}), "
                  f"fast {m.get('fast_matches_python')} ({m.get('fast_max_rel_error', float('nan')):.1e})")


if __name__ == "__main__":
    results = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        for example in sys.argv[1:] or experiment.EXAMPLES:
            results[example] = measure(example, root)
            shutil.rmtree(Path(root) / example)  # large inputs and outputs: RAM is limited
            print(f"{example}: done", flush=True)
    (config.RESULTS_DIR / "speed.json").write_text(json.dumps(results, indent=1))
    print_table(results)
