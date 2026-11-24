"""Steps 5–6: compile the C++ program, run it on recorded cases, compare with Python,
send failures back to Claude, then test once on holdout cases.

Usage: python py2cpp/verify.py <example> [S|W|P|P0|F]
Writes runs/<example>/<timestamp>_<setting>/. An accepted run with setting P (the tool's own
setting) is also copied to results/<example>/accepted/; S, W and P0 are experiment baselines.
Setting F optimises the program in results/<example>/accepted/ (OpenBLAS, -O3 -march=native, threads);
the same cases check it, and an accepted F run is copied to results/<example>/fast/.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import config
import translate


def _kind(array):
    return {"f": "float", "i": "integer", "u": "integer", "b": "bool"}.get(array.dtype.kind, array.dtype.kind)


def compare(expected, actual, rtol=None, floor=None):
    """Compare one output with the Python result.

    Shape and dtype kind must match; integers and booleans must be equal. A float
    element passes when |actual - expected| <= rtol * (|expected| + scale) + floor,
    where scale = max |expected| over the whole output, so the tolerance follows the
    size of each value and of the result. NaN matches NaN; infinities must be equal.
    """
    rtol = config.RTOL if rtol is None else rtol
    floor = config.FLOOR if floor is None else floor
    expected, actual = np.asarray(expected), np.asarray(actual)
    report = {
        "ok": False,
        "expected": {"dtype": str(expected.dtype), "shape": list(expected.shape)},
        "actual": {"dtype": str(actual.dtype), "shape": list(actual.shape)},
    }
    if _kind(expected) != _kind(actual):
        report["reason"] = f"dtype kind differs: expected {_kind(expected)}, got {_kind(actual)}"
        return report
    if expected.shape != actual.shape:
        report["reason"] = f"shape differs: expected {list(expected.shape)}, got {list(actual.shape)}"
        return report

    if _kind(expected) == "float":
        e, a = expected.astype(np.float64), actual.astype(np.float64)
        finite = np.isfinite(e) & np.isfinite(a)
        scale = float(np.max(np.abs(e[np.isfinite(e)]), initial=0.0))
        with np.errstate(invalid="ignore", over="ignore"):
            diff = np.abs(a - e)
            close = diff <= rtol * (np.abs(e) + scale) + floor
        same = (np.isnan(e) & np.isnan(a)) | (e == a)
        bad = np.where(finite, ~close, ~same)  # NaN and infinities must match exactly
        report["max_abs_error"] = float(np.max(diff[finite], initial=0.0))
        nonzero = finite & (e != 0)
        report["max_rel_error"] = float(np.max(diff[nonzero] / np.abs(e[nonzero]), initial=0.0))
        report["scale"] = scale
    else:
        bad = expected != actual

    n_bad = int(np.count_nonzero(bad))
    report.update(ok=n_bad == 0, n_bad=n_bad, n_total=int(expected.size))
    if n_bad:
        index = np.unravel_index(int(np.argmax(bad)), bad.shape)  # first mismatch in C order
        report["reason"] = f"{n_bad} of {expected.size} values differ"
        report["first_bad"] = {
            "index": [int(i) for i in index],
            "expected": expected[index].item(),
            "actual": actual[index].item(),
        }
    return report


def compare_case(case_dir, out_dir, rtol=None, floor=None):
    """Compare every out_<i>.npy of a recorded case with the program's output folder."""
    reports = []
    for expected_path in sorted(Path(case_dir).glob("out_*.npy")):
        actual_path = Path(out_dir) / expected_path.name
        if not actual_path.exists():
            reports.append({"name": expected_path.stem, "ok": False, "reason": "output file missing"})
            continue
        try:
            actual = np.load(actual_path, allow_pickle=False)
        except ValueError as error:
            reports.append({"name": expected_path.stem, "ok": False, "reason": f"unreadable output: {error}"})
            continue
        report = compare(np.load(expected_path, allow_pickle=False), actual, rtol, floor)
        reports.append({"name": expected_path.stem, **report})
    return {"ok": all(r["ok"] for r in reports), "outputs": reports}


def compile_cpp(source, binary, sanitize=False, fast=False):
    """Compile one C++ file with npy.hpp on the include path. Returns (ok, compiler output).

    fast (setting F): -O3 -march=native and OpenBLAS, linked statically.
    """
    command = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{config.CPP_DIR}", str(source), "-o", str(binary)]
    if fast:
        command[2:3] = ["-O3", "-march=native", f"-I{config.OPENBLAS_INCLUDE}"]
        command += [config.OPENBLAS_LIB, "-lpthread"]
    if sanitize:
        command[3:3] = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                        "-fno-omit-frame-pointer"]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0, result.stdout + result.stderr


def run_program(binary, case_dir, out_dir, timeout=None):
    """Run `binary <case_dir> <out_dir>`. Returns (exit code or None on timeout, stderr)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0"}  # memory errors fail a run; leaks do not
    try:
        result = subprocess.run([str(binary), str(case_dir), str(out_dir)], capture_output=True, text=True,
                                timeout=timeout or config.RUN_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout or config.RUN_TIMEOUT_S} s"
    if result.returncode != 0:
        return result.returncode, f"exit code {result.returncode}\n{result.stderr[-4000:]}"
    return 0, result.stderr[-4000:]


# ------------------------------------------------------------- recorded cases

def case_dirs(example, split):
    folder = config.work_dir(example) / "cases" / split
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.exists() else []


def run_cases(binary, cases, out_root, rtol=None, floor=None):
    """Run and compare every case. Returns one result per case."""
    results = []
    for case in cases:
        name = f"{case.parent.name}/{case.name}"
        out_dir = Path(out_root) / name
        code, log = run_program(binary, case, out_dir)
        if code != 0:
            results.append({"case": name, "ok": False, "stage": "run", "reason": log, "outputs": []})
            continue
        report = compare_case(case, out_dir, rtol, floor)
        failed = [o for o in report["outputs"] if not o["ok"]]
        results.append({"case": name, "ok": report["ok"], "stage": "compare",
                        "reason": f"{failed[0]['name']}: {failed[0]['reason']}" if failed else None,
                        "outputs": report["outputs"]})
    return results


def _brief(results):
    """Case results without the per-output detail, for reports."""
    return [{"case": r["case"], "ok": r["ok"], "reason": (r["reason"] or "")[:300] or None,
             "max_rel_error": max((o.get("max_rel_error", 0.0) for o in r["outputs"]), default=None)}
            for r in results]


def _inputs_text(case):
    lines = []
    for path in sorted(case.glob("in_*.npy")):
        a = np.load(path, allow_pickle=False)
        name = path.stem[3:]
        if a.size <= 24:
            lines.append(f"  {name} = {np.array2string(a, precision=17, separator=', ')}  ({a.dtype}, shape {list(a.shape)})")
        else:
            lines.append(f"  {name}: {a.dtype}, shape {list(a.shape)}, min {a.min():.6g}, max {a.max():.6g}")
    return "\n".join(lines)


def feedback(stage, detail, cases_root=None):
    """Repair message for a failed attempt. Only test cases are ever described, never holdout cases."""
    end = "\n\nKeep the program interface unchanged and reply with the whole corrected program in one ```cpp block."
    if stage == "response":
        return "Your reply did not contain exactly one ```cpp code block." + end
    if stage == "truncated":
        return "Your reply was cut off before it ended. Write a shorter program." + end
    if stage == "compile":
        return f"The program did not compile:\n```\n{detail[:4000]}\n```" + end
    failing = [r for r in detail if not r["ok"]]
    parts = [f"{len(failing)} of {len(detail)} test cases failed. The first ones:"]
    for r in failing[:3]:
        parts.append(f"\nCase {r['case']}, inputs:\n{_inputs_text(Path(cases_root) / r['case'])}")
        if r["stage"] == "run":
            parts.append(f"The program failed:\n```\n{r['reason'][:1500]}\n```")
        for o in r["outputs"]:
            if o["ok"]:
                continue
            line = f"- {o['name']}: {o['reason']}"
            if "first_bad" in o:
                fb = o["first_bad"]
                line += f"; first difference at index {fb['index']}: expected {fb['expected']!r}, got {fb['actual']!r}"
            if "max_rel_error" in o:
                line += f"; max abs error {o['max_abs_error']:.3g}, max rel error {o['max_rel_error']:.3g}"
            parts.append(line)
    return "\n".join(parts) + end


# ------------------------------------------------------------ the main loop

def translate_and_verify(example, setting="P", max_repairs=None, rtol=None, floor=None,
                         model=None, effort=None, label="dev", on_attempt=None, trial=None):
    """Translate with Claude, repair on test failures, then run the holdout cases once."""
    max_repairs = config.MAX_REPAIRS if max_repairs is None else max_repairs
    rtol = config.RTOL if rtol is None else rtol
    floor = config.FLOOR if floor is None else floor
    while (run_dir := config.work_dir(example) / f"{time.strftime('%Y%m%d-%H%M%S')}_{setting}").exists():
        time.sleep(1)  # a run that stopped at once (e.g. budget) must not share a folder with the next
    run_dir.mkdir(parents=True)
    cases_root = config.work_dir(example) / "cases"
    prompt = translate.build_prompt(example, setting)
    (run_dir / "prompt.md").write_text(prompt)

    report = {
        "example": example, "setting": setting, "label": label, "trial": trial, "run": run_dir.name,
        "model": model or config.MODEL, "effort": effort or config.EFFORT,
        "rtol": rtol, "floor": floor, "max_repairs": max_repairs, "prompt_chars": len(prompt),
        "attempts": [], "status": None, "error": None, "holdout": None,
    }
    messages = [{"role": "user", "content": prompt}]
    previous_code, accepted_code = None, None

    for number in range(1, max_repairs + 2):
        attempt_dir = run_dir / f"attempt_{number}"
        attempt_dir.mkdir()
        try:
            reply = translate.ask(messages, model, effort, label=f"{example}/{run_dir.name}/attempt_{number}")
        except translate.BudgetExceeded as error:
            report.update(status="budget_exhausted", error=str(error))
            break
        except translate.NETWORK_ERRORS as error:
            report.update(status="provider_error", error=f"{type(error).__name__}: {error}")
            break
        (attempt_dir / "reply.md").write_text(reply["text"])
        attempt = {"number": number, "stop_reason": reply["stop_reason"], "served_by": reply["served_by"],
                   "usage": reply["usage"], "cost_usd": reply["cost_usd"], "seconds": reply["seconds"],
                   "ok": False, "tests": None}
        code = translate.extract_cpp(reply["text"])

        if reply["stop_reason"] == "refusal":
            attempt["stage"] = "refusal"
        elif reply["stop_reason"] == "max_tokens":
            attempt["stage"], detail = "truncated", None
        elif code is None:
            attempt["stage"], detail = "response", None
        elif code == previous_code:
            attempt["stage"] = "repeated"
        else:
            source = attempt_dir / "prog.cpp"
            source.write_text(code)
            compiled, log = compile_cpp(source, attempt_dir / "prog", sanitize=True, fast=setting == "F")
            (attempt_dir / "compile.log").write_text(log)
            if not compiled:
                attempt["stage"], detail = "compile", log
            else:
                results = run_cases(attempt_dir / "prog", case_dirs(example, "test"), attempt_dir / "out", rtol, floor)
                attempt.update(stage="tests", ok=all(r["ok"] for r in results), tests=_brief(results))
                detail = results
        report["attempts"].append(attempt)
        if on_attempt:
            on_attempt(attempt, attempt_dir)

        if attempt["ok"]:
            accepted_code = attempt_dir / "prog.cpp"
            break
        if attempt["stage"] in ("refusal", "repeated"):
            report["status"] = {"refusal": "refused", "repeated": "repeated_code"}[attempt["stage"]]
            break
        previous_code = code or previous_code
        message = feedback(attempt["stage"], detail, cases_root)
        (attempt_dir / "feedback.md").write_text(message)
        messages += [{"role": "assistant", "content": reply["content"]}, {"role": "user", "content": message}]

    if accepted_code:
        report["holdout"] = _holdout(example, run_dir, accepted_code, rtol, floor, fast=setting == "F")
        report["status"] = "accepted" if report["holdout"]["ok"] else report["holdout"]["status"]
        if report["status"] == "accepted" and setting in ("P", "F"):
            _export(example, run_dir, accepted_code, report)
    elif report["status"] is None:
        report["status"] = "repair_exhausted"

    attempts = report["attempts"]
    report["totals"] = {
        "attempts": len(attempts),
        "first_attempt_ok": bool(attempts) and attempts[0]["ok"],
        "tests_ok": accepted_code is not None,
        "holdout_ok": report["status"] == "accepted",
        "outside_wrong": (report["holdout"] or {}).get("outside", {}).get("wrong"),
        "cost_usd": round(sum(a["cost_usd"] for a in attempts), 4),
        "input_tokens": sum(a["usage"]["input_tokens"] + a["usage"]["cache_write_tokens"]
                            + a["usage"]["cache_read_tokens"] for a in attempts),
        "output_tokens": sum(a["usage"]["output_tokens"] for a in attempts),
        "seconds": round(sum(a["seconds"] for a in attempts), 1),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=1))
    (run_dir / "report.md").write_text(report_markdown(report))
    return report


def _holdout(example, run_dir, source, rtol, floor, fast=False):
    """Release build; run test and holdout cases once. No repair follows."""
    binary = run_dir / "prog_release"
    compiled, log = compile_cpp(source, binary, fast=fast)
    if not compiled:
        return {"ok": False, "status": "release_failed", "reason": log[-2000:], "results": []}
    tests = run_cases(binary, case_dirs(example, "test"), run_dir / "release_out", rtol, floor)
    holdout = run_cases(binary, case_dirs(example, "holdout"), run_dir / "release_out", rtol, floor)
    tests_ok, holdout_ok = all(r["ok"] for r in tests), all(r["ok"] for r in holdout)
    return {
        "ok": tests_ok and holdout_ok,
        "status": "accepted" if tests_ok and holdout_ok else ("holdout_failed" if tests_ok else "release_failed"),
        "release_tests_ok": tests_ok,
        "passed": sum(r["ok"] for r in holdout), "total": len(holdout),
        "results": _brief(holdout),
        "bit_exact": bit_exact(example, run_dir / "release_out"),
        "outside": outside_cases(binary, example, run_dir / "release_out", rtol, floor),
    }


def bit_exact(example, out_root):
    """Test and holdout cases whose release outputs equal Python's bit for bit.

    A stricter measure than the tolerance, reported next to it; it never decides acceptance.
    """
    cases = case_dirs(example, "test") + case_dirs(example, "holdout")
    same = sum(compare_case(c, Path(out_root) / c.parent.name / c.name, 0.0, 0.0)["ok"] for c in cases)
    return {"exact": same, "total": len(cases)}


OUTCOMES = ("correct", "rejected", "wrong", "crashed")
PASSED = ("correct", "rejected")  # a negative test is passed unless the program gives a wrong result or crashes


def outside_cases(binary, example, out_root, rtol=None, floor=None):
    """Run the negative tests (cases outside the supported range) once. They never affect acceptance.

    Each case is "correct" (same result as Python), "rejected" (exit code 1: fails loudly),
    "wrong" (outputs that differ, or outputs where Python raised: fails silently) or
    "crashed" (any other exit code or a timeout). The first two pass the test.
    """
    results = []
    for case in case_dirs(example, "outside"):
        name = f"outside/{case.name}"
        code, log = run_program(binary, case, Path(out_root) / name)
        python_raised = (case / "error.txt").exists()
        if code == 1:
            outcome = "rejected"
        elif code != 0:
            outcome = "crashed"
        elif python_raised:
            outcome = "wrong"
        else:
            outcome = "correct" if compare_case(case, Path(out_root) / name, rtol, floor)["ok"] else "wrong"
        results.append({"case": name, "python": "raised" if python_raised else "output", "outcome": outcome,
                        "stderr": log.strip()[:200] or None})
    return {"total": len(results), **{k: sum(r["outcome"] == k for r in results) for k in OUTCOMES},
            "results": results}


def build_script(fast=False):
    if fast:
        build = ("# Builds the fast program; needs a C++17 compiler and OpenBLAS (libopenblas-dev), which is\n"
                 "# linked statically, so the program itself still needs no library at run time.\n"
                 f"g++ -std=c++17 -O3 -march=native -I. -I{config.OPENBLAS_INCLUDE} prog.cpp -o prog "
                 f"{config.OPENBLAS_LIB} -lpthread\n")
    else:
        build = "# Builds the standalone program; needs only a C++17 compiler.\ng++ -std=c++17 -O2 -I. prog.cpp -o prog\n"
    return "#!/bin/sh\n" + build


def _export(example, run_dir, source, report):
    fast = report["setting"] == "F"
    out = config.results_dir(example) / ("fast" if fast else "accepted")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy(source, out / "prog.cpp")
    shutil.copy(config.CPP_DIR / "npy.hpp", out / "npy.hpp")
    (out / "build.sh").write_text(build_script(fast))
    (out / "build.sh").chmod(0o755)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_markdown(report))
    (out / "SOURCE_RUN").write_text(f"{run_dir.relative_to(config.ROOT) if run_dir.is_relative_to(config.ROOT) else run_dir}\n")


def report_markdown(r):
    lines = [
        f"# {r['example']}: {r['status']}", "",
        f"- Run: `{r['run']}` ({r['label']}{', trial ' + str(r['trial']) if r.get('trial') else ''})",
        f"- Prompt setting: {r['setting']} ({translate.SETTINGS[r['setting']]}), {r['prompt_chars']} characters",
        f"- Model: {r['model']}, effort {r['effort']}; tolerance rtol={r['rtol']}, floor={r['floor']}",
    ]
    if r["error"]:
        lines.append(f"- Error: {r['error']}")
    lines += ["", "## Attempts", "", "| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |",
              "|---|---|---|---|---|---|---|---|"]
    for a in r["attempts"]:
        tests = f"{sum(t['ok'] for t in a['tests'])}/{len(a['tests'])}" if a["tests"] else "-"
        u = a["usage"]
        lines.append(f"| {a['number']} | {a['stage']} | {'yes' if a['ok'] else 'no'} | {tests} | "
                     f"{u['input_tokens'] + u['cache_write_tokens'] + u['cache_read_tokens']} | {u['output_tokens']} | "
                     f"{a['cost_usd']:.4f} | {a['seconds']} |")
    if r["holdout"]:
        h = r["holdout"]
        lines += ["", f"## Holdout: {h.get('passed', 0)}/{h.get('total', 0)} passed "
                      f"(release build; tests {'pass' if h.get('release_tests_ok') else 'fail'})", ""]
        lines += [f"- {c['case']}: {'ok' if c['ok'] else 'FAILED: ' + (c['reason'] or '')}" for c in h["results"]]
        if h.get("bit_exact"):
            lines += ["", f"Bit-exact (test and holdout, no tolerance): {h['bit_exact']['exact']}/{h['bit_exact']['total']}"]
        o = h.get("outside")
        if o and o["total"]:
            lines += ["", f"## Negative tests (outside the supported range): {o['correct'] + o['rejected']}/{o['total']} "
                          f"passed ({o['correct']} correct, {o['rejected']} rejected, {o['wrong']} wrong, "
                          f"{o['crashed']} crashed)", ""]
            lines += [f"- {c['case']} (Python {c['python']}): {c['outcome']}, "
                      f"{'passed' if c['outcome'] in PASSED else 'FAILED'}" for c in o["results"]]
    if r.get("totals"):
        t = r["totals"]
        lines += ["", f"Total: {t['attempts']} attempts, ${t['cost_usd']:.4f}, {t['input_tokens']} input / "
                      f"{t['output_tokens']} output tokens, {t['seconds']} s of model time."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = translate_and_verify(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "P",
                                  on_attempt=lambda a, _: print(f"attempt {a['number']}: {a['stage']}, "
                                                                f"{'ok' if a['ok'] else 'failed'} (${a['cost_usd']:.4f})"))
    print(f"status: {result['status']}  total ${result['totals']['cost_usd']:.4f}  -> runs/{result['example']}/{result['run']}")
