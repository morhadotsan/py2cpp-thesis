"""Web UI: convert the Python computation of a project folder into a standalone C++ program.

Start it from the project root with:  .venv/bin/streamlit run py2cpp/app.py
Page "Convert" leads through four steps; page "Experiments" shows the recorded runs of the thesis experiments.
"""

import ast
import difflib
import io
import json
import os
import queue
import shutil
import threading
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import discover
import prepare
import prune
import record
import translate
import verify

st.set_page_config(page_title="py2cpp", page_icon=":material/swap_horiz:", layout="centered")
SAMPLES = sorted(p.name for p in config.EXAMPLES_DIR.iterdir() if (p / "target.py").exists())
REQUIRED = ("run", "discovery_inputs", "test_inputs", "holdout_inputs")
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
STATUS = {
    "holdout_failed": "The program passed the tests but failed {failed} of {total} hidden tests, so it was not "
                      "accepted.",
    "release_failed": "The program passed the tests, but its final build failed to compile or to pass them.",
    "repair_exhausted": "No attempt passed all tests, even after the repairs.",
    "budget_exhausted": "Stopped before calling Claude: the next call could exceed the spending limit.",
    "provider_error": "The Claude API could not be reached or returned an error.",
    "refused": "Claude declined to write the program.",
    "repeated_code": "Claude returned the same program twice, so the repairs were stopped.",
}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(rows, **kwargs):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", **kwargs)


# ------------------------------------------------------------------ step 1: project

def sample_title(name):
    doc = ast.get_docstring(ast.parse((config.EXAMPLES_DIR / name / "target.py").read_text())) or ""
    first = doc.splitlines()[0].split(": ", 1)[-1].rstrip(".") if doc else ""
    return f"{name}: {first}" if first else name


def problems(folder):
    """What stops the conversion of a folder, in plain sentences (empty when it is ready)."""
    target = folder / "target.py"
    if not target.exists():
        return ["This folder has no target.py, the file that tells the converter what to translate and how to "
                "test it."]
    try:
        tree = ast.parse(target.read_text())
    except SyntaxError as error:
        return [f"target.py has a syntax error on line {error.lineno}: {error.msg}."]
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    return [f"target.py has no function {name}()." for name in REQUIRED if name not in names]


def pick_folder():
    st.session_state.setdefault("folder", str(Path.home()))
    st.text_input("Project folder", key="folder", help="The folder with your Python code and its target.py.")
    folder = Path(st.session_state.folder).expanduser()
    if not folder.is_dir():
        st.error("This folder does not exist.")
        return None
    with st.expander("Browse folders"):
        st.caption(f"In {folder}. A ✓ marks folders that already have a target.py.")
        if folder.parent != folder:
            st.button("⬆ Up one level", on_click=st.session_state.update, kwargs={"folder": str(folder.parent)})
        try:
            subfolders = sorted(p for p in folder.iterdir()
                                if p.is_dir() and not p.name.startswith((".", "__")) and p.name != config.OUTPUT)
        except PermissionError:
            subfolders = []
        cols = st.columns(3)
        for i, sub in enumerate(subfolders[:60]):
            cols[i % 3].button(sub.name + (" ✓" if (sub / "target.py").exists() else ""), key=f"sub_{sub}",
                               on_click=st.session_state.update, kwargs={"folder": str(sub)}, width="stretch")
    return folder.resolve()


def step_project():
    st.subheader("1 · Choose your project")
    kind = st.radio("Project", ["A sample project", "My own folder"], horizontal=True, label_visibility="collapsed")
    if kind == "A sample project":
        return st.selectbox("Sample project", SAMPLES, format_func=sample_title)
    folder = pick_folder()
    if folder is None:
        return None
    found = problems(folder)
    for problem in found:
        st.warning(problem)
    if found and not (folder / "target.py").exists():
        prepare_project(folder)
    if not found and st.session_state.get("drafted") == str(folder):
        st.success("Claude wrote target.py. Please read it before you analyse, above all the hidden tests "
                   "(holdout_inputs): they should be inputs that you trust.")
    return None if found else str(folder)


def prepare_project(folder):
    """Two ways to a target.py: a working starter file, or a draft that Claude writes from the user's code."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Start from an example**")
        st.caption("A small working target.py. Replace its computation and inputs with your own.")
        if st.button("Create a starter target.py"):
            shutil.copy(config.CPP_DIR / "target_template.py", folder / "target.py")
            st.rerun()
    with right:
        st.markdown("**Let Claude prepare it**")
        st.caption("Claude reads your code and writes target.py with the inputs and tests. It is run and checked "
                   "before it is saved, and usually costs less than \\$0.20.")
        files = sorted(p.name for p in folder.glob("*.py") if not p.name.startswith(("target", "_")))
        if not files:
            st.caption("There is no Python file in this folder.")
            return
        file = st.selectbox("Your Python file", files)
        try:
            names = prepare.functions(folder / file)
        except SyntaxError:
            names = []
        function = st.selectbox("Function to convert", names)
        key = f"prompt_{folder}/{file}/{function}"
        if key not in st.session_state:
            st.button("Draft target.py with Claude", disabled=not function, help="Shows the prompt first; nothing is "
                      "sent until you click Send to Claude.", on_click=reset_prompt, args=(key, folder, file, function))
            return
    show_prompt(key, folder, file, function)


def reset_prompt(key, folder, file, function):
    st.session_state[key] = prepare.build_prompt(folder, file, function)


def show_prompt(key, folder, file, function):
    """The prompt for the draft of target.py, which the user reads and may edit before anything is sent."""
    st.markdown("**The prompt for Claude**")
    st.caption("This is exactly what will be sent: the instructions, an example target.py and your file. You can "
               "edit it, for example to describe your inputs or to add what Claude should know about your code.")
    st.text_area("Prompt", key=key, height=420, label_visibility="collapsed")
    prompt = st.session_state[key]
    with st.expander("Also sent with it"):
        st.caption("The system instruction that goes with every call to Claude:")
        st.code(translate.SYSTEM, language=None, wrap_lines=True)
        st.caption(f"If a draft does not work, the problem goes back to Claude in one sentence, at most "
                   f"{prepare.MAX_REPAIRS} times, together with the draft. The prompt is saved in "
                   f"{config.OUTPUT}/work/prepare_prompt.txt.")
    has_key = api_key()
    left, right = st.columns(2)
    left.button("Reset to the original prompt", on_click=reset_prompt, args=(key, folder, file, function))
    if right.button("Send to Claude", type="primary", disabled=not (prompt.strip() and has_key),
                    help="Costs money, usually less than \\$0.20."):
        with st.status("Claude is preparing target.py…", expanded=True) as status:
            def show(attempt):
                more = "" if attempt["ok"] else f": {attempt['problem']} It goes back to Claude."
                verdict = "runs and passes the checks" if attempt["ok"] else "does not work"
                st.write(f"Draft {attempt['number']}: {verdict}{more}")
            try:
                result = background(lambda report: prepare.draft_target(folder, file, function, prompt=prompt,
                                                                          on_attempt=report), show)
            except Exception as error:
                status.update(label="Preparing failed", state="error")
                st.error(f"{type(error).__name__}: {error}")
                return
            if not result["ok"]:
                status.update(label="No working draft", state="error")
                st.error(f"The last draft is saved as target_draft.py: {result['problem']}")
                return
        st.session_state["drafted"] = str(folder)
        st.rerun()


# ------------------------------------------------------------------ step 2: analyse

def analysed(example):
    work = config.work_dir(example)
    return all((work / name).exists() for name in ("discovery.json", "prune.json", "bundle.txt", "cases/spec.json"))


def analyse(example):
    steps = [("Running your code on the discovery inputs", discover.discover),
             ("Keeping only the code that ran", prune.prune),
             ("Recording the tests", record.record)]
    with st.status("Analysing…", expanded=True) as status:
        for text, step in steps:
            st.write(f"{text}…")
            try:
                step(example)
            except Exception as error:  # the user's code can fail in any way; show it and stop
                status.update(label="The analysis failed", state="error")
                st.error(f"{text} failed: {type(error).__name__}: {error}")
                return False
        status.update(label="Analysis finished", state="complete", expanded=False)
    return True


@st.cache_data
def executed_functions(example, stamp):
    """Every executed function (nothing left out); stamp renews the cache after a new analysis."""
    return prune.build(example, "pruned", exclude=[], attach_source=False)[1]


def choose_code(example):
    """Advanced: which functions and never-run branches are sent to Claude."""
    work = config.work_dir(example)
    st.write("Unticked functions are left out of the code sent to Claude. Branches that never ran: *check* "
             "(raises an error) and *data* branches are kept, *config* branches and exception *handlers* are "
             "replaced by a check that fails loudly. Tick or untick to change this.")
    names = executed_functions(example, (work / "discovery.json").stat().st_mtime)
    chosen = st.data_editor(
        pd.DataFrame({"include": [not prune._excluded(n, config.EXCLUDE) for n in names], "function": names}),
        hide_index=True, width="stretch", height=300, disabled=["function"], key=f"functions_{example}")
    overrides = {}
    previous = load(work / "prune.json")
    if previous["branches"]:
        branches = pd.DataFrame(previous["branches"])
        branches.insert(0, "keep", branches["action"] == "keep")
        edited = st.data_editor(branches[["keep", "kind", "function", "condition", "lines", "id"]],
                                hide_index=True, width="stretch", height=250, key=f"branches_{example}",
                                disabled=["kind", "function", "condition", "lines", "id"])
        overrides = {row.id: "keep" if row.keep else "prune"
                     for row in edited.itertuples() if row.keep != (row.kind == "data")}
    attach = st.checkbox("Attach the source of compiled library functions (from GitHub)", config.ATTACH_SOURCE)
    if st.button("Rebuild the code sent to Claude"):
        with st.spinner("Pruning and downloading sources…"):
            prune.prune(example, exclude=list(chosen.loc[~chosen["include"], "function"]), attach_source=attach,
                        overrides=overrides)
        st.rerun()
    rows = []
    for key, title in (("a_all_files", "all files used"), ("b_whole_functions", "whole executed functions"),
                       ("c0_strict", "strict pruning"), ("c_pruned", "pruned, sent to Claude")):
        s = previous["sizes"].get(key)
        if s:
            rows.append({"code": title, "lines": s["lines"], "characters": s["chars"], "tokens": s["tokens"]})
    table(rows)
    st.code((work / "bundle.txt").read_text(), language="python", height=400)


def step_analyse(example):
    st.subheader("2 · Analyse the code")
    st.write("Runs your code on the inputs in target.py to find which parts of it, and of NumPy, SciPy and "
             "scikit-learn, it really uses, and records the tests. This step is free.")
    work = config.work_dir(example)
    done = analysed(example)
    target = config.project_dir(example) / "target.py"
    if done and target.stat().st_mtime > (work / "cases" / "spec.json").stat().st_mtime:
        st.info("target.py has changed since the last analysis. Analyse again to use the new version.")
    if st.button("Analyse again" if done else "Analyse", type="secondary" if done else "primary",
                 key=f"analyse_{example}"):
        if analyse(example):
            st.rerun()
        done = analysed(example)
    if not done:
        return False

    found, result = load(work / "discovery.json"), load(work / "prune.json")
    spec = load(work / "cases" / "spec.json")
    a, c = result["sizes"]["a_all_files"], result["sizes"]["c_pruned"]
    unit = "tokens" if a["tokens"] and c["tokens"] else "chars"
    cols = st.columns(3)
    cols[0].metric("Files your code used", len(found["files"]))
    cols[1].metric(f"Code sent to Claude ({'tokens' if unit == 'tokens' else 'characters'})", f"{c[unit]:,}")
    cols[2].metric("Smaller than those files by", f"{1 - c[unit] / a[unit]:.0%}")
    n = spec["cases"]
    st.write(f"Recorded **{n['test']} tests**, **{n['holdout']} hidden tests** (never shown to Claude) and "
             f"**{n.get('outside', 0)} negative tests** (invalid inputs that must be refused).")
    if found["errors"]:
        st.warning(f"{len(found['errors'])} of the {found['runs']} discovery inputs raised an error (the code they "
                   f"ran is still included). The first: {found['errors'][0]}")
    with st.expander("Inputs and outputs of run()"):
        table([{"": kind[:-1], "name": e["name"], "type": e["dtype"], "dimensions": e["ndim"],
                "example shape": str(e["shapes"][0])} for kind in ("arguments", "outputs") for e in spec[kind]])
    with st.expander("Advanced: choose the code sent to Claude"):
        choose_code(example)
    return True


# ------------------------------------------------------------------ step 3: convert

def api_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True
    key = st.text_input("Claude API key", type="password",
                        help="Needed for the conversion and kept only while the app runs. To skip this, put "
                             "ANTHROPIC_API_KEY=... into a file .env in the tool's folder.")
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key.strip()
    return bool(key)


def options(example):
    with st.expander("Advanced settings"):
        settings = [s for s in translate.SETTINGS if s != "F"]
        setting = st.radio("Code given to Claude", settings, index=settings.index("P"),
                           format_func=lambda s: f"{s}: {translate.SETTINGS[s]}")
        left, right = st.columns(2)
        model = left.text_input("Model", config.MODEL)
        effort = right.selectbox("Effort", EFFORTS, index=EFFORTS.index(config.EFFORT))
        max_repairs = int(left.number_input("Repairs at most", 0, 10, config.MAX_REPAIRS))
        label = right.text_input("Run label", "dev")
        rtol = left.text_input("Relative tolerance r", f"{config.RTOL:g}")
        floor = right.text_input("Floor f", f"{config.FLOOR:g}")
        if st.toggle("Show the prompt"):
            st.code(translate.build_prompt(example, setting), language="markdown", height=300)
    try:
        rtol, floor = float(rtol), float(floor)
    except ValueError:
        st.error("The tolerance and the floor must be numbers.")
        return None
    return {"setting": setting, "model": model, "effort": effort, "max_repairs": max_repairs, "label": label,
            "rtol": rtol, "floor": floor}


def attempt_text(a):
    if a["stage"] == "tests":
        passed = sum(t["ok"] for t in a["tests"])
        return f"passed all {passed} tests" if a["ok"] else f"passed {passed} of {len(a['tests'])} tests"
    return {"compile": "did not compile", "truncated": "the reply was cut off", "response": "the reply had no program",
            "refusal": "Claude declined", "repeated": "the same program as before"}.get(a["stage"], a["stage"])


def background(work, show):
    """Run work(report) in its own thread and show() each item it reports. Streamlit stops a page's script when its
    browser tab closes; the thread does not stop, so work whose API calls are already paid for still finishes and
    saves its results. Returns the result of work, or raises its error."""
    items, outcome = queue.Queue(), {}

    def run():
        try:
            outcome["result"] = work(items.put)
        except Exception as error:
            outcome["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive() or not items.empty():
        try:
            show(items.get(timeout=0.5))
        except queue.Empty:
            continue
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def convert(example, setting, **opts):
    with st.status("Converting… this usually takes one to three minutes", expanded=True) as status:
        def show(attempt):
            more = "" if attempt["ok"] else "; the errors go back to Claude"
            st.write(f"Attempt {attempt['number']}: {attempt_text(attempt)}{more}")
        try:
            report = background(lambda report: verify.translate_and_verify(
                example, setting, on_attempt=lambda a, _: report(a), **opts), show)
        except Exception as error:
            status.update(label="The conversion failed", state="error")
            st.error(f"{type(error).__name__}: {error}")
            return
        ok = report["status"] == "accepted"
        status.update(label="Finished" if ok else "Finished without an accepted program",
                      state="complete" if ok else "error", expanded=False)


def step_convert(example):
    st.subheader("3 · Convert to C++")
    st.write("Claude writes a C++ program from the analysed code. The tool compiles it and runs the tests. When a "
             "test fails, the differences go back to Claude for a repair. A program that passes is finally checked "
             "once on the hidden and the negative tests.")
    has_key = api_key()
    opts = options(example)
    st.caption(f"A conversion usually costs between \\$0.05 and \\$0.60 on the Claude API. Spent so far: "
               f"\\${translate.spent():.2f} of the \\${config.BUDGET_USD:.0f} limit.")
    if st.button("Convert to C++", type="primary", disabled=not has_key or opts is None, key=f"convert_{example}"):
        convert(example, **opts)


# ------------------------------------------------------------------ step 4: result

def run_title(run_dir):
    r, n = load(run_dir / "report.json"), run_dir.name
    return f"{n[:4]}-{n[4:6]}-{n[6:8]} {n[9:11]}:{n[11:13]} · {r['status']} · setting {r['setting']} · {r['label']}"


def verdict(r):
    h = r["holdout"] or {}
    o = h.get("outside") or {}
    if r["status"] == "accepted":
        tests = len(r["attempts"][-1]["tests"])
        negative = f" and {o['correct'] + o['rejected']} of {o['total']} negative tests" if o.get("total") else ""
        st.success(f"**The C++ program works.** It passed all {tests} tests, all {h['total']} hidden "
                   f"tests{negative}.", icon=":material/check_circle:")
        if o.get("wrong") or o.get("crashed"):
            st.warning(f"{o['wrong'] + o['crashed']} negative tests failed: the program gave a wrong result or "
                       "crashed on an invalid input. See the details below.")
    else:
        text = STATUS.get(r["status"], r["status"]).format(failed=h.get("total", 0) - h.get("passed", 0),
                                                            total=h.get("total", 0))
        st.error(f"**No accepted program.** {text}", icon=":material/error:")
        if r["error"]:
            st.caption(r["error"])
    t = r["totals"]
    st.caption(f"{t['attempts']} attempt{'s' * (t['attempts'] != 1)} · \\${t['cost_usd']:.2f} · "
               f"{t['seconds']:.0f} s of model time · setting {r['setting']}")


def program_zip(run_dir, report):
    prog = run_dir / f"attempt_{len(report['attempts'])}" / "prog.cpp"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(prog, "prog.cpp")
        z.write(config.CPP_DIR / "npy.hpp", "npy.hpp")
        z.writestr("build.sh", verify.build_script(report["setting"] == "F"))
        z.writestr("report.md", verify.report_markdown(report))
    return prog, data.getvalue()


def deliver(example, run_dir, report):
    fast = report["setting"] == "F"
    prog, data = program_zip(run_dir, report)
    name = config.display_name(example) + ("-fast" if fast else "")
    st.download_button("Download the C++ program (.zip)", data, file_name=f"{name}-cpp.zip", type="primary",
                       icon=":material/download:")
    saved = config.results_dir(example) / ("fast" if fast else "accepted")
    is_saved = (saved / "SOURCE_RUN").exists() and run_dir.name in (saved / "SOURCE_RUN").read_text()
    spec = load(config.work_dir(example) / "cases" / "spec.json")
    inputs = ", ".join(f"in_{a['name']}.npy" for a in spec["arguments"])
    outputs = ", ".join(f"out_{i}.npy" for i in range(len(spec["outputs"])))
    st.markdown("**How to use it.** Build the program once, then run it on a folder of NumPy files:")
    st.code("sh build.sh\n./prog <input folder> <output folder>", language="bash")
    st.caption(f"The input folder holds {inputs}; the program writes {outputs}. For an input it does not support, "
               f"it prints an error message and exits with code 1."
               + (f" The program is also saved in {saved.relative_to(config.ROOT) if saved.is_relative_to(config.ROOT) else saved}."
                  if is_saved else ""))
    with st.expander("Show the C++ code"):
        st.code(prog.read_text(), language="cpp")
    if report["setting"] == "P" and is_saved:
        st.markdown("**Optional: a faster version.** Claude rewrites the accepted program with OpenBLAS, threads and "
                    "vector instructions, and the same tests check it again. It still runs without Python.")
        has_blas = Path(config.OPENBLAS_LIB).exists()
        if st.button("Make a faster version", disabled=not (has_blas and os.environ.get("ANTHROPIC_API_KEY")),
                     key=f"fast_{run_dir}"):
            convert(example, "F")
            st.rerun()
        if not has_blas:
            st.caption("Needs OpenBLAS: sudo apt install libopenblas-dev")


def details(run_dir, report):
    previous = ""
    for a in report["attempts"]:
        folder = run_dir / f"attempt_{a['number']}"
        with st.expander(f"Attempt {a['number']}: {attempt_text(a)} (\\${a['cost_usd']:.3f}, {a['seconds']} s)"):
            code_path = folder / "prog.cpp"
            if code_path.exists():
                code = code_path.read_text()
                t_code, t_diff, t_compile, t_tests = st.tabs(["Code", "Changes", "Compiler", "Tests"])
                t_code.code(code, language="cpp")
                diff = "".join(difflib.unified_diff(previous.splitlines(True), code.splitlines(True), "previous", "this"))
                t_diff.code(diff or "(first program)", language="diff")
                t_compile.code((folder / "compile.log").read_text() or "(no warnings)")
                with t_tests:
                    if a["tests"]:
                        table([{"test": t["case"], "passed": t["ok"], "reason": t["reason"]} for t in a["tests"]])
                previous = code
            else:
                st.markdown((folder / "reply.md").read_text())
            if (folder / "feedback.md").exists():
                st.markdown("**Sent back to Claude**")
                st.code((folder / "feedback.md").read_text(), language="markdown")
    h = report["holdout"] or {}
    if h.get("results"):
        st.markdown("**Hidden tests** (run once at the end, never shown to Claude)")
        table([{"test": c["case"], "passed": c["ok"], "reason": c["reason"], "largest relative error": c.get("max_rel_error")}
               for c in h["results"]])
    if (h.get("outside") or {}).get("total"):
        st.markdown("**Negative tests** (invalid inputs; passed when the program refuses them as Python does, or "
                    "gives Python's result)")
        table([{"test": c["case"], "passed": c["outcome"] in verify.PASSED, "Python": c["python"],
                "outcome": c["outcome"], "message": c["stderr"]} for c in h["outside"]["results"]])


def step_result(example):
    work = config.work_dir(example)
    runs = sorted((p for p in work.iterdir() if p.is_dir() and p.name[:8].isdigit() and (p / "report.json").exists()),
                  reverse=True)
    if not runs:
        return
    st.subheader("4 · Result")
    run_dir = st.selectbox("Conversion", runs, format_func=run_title) if len(runs) > 1 else runs[0]
    report = load(run_dir / "report.json")
    verdict(report)
    if report["status"] == "accepted":
        deliver(example, run_dir, report)
    if st.toggle("Show the details of every attempt", key=f"details_{run_dir}"):
        details(run_dir, report)


def convert_page():
    st.title("Python → C++")
    st.write("Converts a numerical Python computation that uses NumPy, SciPy or scikit-learn into a single C++ "
             "program that runs without Python, and checks it against the results of the Python code.")
    example = step_project()
    if example is None:
        return
    with st.expander("Show target.py", expanded=st.session_state.get("drafted") == example):
        st.code((config.project_dir(example) / "target.py").read_text(), language="python")
    st.divider()
    if not step_analyse(example):
        return
    st.divider()
    step_convert(example)
    st.divider()
    step_result(example)


# ------------------------------------------------------------------ experiments

def experiments_page():
    st.title("Experiments")
    st.write("Every recorded conversion of the sample projects, as used in the thesis.")
    rows = []
    for path in sorted(config.RUNS_DIR.glob("*/*/report.json")):
        r = json.loads(path.read_text())
        rows.append({"example": r["example"], "run": r["run"], "label": r["label"], "trial": r.get("trial"),
                     "setting": r["setting"],
                     "status": r["status"], "attempts": r["totals"]["attempts"],
                     "first attempt ok": r["totals"]["first_attempt_ok"], "tests ok": r["totals"]["tests_ok"],
                     "holdout ok": r["totals"]["holdout_ok"], "negative tests wrong": r["totals"].get("outside_wrong"),
                     "bit-exact": "{exact}/{total}".format(**(r["holdout"] or {}).get("bit_exact") or
                                                           {"exact": "-", "total": "-"}),
                     "cost $": r["totals"]["cost_usd"],
                     "input tokens": r["totals"]["input_tokens"], "output tokens": r["totals"]["output_tokens"]})
    if rows:
        runs_df = pd.DataFrame(rows)
        labels = st.multiselect("Labels", sorted(runs_df["label"].unique()), default=sorted(runs_df["label"].unique()))
        runs_df = runs_df[runs_df["label"].isin(labels)]
        table(runs_df)
        by_setting = runs_df.groupby("setting")[["first attempt ok", "tests ok", "holdout ok"]].mean()
        st.write("Share of runs that passed, by prompt setting")
        st.bar_chart(by_setting, stack=False)
    else:
        st.info("No translation runs yet.")

    st.subheader("Prompt size by example (experiment E1)")
    sizes = []
    for path in sorted(config.RUNS_DIR.glob("*/prune.json")):
        result = load(path)
        s = result["sizes"]
        kinds = pd.Series([b["kind"] for b in result.get("branches", [])], dtype=str).value_counts().to_dict()
        sizes.append({"example": path.parent.name, "(a) all files": s["a_all_files"]["tokens"],
                      "(b) whole functions": s["b_whole_functions"]["tokens"],
                      "(c0) strict": s.get("c0_strict", {}).get("tokens"), "(c) pruned": s["c_pruned"]["tokens"],
                      "error handling kept": kinds.get("check", 0) + kinds.get("handler", 0),
                      "data branches kept": kinds.get("data", 0), "config removed": kinds.get("config", 0)})
    if sizes:
        table(sizes)
    st.caption(f"Total API spend recorded in runs/spend.jsonl: \\${translate.spent():.2f}")

    st.subheader("One recorded run")
    names = sorted(p.parent.parent.name for p in config.RUNS_DIR.glob("*/*/report.json"))
    if names:
        names = sorted(set(names))
        name = st.selectbox("Example (@one and @typical: fewer discovery inputs, experiment E5)", names,
                            index=names.index("kmeans_fit") if "kmeans_fit" in names else 0)
        runs = sorted((p.parent for p in (config.RUNS_DIR / name).glob("*/report.json")), reverse=True)
        run_dir = st.selectbox("Run", runs, format_func=lambda p: f"{p.name} · {load(p / 'report.json')['status']} · "
                                                                  f"{load(p / 'report.json')['label']}")
        report = load(run_dir / "report.json")
        verdict(report)
        details(run_dir, report)


st.navigation([st.Page(convert_page, title="Convert", icon=":material/swap_horiz:", default=True),
               st.Page(experiments_page, title="Experiments", icon=":material/bar_chart:")]).run()
