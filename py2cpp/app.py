"""Web UI: run and inspect every step of the pipeline.

Start it from the project root with:  .venv/bin/streamlit run py2cpp/app.py
"""

import difflib
import json

import pandas as pd
import streamlit as st

import config
import discover
import prune
import record
import translate
import verify

st.set_page_config(page_title="py2cpp", layout="wide")
EXAMPLES = sorted(p.name for p in config.EXAMPLES_DIR.iterdir() if (p / "target.py").exists())


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.title("py2cpp")
    st.caption("Python → standalone C++ with coverage-pruned ASTs, Claude and I/O tests")
    base = st.selectbox("Example", EXAMPLES)
    variant = st.radio("Discovery inputs", ["", *discover.VARIANTS],
                       format_func=lambda v: f"{v}: {discover.VARIANTS[v]}" if v else "all (with edge cases)")
    example = f"{base}@{variant}" if variant else base  # a variant keeps its own runs/ folder
    st.subheader("Translation")
    setting = st.radio("Prompt setting", list(translate.SETTINGS), index=2,
                       format_func=lambda s: f"{s}: {translate.SETTINGS[s]}")
    model = st.text_input("Model", config.MODEL)
    effort = st.selectbox("Effort", ["low", "medium", "high", "xhigh", "max"],
                          index=["low", "medium", "high", "xhigh", "max"].index(config.EFFORT))
    max_repairs = int(st.number_input("Max repairs", min_value=0, max_value=10, value=config.MAX_REPAIRS))
    rtol = float(st.text_input("rtol", f"{config.RTOL:g}"))
    floor = float(st.text_input("floor", f"{config.FLOOR:g}"))
    label = st.text_input("Run label", "dev")
    st.caption(f"Spent so far: ${translate.spent():.2f} of ${config.BUDGET_USD:.2f} budget")

run_root = config.RUNS_DIR / example
tab_discover, tab_prune, tab_translate, tab_results = st.tabs(
    ["1 · Discover", "2 · Prune & record", "3 · Translate & verify", "4 · Results"])

# ----------------------------------------------------------------- discover

with tab_discover:
    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"examples/{base}/target.py")
        st.code((config.EXAMPLES_DIR / base / "target.py").read_text(), language="python")
    with right:
        st.subheader("Step 1: coverage-only runs")
        st.write("Runs `run()` on every discovery input and records which lines execute. No outputs are saved.")
        if st.button("Run discovery", type="primary"):
            with st.spinner("Running under coverage…"):
                discover.discover(example)
        found = load(run_root / "discovery.json")
        if found:
            c = st.columns(4)
            c[0].metric("Runs", found["runs"])
            c[1].metric("Files", len(found["files"]))
            c[2].metric("Executed lines", sum(len(f["lines"]) for f in found["files"]))
            c[3].metric("Branch arcs", sum(f["arcs"] for f in found["files"]))
            if found["errors"]:
                st.warning(f"{len(found['errors'])} inputs raised: {found['errors'][:3]}")
            table([{"module": f["module"], "executed lines": len(f["lines"]), "arcs": f["arcs"]}
                   for f in found["files"]])
            st.caption(" · ".join(f"{k} {v}" for k, v in found["versions"].items()) + f" · {found['seconds']} s")

# -------------------------------------------------------------------- prune


@st.cache_data
def executed_functions(example, stamp):
    """Every executed function (nothing excluded); stamp invalidates the cache after a new discovery."""
    return prune.build(example, "pruned", exclude=[], attach_source=False)[1]


with tab_prune:
    discovery = run_root / "discovery.json"
    if not discovery.exists():
        st.info("Run discovery first.")
    else:
        left, right = st.columns([2, 3])
        with left:
            st.subheader("Step 2: choose the code to send")
            st.write("Unticked functions are left out of the bundle. Defaults come from `config.EXCLUDE`.")
            names = executed_functions(example, discovery.stat().st_mtime)
            chosen = st.data_editor(
                pd.DataFrame({"include": [not prune._excluded(n, config.EXCLUDE) for n in names], "function": names}),
                hide_index=True, width="stretch", height=420, disabled=["function"], key=f"functions_{example}")
            previous = load(run_root / "prune.json")
            overrides = {}
            if previous and previous["branches"]:
                st.write("Branches that never ran (from the last build). *check* (raises an error) and *data* branches "
                         "are kept; *config* branches and exception *handlers* become a check that fails loudly. "
                         "Tick or untick to override.")
                branches = pd.DataFrame(previous["branches"])
                branches.insert(0, "keep", branches["action"] == "keep")
                edited = st.data_editor(branches[["keep", "kind", "function", "condition", "lines", "id"]],
                                        hide_index=True, width="stretch", height=300, key=f"branches_{example}",
                                        disabled=["kind", "function", "condition", "lines", "id"])
                overrides = {row.id: "keep" if row.keep else "prune"
                             for row in edited.itertuples() if row.keep != (row.kind == "data")}
            attach_source = st.checkbox("Attach source of compiled functions (from GitHub)", config.ATTACH_SOURCE)
            if st.button("Build bundle and count tokens", type="primary"):
                with st.spinner("Pruning, downloading sources and counting tokens…"):
                    prune.prune(example, exclude=list(chosen.loc[~chosen["include"], "function"]),
                                attach_source=attach_source, overrides=overrides)
                st.rerun()
            st.subheader("Step 3: record inputs and outputs")
            if st.button("Record test and holdout cases"):
                with st.spinner("Running test and holdout inputs…"):
                    record.record(example)
            spec = load(run_root / "cases" / "spec.json")
            if spec:
                st.write(f"{spec['cases']['test']} test cases, {spec['cases']['holdout']} holdout cases, "
                         f"{spec['cases'].get('outside', 0)} outside cases")
                table([{"kind": kind[:-1], "name": e["name"], "dtype": e["dtype"], "ndim": e["ndim"],
                        "example shape": e["shapes"][0]} for kind in ("arguments", "outputs") for e in spec[kind]])
        with right:
            result = load(run_root / "prune.json")
            if result:
                sizes = result["sizes"]
                a_tokens = sizes["a_all_files"]["tokens"]
                rows = []
                for key, title in (("a_all_files", "(a) all touched files"), ("b_whole_functions", "(b) whole functions"),
                                   ("c0_strict", "(c0) strict pruning"), ("c_pruned", "(c) pruned, branches sorted")):
                    s = sizes.get(key)
                    if s is None:
                        continue
                    share = f"{100 * s['tokens'] / a_tokens:.1f} %" if s["tokens"] and a_tokens else "-"
                    rows.append({"size": title, "lines": s["lines"], "characters": s["chars"],
                                 "tokens": s["tokens"], "of (a)": share})
                table(rows)
                kinds = pd.Series([b["kind"] for b in result.get("branches", [])], dtype=str).value_counts().to_dict()
                st.caption(f"{len(result['kept_functions'])} functions kept, {len(result['excluded_functions'])} "
                           f"left out, {len(result['compiled_functions'])} compiled functions "
                           f"({sum(c['source'] for c in result['compiled_functions'])} with source) · never-run "
                           f"branches: {kinds.get('check', 0)} check, {kinds.get('handler', 0)} handler, "
                           f"{kinds.get('data', 0)} data, {kinds.get('config', 0)} config")
                with st.expander("Pruned bundle (c)", expanded=True):
                    st.code((run_root / "bundle.txt").read_text(), language="python", height=500)
                if (run_root / "bundle_strict.txt").exists():
                    with st.expander("Strict pruning (c0)"):
                        st.code((run_root / "bundle_strict.txt").read_text(), language="python", height=500)
                with st.expander("Whole functions (b)"):
                    st.code((run_root / "bundle_whole.txt").read_text(), language="python", height=500)

# ---------------------------------------------------------------- translate


def show_run(run_dir):
    report = load(run_dir / "report.json")
    if report is None:
        st.warning("This run has no report (it was interrupted).")
        return
    t = report["totals"]
    c = st.columns(5)
    c[0].metric("Status", report["status"])
    c[1].metric("Attempts", t["attempts"])
    c[2].metric("Holdout", f"{report['holdout']['passed']}/{report['holdout']['total']}"
                if report["holdout"] and "total" in report["holdout"] else "-")
    c[3].metric("Cost", f"${t['cost_usd']:.3f}")
    c[4].metric("Tokens in / out", f"{t['input_tokens']} / {t['output_tokens']}")
    if report["error"]:
        st.error(report["error"])
    previous = ""
    for a in report["attempts"]:
        folder = run_dir / f"attempt_{a['number']}"
        tests = f", tests {sum(x['ok'] for x in a['tests'])}/{len(a['tests'])}" if a["tests"] else ""
        with st.expander(f"Attempt {a['number']}: {a['stage']}{tests} — {'passed' if a['ok'] else 'failed'} "
                         f"(${a['cost_usd']:.4f}, {a['seconds']} s)", expanded=a is report["attempts"][-1]):
            code_path = folder / "prog.cpp"
            if code_path.exists():
                code = code_path.read_text()
                t_code, t_diff, t_compile, t_tests = st.tabs(["Code", "Diff to previous", "Compiler", "Tests"])
                t_code.code(code, language="cpp")
                diff = "".join(difflib.unified_diff(previous.splitlines(True), code.splitlines(True), "previous", "this"))
                t_diff.code(diff or "(first program)", language="diff")
                t_compile.code((folder / "compile.log").read_text() or "(no warnings)")
                with t_tests:
                    if a["tests"]:
                        table(a["tests"])
                previous = code
            else:
                st.markdown((folder / "reply.md").read_text())
            if (folder / "feedback.md").exists():
                st.markdown("**Feedback sent to Claude**")
                st.code((folder / "feedback.md").read_text(), language="markdown")
    if report["holdout"] and report["holdout"].get("results"):
        st.subheader("Holdout (release build, run once, never sent to Claude)")
        table(report["holdout"]["results"])
    outside = (report["holdout"] or {}).get("outside")
    if outside and outside["total"]:
        st.subheader("Outside the supported range (should be correct or rejected, never wrong)")
        table(outside["results"])


with tab_translate:
    if not (run_root / "cases" / "spec.json").exists() or not (run_root / "bundle.txt").exists():
        st.info("Build the bundle and record the cases first (tab 2).")
    else:
        st.subheader(f"Steps 4–6 with setting {setting} ({translate.SETTINGS[setting]})")
        with st.expander("Prompt that will be sent"):
            st.code(translate.build_prompt(example, setting), language="markdown", height=400)
        if st.button("Translate & verify", type="primary"):
            with st.status("Asking Claude…", expanded=True) as status:
                def progress(attempt, _folder):
                    st.write(f"Attempt {attempt['number']}: {attempt['stage']} — "
                             f"{'passed' if attempt['ok'] else 'failed'} (${attempt['cost_usd']:.4f})")
                result = verify.translate_and_verify(example, setting, max_repairs, rtol, floor,
                                                     model, effort, label, on_attempt=progress)
                status.update(label=f"Finished: {result['status']}",
                              state="complete" if result["status"] == "accepted" else "error")
        runs = sorted((p for p in run_root.iterdir() if p.is_dir() and p.name[:8].isdigit()), reverse=True)
        if runs:
            st.divider()
            chosen_run = st.selectbox("Run", runs, format_func=lambda p: p.name)
            show_run(chosen_run)
            accepted = config.RESULTS_DIR / example / "accepted"
            if accepted.exists():
                st.caption(f"Accepted program: results/{example}/accepted (from {(accepted / 'SOURCE_RUN').read_text().strip()})")
                cols = st.columns(3)
                for col, name in zip(cols, ("prog.cpp", "npy.hpp", "report.md")):
                    col.download_button(f"Download {name}", (accepted / name).read_bytes(), file_name=name)

# ------------------------------------------------------------------ results

with tab_results:
    st.subheader("All translation runs")
    rows = []
    for path in sorted(config.RUNS_DIR.glob("*/*/report.json")):
        r = json.loads(path.read_text())
        rows.append({"example": r["example"], "run": r["run"], "label": r["label"], "trial": r.get("trial"),
                     "setting": r["setting"],
                     "status": r["status"], "attempts": r["totals"]["attempts"],
                     "first attempt ok": r["totals"]["first_attempt_ok"], "tests ok": r["totals"]["tests_ok"],
                     "holdout ok": r["totals"]["holdout_ok"], "outside wrong": r["totals"].get("outside_wrong"),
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
    st.caption(f"Total API spend recorded in runs/spend.jsonl: ${translate.spent():.2f}")
