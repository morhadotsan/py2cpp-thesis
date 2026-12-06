# py2cpp

Converts a Python numerical computation, including the library code it uses, into one standalone C++ program. The C++ needs no Python, NumPy or scikit-learn at run time.

1. **Discover:** run the Python on many inputs under coverage to see which code, inside the libraries too, actually runs.
2. **Prune:** cut the ASTs down to that code. Branches that never ran are sorted by their condition: data branches and error checks are kept; config branches and exception handlers become checks that fail loudly. Error handling is never removed. The source of compiled functions (Cython, C) comes from GitHub at the installed release.
3. **Record:** save exact inputs and outputs as `.npy` files: test cases, holdout cases and negative tests (cases outside the supported range, which the C++ must refuse like Python or get right, never get wrong).
4. **Translate:** Claude writes the C++ from the pruned code.
5. **Verify:** compile, run on the test cases, compare with Python using a tolerance that adapts to the size of the results. Failures go back to Claude, at most 3 times.
6. **Holdout:** run once on inputs Claude never saw, then save the accepted program with a report.

Passing these tests is evidence of correctness for inputs like the tested ones. It is not a proof.

This is the tool of a bachelor thesis. `PLAN.md` holds the design, the results (§7) and the problems solved (§13).

## Requirements

Linux, Python 3.12, g++ with C++17, and internet access for the first bundle build and for Claude. The optional fast setting F also needs OpenBLAS (`sudo apt install libopenblas-dev`); it is linked statically, so the fast programs still run without it. An Anthropic API key is needed for translation and for token counts. Tested on Ubuntu 24.04 with g++ 13.3.

## Install

From the project root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r py2cpp/requirements.txt
```

To use Claude, put the key in a file `.env` in the project root:

```
ANTHROPIC_API_KEY=...
```

Without a key, steps 1–3, the tests and the UI still work, and code sizes are shown in characters instead of tokens. The UI can also take the key for one session.

## Run

Web UI:

```bash
.venv/bin/streamlit run py2cpp/app.py
```

The page **Convert** leads through four steps: choose a sample project or your own folder, *Analyse* (free), *Convert to C++* (costs money), and the result with a download of the program and how to build and run it. Technical choices (prompt setting, model, tolerance, the code sent to Claude) are in closed *Advanced* sections. The page **Experiments** shows every recorded run of the thesis experiments.

Command line, from the project root (a sample's name or the absolute path of your folder):

```bash
.venv/bin/python py2cpp/discover.py kmeans_fit       # step 1
.venv/bin/python py2cpp/prune.py kmeans_fit          # step 2, prints the token counts (free)
.venv/bin/python py2cpp/record.py kmeans_fit         # step 3
.venv/bin/python py2cpp/verify.py kmeans_fit P       # steps 4-6, costs money; settings S, W, P or P0
.venv/bin/python py2cpp/verify.py kmeans_fit F       # optional: make the accepted program fast (OpenBLAS), costs money
cd py2cpp && ../.venv/bin/python -m pytest -q        # tests, no paid API calls (about 1 minute)
```

**Calls to Claude cost money:** `verify.py`, `experiment.py` with settings, `prepare.py`, and the UI's *Send to Claude* (drafting target.py), *Convert to C++* and *Make a faster version* buttons. Every call is logged in `runs/spend.jsonl`, and a call is refused when it could take the total over `BUDGET_USD` in `py2cpp/config.py` ($75).

## Examples

Each folder in `examples/` has a `target.py`:

| Example | What it translates |
|---|---|
| `own_numpy` | Own softmax and moving average |
| `standard_scaler`, `minmax_scaler` | scikit-learn scalers |
| `euclidean_distances` | scikit-learn pairwise distances |
| `kmeans_predict` | `KMeans.predict` with supplied centres (Cython core) |
| `silhouette_score` | scikit-learn clustering metric |
| `kmeans_fit` | `KMeans.fit` with supplied initial centres (Cython core), the hardest |
| `lab_normalise` | An unpublished in-house module, the control case Claude can't know from memory |

Add `@one` or `@typical` to a sample's name (`kmeans_fit@one`) to run discovery on a single input or without the edge cases. Each variant keeps its own folder.

## Your own project

Any folder with a `target.py` can be converted: in the UI choose *My own folder*, or pass its absolute path to the commands above. `target.py` defines `run(...)`, `discovery_inputs(edge_cases=True)`, `test_inputs()`, `holdout_inputs()` and optionally `outside_inputs()` (the negative tests), and may import your own modules from the folder. If the folder has none, the UI offers two ways to create it: a small working starter (`py2cpp/target_template.py`) whose docstring explains each function, or a draft that Claude writes from a file and function you choose. *Draft target.py with Claude* first shows the whole prompt, which you can read and edit; nothing is sent until you click *Send to Claude* (costs money). On the command line, `.venv/bin/python py2cpp/prepare.py <folder> <file.py> <function> [edited_prompt.txt]` prints the prompt and asks before sending. The prompt that was sent is saved in `py2cpp-output/work/prepare_prompt.txt`. The draft is run and checked before it is saved, and an existing `target.py` is never overwritten. Read the draft, above all `holdout_inputs()`: the hidden tests should be inputs you trust. Everything the tool writes goes to `<your folder>/py2cpp-output/`: `work/` for the steps' data and runs, `accepted/` and `fast/` for the programs.

## Reproducing the thesis results

The recorded runs are in `runs/`, and the settings are frozen in `PLAN.md` §7. Claude's replies vary, so new runs won't match the recorded ones exactly.

| Result | Command | Cost |
|---|---|---|
| Recorded tables, E2/E3, E5, E6 and E7 | `.venv/bin/python py2cpp/experiment.py e3` (or `e5`, `e6`, `e7`) | Free |
| E1: prompt sizes | `prune.py <example>`, or the *Experiments* page of the UI | Free |
| E2/E3 again: 8 examples × S, W, P × 3 trials | `.venv/bin/python py2cpp/experiment.py new3 S,W,P 3` | About $11 |
| E5 again: strict vs. sorted pruning | `.venv/bin/python py2cpp/experiment.py new5 P0,P 3 kmeans_fit@one silhouette_score@one` | About $3 |
| E6 again: P with error handling kept | `.venv/bin/python py2cpp/experiment.py new6 P 3` | About $4 |
| E7 again: fast programs (after E6) | `.venv/bin/python py2cpp/experiment.py new7 F 3` | About $3 |
| E4: speed, C++ (portable and fast) vs. Python | `.venv/bin/python py2cpp/speed.py` (about 15 minutes on an idle machine; needs about 3 GB free in `/dev/shm`; writes `results/speed.json`) | Free |

Use a new label for new runs: finished runs under the same label are skipped, which is how a stopped batch continues. The summary needs the same label: `experiment.py new3`.

The hand check of the branch sorting is in `results/branch_check.md`.

To check an accepted program without Python:

```bash
P=$PWD; mkdir /tmp/standalone; cp results/kmeans_fit/accepted/* /tmp/standalone; cd /tmp/standalone
./build.sh                          # needs only g++
ldd prog                            # only the system C and C++ libraries
mkdir out; env -i ./prog "$P/runs/kmeans_fit/cases/holdout/003" out; ls out
```

## Where things are

- `py2cpp/`: the tool; `config.py` holds the defaults.
- `examples/`: the sample projects.
- `<your folder>/py2cpp-output/`: the same data for your own project (`work/`, `accepted/`, `fast/`).
- `runs/<example>/`: discovery data, bundles, recorded cases and one folder per translation run (prompts, C++, logs, report).
- `results/<example>/accepted/`: accepted programs with their build script and report. Only setting P is saved here.
- `results/<example>/fast/`: the accepted program optimised with setting F (OpenBLAS, threads, `-O3 -march=native`), checked by the same cases.
- `sources/`: download cache of library source files; safe to delete.
