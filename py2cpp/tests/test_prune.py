"""Pruning rules on a small module with known executed lines."""

import ast

import prune
import sources

SOURCE = '''\
import math
import os

LIMIT = 10


def used(x, weights=None):
    """Docstring."""
    if weights is not None:
        x = x * weights
    if x > 0:
        y = math.sqrt(x)
    else:
        y = -x
    return y + LIMIT


def unused():
    return 1


def helper_dispatcher(x):
    return (x,)
'''


def lines_of(*snippets):
    rows = SOURCE.splitlines()
    return {i + 1 for i, row in enumerate(rows) if any(s in row for s in snippets)}


EXECUTED = lines_of("if weights", "if x > 0", "math.sqrt(x)", "return y + LIMIT", "def unused", "return (x,)")


def run(mode, overrides=None):
    tree, info = prune.prune_module(SOURCE, EXECUTED, "m", mode, exclude=["*_dispatcher"], overrides=overrides)
    return ast.unparse(tree), info


def test_config_branch_is_removed_with_its_condition():
    code, info = run("pruned")
    assert "x * weights" not in code
    assert f"{prune.MARKER} (weights is not None)" in code
    assert "Docstring" not in code
    assert info["kept"] == ["m.used"]


def test_data_branch_is_kept_but_strict_mode_removes_it():
    code, info = run("pruned")
    assert "-x" in code and prune.KEPT in code
    assert {(b["condition"], b["kind"], b["action"]) for b in info["branches"]} == {
        ("weights is not None", "config", "prune"), ("not (x > 0)", "data", "keep")}
    strict, _ = run("strict")
    assert "-x" not in strict and "math.sqrt(x)" in strict


def test_override_wins_over_the_sorting():
    else_line = min(lines_of("y = -x"))
    code, info = run("pruned", {f"m:{else_line}": "prune"})
    assert "-x" not in code
    assert [b["action"] for b in info["branches"] if b["kind"] == "data"] == ["prune"]


def test_condition_kinds():
    kind = lambda text: prune.condition_kind(ast.parse(text, mode="eval").body)
    assert kind("len(a) == 0") == "data"
    assert kind("np.any(mask)") == "data"
    assert kind("np.max(d) == 0") == "data"
    assert kind("sample_weight is None") == "config"
    assert kind("metric == 'precomputed'") == "config"
    assert kind("sp.issparse(X)") == "config"
    assert kind("X.dtype == np.float32") == "config"
    assert kind("copy") == "config"
    assert kind("metric in FUNCTIONS") == "config"


def test_flags_set_from_data_are_data():
    source = ("def fit(x, tol, verbose):\n    done = False\n    first = not verbose\n    if x.max() < tol:\n"
              "        done = True\n    if not done:\n        x = x - 1\n    if first:\n        x = x + 1\n    return x\n")
    executed = {2, 3, 4, 5, 6, 8, 10}  # `if not done` and `if first` never entered
    _, info = prune.prune_module(source, executed, "m")
    assert {b["condition"]: b["kind"] for b in info["branches"]} == {"not done": "data", "first": "config"}


def test_statements_after_an_exit_follow_the_guard():
    source = "def f(x):\n    if x > 0:\n        return 1\n    y = 2\n    return y\n"
    tree, info = prune.prune_module(source, {2, 3}, "m")
    assert info["branches"][0]["condition"] == "not (x > 0)" and "y = 2" in ast.unparse(tree)


def test_function_whose_body_never_ran_is_dropped():
    # Its def line ran (at import), but its body did not.
    code, _ = run("pruned")
    assert "def unused" not in code


def test_excluded_helpers_are_listed_not_kept():
    code, info = run("pruned")
    assert "helper_dispatcher" not in code
    assert info["excluded"] == ["m.helper_dispatcher"]


def test_only_used_imports_and_constants_are_kept():
    code, _ = run("pruned")
    assert "import math" in code and "LIMIT = 10" in code
    assert "import os" not in code


def test_whole_mode_keeps_all_branches():
    code, _ = run("whole")
    assert "-x" in code and "math.sqrt(x)" in code
    assert "NotImplementedError" not in code
    assert "Docstring" not in code


def test_pyx_blocks():
    text = "cdef int a = 1\n\n@cython.boundscheck(False)\ncdef inline double f(double x) noexcept nogil:\n" \
           "    return x\n\ncpdef double g(\n        double x,\n):\n    return f(x)\n"
    blocks = sources._pyx_blocks(text)
    assert set(blocks) == {"f", "g"}
    assert blocks["f"].startswith("@cython.boundscheck(False)")
    assert blocks["g"].endswith("return f(x)")  # a signature closed by ")" at column 0 continues


def test_cimports_resolve_relative_modules():
    text = "from ._common cimport a, b as c\nfrom sklearn.utils._blas cimport _gemm\n"
    assert sources._cimports(text, "sklearn.cluster._lloyd") == {
        "a": "sklearn.cluster._common", "b": "sklearn.cluster._common", "_gemm": "sklearn.utils._blas"}


def test_c_definition():
    text = "#define BLOCK 128\n\n/* doc */\nstatic inline double\nsum(char *a, int n)\n{\n    if (n) {\n" \
           "        return 1;\n    }\n    return 0;\n}\nint other(void);\n"
    assert sources.c_definition(text, "BLOCK") == "#define BLOCK 128"
    body = sources.c_definition(text, "sum")
    assert body.startswith("static inline double\nsum(") and body.endswith("return 0;\n}")
    assert sources.c_definition(text, "other") is None  # a prototype is not a definition


ERRORS = '''\
def checked(x, mode="fast"):
    if mode not in ("fast", "slow"):
        raise ValueError(f"unknown mode {mode}")
    try:
        y = float(x)
    except TypeError:
        y = 0.0
    return y
'''


def test_error_handling_is_never_removed():
    executed = {1, 2, 4, 5, 8}
    tree, info = prune.prune_module(ERRORS, executed, "e", "pruned")
    code = ast.unparse(tree)
    assert "raise ValueError" in code and prune.KEPT_CHECK in code  # the check, with its message
    assert f"{prune.MARKER} (TypeError never raised)" in code  # the handler: fails loudly instead
    assert {(b["kind"], b["action"]) for b in info["branches"]} == {("check", "keep"), ("handler", "prune")}
    strict, _ = prune.prune_module(ERRORS, executed, "e", "strict")
    assert "raise ValueError" not in ast.unparse(strict)  # P0 stays the strict baseline of experiment E5
