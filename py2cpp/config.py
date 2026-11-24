"""Default settings. The UI can override them for a single run."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env(path):
    """Set KEY=VALUE lines from .env as environment variables (existing ones win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_env(ROOT / ".env")  # holds ANTHROPIC_API_KEY; never printed or written to run files
EXAMPLES_DIR = ROOT / "examples"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
CPP_DIR = Path(__file__).resolve().parent  # holds npy.hpp
OUTPUT = "py2cpp-output"  # created inside a user's project folder


# A project is either a sample in examples/, given by name ("kmeans_fit", or "kmeans_fit@one" for fewer
# discovery inputs), or any folder with a target.py, given by its absolute path.
def is_folder(example):
    return Path(example).is_absolute()


def project_dir(example):
    """The folder that holds target.py."""
    return Path(example) if is_folder(example) else EXAMPLES_DIR / example.split("@")[0]


def work_dir(example):
    """Data written by the steps: runs/<sample>/, or <folder>/py2cpp-output/work/."""
    return Path(example) / OUTPUT / "work" if is_folder(example) else RUNS_DIR / example


def results_dir(example):
    """Holds accepted/ and fast/: results/<sample>/, or <folder>/py2cpp-output/."""
    return Path(example) / OUTPUT if is_folder(example) else RESULTS_DIR / example


def display_name(example):
    return Path(example).name if is_folder(example) else example

# Setting F (fast): an accepted program optimised with OpenBLAS (linked statically, so the program still needs no
# library at run time), vector instructions and threads. Ubuntu: sudo apt install libopenblas-dev
OPENBLAS_INCLUDE = "/usr/include/x86_64-linux-gnu/openblas-pthread"
OPENBLAS_LIB = "/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.a"

# Libraries whose Python code is measured during discovery and pruned into the bundle.
PACKAGES = ["numpy", "scipy", "sklearn"]

# Executed helpers left out of the bundle by default: configuration and dispatch
# plumbing rather than maths. Input and parameter checks stay in the bundle. fnmatch patterns on
# "module.qualname", e.g. "sklearn._config.get_config".
EXCLUDE = [
    # configuration, tags, output wrapping, metadata routing, callbacks
    "sklearn._config.*",
    "sklearn.utils._tags.*",
    "sklearn.utils._set_output.*",
    "sklearn.utils._metadata_requests.*",
    "sklearn.callback.*",
    "*.__sklearn_tags__",
    "sklearn.base.BaseEstimator.__getstate__",
    # dataframe detection (inputs are NumPy arrays). Input and parameter checks are no longer left out:
    # error handling must survive the translation (supervisor, 12 Nov).
    "sklearn.utils._dataframe.*",
    # array-API namespace dispatch and thread-pool control
    "sklearn.utils._array_api.*",
    "sklearn.externals.array_api_compat.*",
    "sklearn.utils.parallel.*",
    # NumPy plumbing: __array_function__ dispatchers, Python stubs of C functions, error state
    "*_dispatcher",
    "numpy._core.multiarray.*",
    "numpy._core._ufunc_config.*",
]

# Attach the source of compiled functions, downloaded from GitHub at the installed version
# (see sources.py): Cython for scikit-learn, and C for the NumPy functions listed below.
ATTACH_SOURCE = True
SOURCES_DIR = ROOT / "sources"  # download cache

# NumPy C functions worth attaching: (file in the numpy repository, function or #define).
# Only where the C code decides the result; element-wise ufuncs and array creation are left out.
NUMPY_C = {
    "numpy.add.reduce": [  # np.sum / mean / var: pairwise summation along a contiguous axis
        ("numpy/_core/src/umath/loops_utils.h.src", "PW_BLOCKSIZE"),
        ("numpy/_core/src/umath/loops_utils.h.src", "@TYPE@_pairwise_sum"),
    ],
    "numpy._core._multiarray_umath.correlate": [  # np.convolve: mode handling and argument swap
        ("numpy/_core/src/multiarray/multiarraymodule.c", "_pyarray_correlate"),
    ],
    "numpy.bincount": [("numpy/_core/src/multiarray/compiled_base.c", "arr_bincount")],
}

# Branches that never ran in discovery are sorted by their condition (prune.py).
# "data": the condition compares values (<, <=, >, >=, ==, !=) or calls one of DATA_CALLS,
#         and shows no sign of configuration. The branch is kept.
# "config": anything else: a call in CONFIG_CALLS, `is` / `is not`, a string constant, an
#         attribute in CONFIG_ATTRS, or only flags, `in` lookups and other calls. The branch is removed.
DATA_CALLS = {"any", "all", "array_equal", "allclose", "isclose", "isnan", "isinf", "isfinite"}
CONFIG_CALLS = {"isinstance", "issubclass", "hasattr", "callable", "getattr", "type", "issparse", "isspmatrix",
                "isscalar", "get_config", "_is_numpy_namespace", "is_numpy_namespace", "is_df_or_series",
                "effective_n_jobs"}
CONFIG_ATTRS = {"dtype", "flags", "format", "ndim", "kind", "itemsize", "device", "__array_namespace__"}

# Claude
MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
# USD per million tokens: input, output, cache write, cache read (first-party API rates).
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.20),
}

# A float output passes when |cpp - py| <= RTOL * (|py| + max|py|) + FLOOR.
RTOL = 1e-9
FLOOR = 1e-12

MAX_REPAIRS = 3
BUDGET_USD = 75.0
RUN_TIMEOUT_S = 10
