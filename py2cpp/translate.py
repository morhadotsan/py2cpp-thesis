"""Step 4: ask Claude for a standalone C++ program, first attempt or repair.

Prompt settings (experiments E3 and E5):
    S   script only: the example's own code; Claude relies on its memory of the libraries
    W   whole executed functions (bundle_whole.txt), size (b)
    P   pruned bundle (bundle.txt), size (c): never-run branches sorted, data branches kept
    P0  strict pruned bundle (bundle_strict.txt), size (c0): every never-run branch removed
    F   fast: the accepted program of results/<example>/accepted/ optimised with OpenBLAS (CBLAS),
        vector instructions and threads; checked by the same cases (experiment E7)
Every call is added to runs/spend.jsonl; a call is refused when it could exceed config.BUDGET_USD.
"""

import json
import re
import time

import anthropic
import httpx2  # the SDK's HTTP client; a connection dropped mid-stream raises its errors, not anthropic's

import config

NETWORK_ERRORS = (anthropic.APIError, httpx2.HTTPError)

SETTINGS = {"S": "script only", "W": "whole executed functions", "P": "pruned bundle",
            "P0": "strict pruned bundle", "F": "fast: accepted program optimised with OpenBLAS"}
BUNDLES = {"W": "bundle_whole.txt", "P": "bundle.txt", "P0": "bundle_strict.txt"}

SYSTEM = """You translate Python numerical code into one standalone C++17 program.
The program must give the same results as the Python code for the inputs described, without Python or any library."""

NPY_API = """\
namespace npy {
  template <typename T> struct Array {      // T is double, std::int64_t or std::int32_t
    std::vector<std::size_t> shape;         // empty for a 0-d array (scalar)
    std::vector<T> data;                    // row-major (C order)
    std::size_t ndim() const; std::size_t size() const;
    T& operator[](std::size_t i);           // flat index
    T& at(std::size_t i, std::size_t j);    // 2-d element
  };
  template <typename T> Array<T> load(const std::string& path);   // throws std::runtime_error if dtype differs
  template <typename T> void save(const std::string& path, const Array<T>& a);
  template <typename T> void save_scalar(const std::string& path, T value);  // 0-d array
}"""

CPP_TYPES = {"float64": "double", "int64": "std::int64_t", "int32": "std::int32_t"}


def _target_section(bundle):
    """The example's own code: the "module target" section of a bundle."""
    match = re.search(r"# ===== module target\n(.*?)(?=\n# ===== |\Z)", bundle, re.S)
    return match.group(1).strip() + "\n"


def code_for(example, setting):
    run_dir = config.RUNS_DIR / example
    if setting == "S":
        return _target_section((run_dir / "bundle_whole.txt").read_text())
    return (run_dir / BUNDLES[setting]).read_text()


def _describe(entry):
    shapes = ", ".join(str(s) for s in entry["shapes"][:5])
    kind = "scalar (0-d array)" if entry["ndim"] == 0 else f"{entry['ndim']}-d array, e.g. shapes {shapes}"
    return f"- `{entry['name']}`: {entry['dtype']} ({CPP_TYPES[entry['dtype']]}), {kind}"


def build_prompt(example, setting="P"):
    if setting == "F":
        return build_fast_prompt(example)
    spec = json.loads((config.RUNS_DIR / example / "cases" / "spec.json").read_text())
    names = ", ".join(a["name"] for a in spec["arguments"])
    left_out = ("Functions listed as left out are configuration or dispatch helpers; do not translate them.")
    pruned = ("Library functions that ran are included below the example's own code, pruned to the statements "
              "that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not "
              "executed (<condition>)')` was removed: do not implement it, but if its condition can be checked "
              "from the inputs, check it and fail as described below, so that such inputs fail loudly instead of "
              "giving a wrong result.")
    library_note = {
        "S": "The code calls library functions (NumPy, scikit-learn, ...) whose source is not shown. "
             "Implement exactly what they compute, including their handling of special cases.",
        "W": "Library functions that ran are included in full below the example's own code. " + left_out,
        "P": pruned + " A block that starts with the string 'kept: not executed in discovery, ...' never ran for "
             "the inputs tried, but its condition depends on data values, so implement it. A block that starts "
             "with 'kept: error check, ...' raises an error: implement every such check that the inputs can "
             "trigger, so that the program rejects the same inputs as Python. " + left_out,
        "P0": pruned + " " + left_out,
    }[setting]
    return f"""Translate the computation `run({names})` from the module `target` into one C++17 program.

{library_note}
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
{code_for(example, setting).rstrip()}
```

## Inputs (arguments of `run`, in order)

{chr(10).join(_describe(a) for a in spec["arguments"])}

## Outputs (the value `run` returns; a tuple gives several outputs)

{chr(10).join(_describe(o) for o in spec["outputs"])}

## Program interface (fixed)

- Usage: `./prog <in_dir> <out_dir>`.
- Read argument `<name>` from `<in_dir>/in_<name>.npy`. Write output i to `<out_dir>/out_<i>.npy` with the dtype and number of dimensions listed above.
- Use only the C++17 standard library and `#include "npy.hpp"` (API below). No other libraries, threads, or files.
- Print nothing on stdout. On an error or an unsupported input, print a message to stderr, write no
  outputs, and exit with code 1.
- Integer outputs must match exactly. Float outputs must match to a relative error of about 1e-9, so follow the
  Python computation closely (same formulas and order of operations where it matters).

## npy.hpp API

```cpp
{NPY_API}
```

Reply with exactly one ```cpp code block that contains the whole program, and nothing else."""


def build_fast_prompt(example):
    """Setting F: make the accepted program fast without changing its results or its error handling."""
    spec = json.loads((config.RUNS_DIR / example / "cases" / "spec.json").read_text())
    accepted = config.RESULTS_DIR / example / "accepted"
    program = (accepted / "prog.cpp").read_text()
    script = _target_section((config.RUNS_DIR / example / "bundle_whole.txt").read_text())
    names = ", ".join(a["name"] for a in spec["arguments"])
    return f"""The C++17 program below is a correct translation of the Python computation `run({names})`: it passes all
tests. Make it as fast as possible for large inputs (millions of values), without changing its results or its
error handling.

You may now use:
- OpenBLAS through `#include <cblas.h>` (cblas_ddot, cblas_dgemv, cblas_dgemm, ...). It is linked statically.
  Use it where the computation is a dot product or a matrix product.
- Threads (std::thread). Use as many as the environment variable OMP_NUM_THREADS says, or
  std::thread::hardware_concurrency() if it is not set; OpenBLAS reads OPENBLAS_NUM_THREADS itself.
- Vector instructions: the program is compiled with `g++ -std=c++17 -O3 -march=native`.
- Faster algorithms (for example std::nth_element instead of a full sort for a median), memory access in row
  order, and no needless copies.

Keep:
- The program interface below and the output dtypes and shapes.
- The results: integer outputs exactly; float outputs to a relative error of about 1e-9, so a different order of
  additions is fine.
- Every check that rejects an input: the program must reject exactly the same inputs, with exit code 1.

## Python code

```python
{script.rstrip()}
```

## Inputs (arguments of `run`, in order)

{chr(10).join(_describe(a) for a in spec["arguments"])}

## Outputs

{chr(10).join(_describe(o) for o in spec["outputs"])}

## Program to make fast

```cpp
{program.rstrip()}
```

## Program interface (fixed)

- Usage: `./prog <in_dir> <out_dir>`. Read argument `<name>` from `<in_dir>/in_<name>.npy`; write output i to
  `<out_dir>/out_<i>.npy`.
- Use only the C++17 standard library, `#include "npy.hpp"` and `#include <cblas.h>`. No other libraries or files.
- Print nothing on stdout. On an error or an unsupported input, print a message to stderr, write no outputs,
  and exit with code 1.

Reply with exactly one ```cpp code block that contains the whole program, and nothing else."""


def extract_cpp(text):
    """The single ```cpp block of a reply, or None."""
    blocks = re.findall(r"```(?:cpp|c\+\+)\s*\n(.*?)```", text, re.S)
    return blocks[0] if len(blocks) == 1 else None


# ------------------------------------------------------------------ spending

LEDGER = "spend.jsonl"


class BudgetExceeded(RuntimeError):
    pass


def spent():
    path = config.RUNS_DIR / LEDGER
    if not path.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in path.read_text().splitlines() if line.strip())


def record_spend(entry):
    """Append one line to the ledger; a last line without a newline (e.g. edited by hand) is closed first."""
    path = config.RUNS_DIR / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    unclosed = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    with open(path, "a") as ledger:
        ledger.write(("\n" if unclosed else "") + json.dumps(entry) + "\n")


def cost(usage, model):
    price_in, price_out, price_write, price_read = config.PRICES.get(model, config.PRICES[config.MODEL])
    return (usage.input_tokens * price_in + usage.output_tokens * price_out
            + (usage.cache_creation_input_tokens or 0) * price_write
            + (usage.cache_read_input_tokens or 0) * price_read) / 1e6


def _worst_case(messages, model):
    chars = sum(len(json.dumps(m["content"], default=str)) for m in messages)
    price_in, price_out, price_write, _ = config.PRICES.get(model, config.PRICES[config.MODEL])
    return (chars / 3 * max(price_in, price_write) + config.MAX_TOKENS * price_out) / 1e6


# ------------------------------------------------------------------- the call

_client = None


def ask(messages, model=None, effort=None, label=""):
    """One Claude call. Returns a dict with the reply text, content blocks, usage and cost."""
    global _client
    model = model or config.MODEL
    effort = effort or config.EFFORT
    if spent() + _worst_case(messages, model) > config.BUDGET_USD:
        raise BudgetExceeded(f"spent ${spent():.2f} of ${config.BUDGET_USD:.2f}; the next call could exceed it")
    _client = _client or anthropic.Anthropic()

    start = time.perf_counter()
    with _client.beta.messages.stream(
        model=model,
        max_tokens=config.MAX_TOKENS,
        system=SYSTEM,
        messages=messages,
        output_config={"effort": effort},
        cache_control={"type": "ephemeral"},  # repair turns reuse the cached prompt
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # a safety refusal is retried on another model; logged via served_by
    ) as stream:
        try:
            response = stream.get_final_message()
        except NETWORK_ERRORS:  # cut off mid-reply: tokens may be billed, but usage never arrives
            record_spend({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": f"{label} (stream cut off; "
                          "worst-case estimate)", "model": model, "served_by": None,
                          "cost_usd": round(_worst_case(messages, model), 5)})
            raise
    seconds = time.perf_counter() - start
    usage = response.usage
    usd = round(cost(usage, response.model), 5)
    record_spend({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "model": model,
                  "served_by": response.model, "cost_usd": usd})  # first, so a later error cannot lose it

    text = "".join(block.text for block in response.content if block.type == "text")
    result = {
        "text": text,
        "content": response.content,
        "stop_reason": response.stop_reason,
        "model": model,
        "served_by": response.model,
        "message_id": response.id,
        "seconds": round(seconds, 1),
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_write_tokens": usage.cache_creation_input_tokens or 0,
            "cache_read_tokens": usage.cache_read_input_tokens or 0,
        },
        "cost_usd": usd,
    }
    return result
