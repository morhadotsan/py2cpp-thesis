"""Step 0 (optional): let Claude draft the target.py of a project from the user's own code.

Usage: python py2cpp/prepare.py <folder> <file.py> <function> [edited_prompt.txt]
Prints the prompt and sends it only after the user agrees; a saved, edited prompt replaces the default one.
Writes <folder>/target.py when the draft runs, else <folder>/target_draft.py; never overwrites a target.py.
The draft is checked by running it like steps 1 and 3 would; problems go back to Claude (at most 2 repairs).
Costs API money (logged in runs/spend.jsonl like every call). The user should review the draft, above all the
holdout inputs, since the same model family later translates the code.
"""

import ast
import re
import sys
from pathlib import Path

import config
import discover
import record
import translate

REQUIRED = ("run", "discovery_inputs", "test_inputs", "holdout_inputs")
MAX_REPAIRS = 2

PROMPT = """You prepare a project for py2cpp, a tool that converts a numerical Python computation into a standalone
C++ program and tests the program against the results of the Python code.

Write the file target.py for the function `{function}` in `{module}.py` below. target.py lies in the same folder
and imports the function from there. It defines:

- run(**inputs): calls the function and returns its result as one NumPy array or a tuple of arrays. Convert
  inputs and outputs only where needed; do not change the computation.
- discovery_inputs(edge_cases=True): 24 to 60 valid inputs that cover the intended use, with varied shapes, sizes
  and values. With edge_cases=True, add the special cases for which the details of the code decide the answer,
  such as constant data, a single row, ties, zeros or very large values. They show which code is needed.
- test_inputs(): 6 ordinary valid inputs, without edge cases. Their results are shown to the translator when a
  test fails.
- holdout_inputs(): 6 to 8 further valid inputs, made with a different random seed and partly with other shapes
  and value ranges, including the edge cases. They are the final, hidden test.
- outside_inputs(): 3 to 6 inputs outside the supported range that the function should refuse, such as NaN or
  infinity, empty arrays, a wrong number of dimensions or invalid parameter values (the negative tests).

Rules: every input is a dict of keyword arguments of run. Use NumPy arrays of float64, int64 or int32, or Python
numbers. Across all test and holdout inputs, each argument keeps its type and number of dimensions, and so do the
outputs. Use numpy.random.default_rng with fixed seeds, never global randomness, so that every call returns the
same inputs. Keep inputs moderate in size (at most about 100,000 values). Import only NumPy and the user's module.

Reply with exactly one ```python code block that contains the whole target.py.

A complete target.py for a different function, as an example of the form:
```python
{template}```

The user's file {module}.py:
```python
{source}```
"""


def functions(path):
    """Names of the top-level functions of a Python file (the candidates for conversion)."""
    tree = ast.parse(Path(path).read_text())
    return [node.name for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]


def extract_python(text):
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.S)
    return blocks[0] if len(blocks) == 1 else None


def check(folder):
    """Run the target.py of a folder like steps 1 and 3 would. Returns a problem in one sentence, or None."""
    try:
        tree = ast.parse((Path(folder) / "target.py").read_text())
        missing = [f for f in REQUIRED if f not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}]
        if missing:
            return f"target.py has no function {', '.join(missing)}()."
        target = discover.load_target(str(folder))
        discovery = target.discovery_inputs()
        for kwargs in discovery:
            target.run(**kwargs)
        if len(discovery) < 20:
            return f"discovery_inputs() returns only {len(discovery)} inputs; at least 20 are needed."
        spec = None
        for split, make in (("test", target.test_inputs), ("holdout", target.holdout_inputs)):
            cases = make()
            if len(cases) < 3:
                return f"{split}_inputs() returns only {len(cases)} inputs; at least 3 are needed."
            for i, kwargs in enumerate(cases):
                inputs = {name: record.to_array(value) for name, value in kwargs.items()}
                result = target.run(**kwargs)
                outputs = [record.to_array(v) for v in (result if isinstance(result, tuple) else (result,))]
                spec = record._merge(spec, inputs, outputs, f"{split} {i}")
        for kwargs in getattr(target, "outside_inputs", list)():
            {name: record.to_array(value) for name, value in kwargs.items()}
    except Exception as error:  # the draft can fail in any way; the message goes back to Claude
        return f"{type(error).__name__}: {error}"
    return None


def build_prompt(folder, module_file, function):
    """The first message to Claude: the task, the starter file as an example and the user's file."""
    return PROMPT.format(function=function, module=Path(module_file).stem,
                         source=(Path(folder) / module_file).read_text(),
                         template=(config.CPP_DIR / "target_template.py").read_text())


def draft_target(folder, module_file, function, model=None, effort=None, on_attempt=None, prompt=None):
    """Ask Claude for a target.py, check it by running it, and repair it at most MAX_REPAIRS times.
    prompt: the first message as the user saw and edited it; by default build_prompt()."""
    folder = Path(folder).resolve()
    target = folder / "target.py"
    if target.exists():
        raise FileExistsError(f"{target} exists; it is never overwritten")
    prompt = prompt or build_prompt(folder, module_file, function)
    work = config.work_dir(str(folder))
    work.mkdir(parents=True, exist_ok=True)
    (work / "prepare_prompt.txt").write_text(prompt)  # the prompt actually sent, edits included
    messages = [{"role": "user", "content": prompt}]
    attempts = []
    for number in range(1, MAX_REPAIRS + 2):
        reply = translate.ask(messages, model, effort, label=f"prepare {folder.name}/attempt_{number}")
        code = extract_python(reply["text"])
        if code is None:
            problem = "The reply did not contain exactly one ```python block."
        else:
            target.write_text(code)
            problem = check(folder)
        attempts.append({"number": number, "ok": problem is None, "problem": problem, "cost_usd": reply["cost_usd"]})
        if on_attempt:
            on_attempt(attempts[-1])
        if problem is None:
            break
        messages += [{"role": "assistant", "content": reply["content"]},
                     {"role": "user", "content": f"The draft does not work: {problem}\nFix it and reply with the "
                                                 "whole target.py in one ```python block."}]
    if problem is not None and target.exists():
        target.replace(folder / "target_draft.py")
    return {"ok": problem is None, "problem": problem, "attempts": attempts,
            "cost_usd": round(sum(a["cost_usd"] for a in attempts), 4)}


if __name__ == "__main__":
    folder, module_file, function = sys.argv[1:4]
    prompt = Path(sys.argv[4]).read_text() if len(sys.argv) > 4 else build_prompt(folder, module_file, function)
    print(f"System instruction:\n{translate.SYSTEM}\n\nPrompt:\n{prompt}")
    if input("Send this prompt to Claude? It costs money. [y/N] ").strip().lower() != "y":
        sys.exit("Nothing was sent. To change the prompt, save it to a file, edit it and pass the file as a "
                 "fourth argument.")
    result = draft_target(folder, module_file, function, prompt=prompt, on_attempt=lambda a: print(
        f"attempt {a['number']}: {'works' if a['ok'] else a['problem']} (${a['cost_usd']:.4f})"))
    print("wrote target.py" if result["ok"] else "the draft is in target_draft.py", f"(${result['cost_usd']:.4f})")
