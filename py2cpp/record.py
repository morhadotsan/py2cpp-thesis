"""Step 3: save inputs and outputs of the target for test, holdout and outside cases.

Usage: python py2cpp/record.py <example>
Writes runs/<example>/cases/{test,holdout,outside}/NNN/{in_<name>.npy, out_<i>.npy}
and runs/<example>/cases/spec.json (argument and output types, from test cases only).
Outside cases (optional outside_inputs() in target.py) lie outside the supported range.
When Python raises on one, error.txt is saved instead of outputs: the C++ must fail too.
"""

import json
import shutil
import sys

import numpy as np

import config
import discover

SUPPORTED = {"float64", "int64", "int32"}  # dtypes that npy.hpp can read and write


def to_array(value):
    """Exact C-order copy of an input or output value; Python scalars become 0-d arrays."""
    array = np.array(value, order="C", copy=True)  # not ascontiguousarray: it turns 0-d into 1-d
    if str(array.dtype) not in SUPPORTED:
        raise TypeError(f"unsupported dtype {array.dtype}; supported: {sorted(SUPPORTED)}")
    return array


def describe(array):
    return {"dtype": str(array.dtype), "ndim": array.ndim, "shape": list(array.shape)}


def record(example):
    target = discover.load_target(example)
    root = config.RUNS_DIR / example / "cases"
    shutil.rmtree(root, ignore_errors=True)

    counts, spec = {}, None
    outside = getattr(target, "outside_inputs", list)
    for split, make in (("test", target.test_inputs), ("holdout", target.holdout_inputs), ("outside", outside)):
        cases = make()
        counts[split] = len(cases)
        for i, kwargs in enumerate(cases):
            case_dir = root / split / f"{i:03d}"
            case_dir.mkdir(parents=True)
            inputs = {name: to_array(value) for name, value in kwargs.items()}
            for name, array in inputs.items():  # saved before the call, so later mutation cannot change them
                np.save(case_dir / f"in_{name}.npy", array, allow_pickle=False)
            try:
                result = target.run(**kwargs)
            except Exception as error:
                if split != "outside":
                    raise
                (case_dir / "error.txt").write_text(f"{type(error).__name__}: {error}\n")
                continue
            outputs = [to_array(v) for v in (result if isinstance(result, tuple) else (result,))]
            for j, array in enumerate(outputs):
                np.save(case_dir / f"out_{j}.npy", array, allow_pickle=False)
            if split == "test":
                spec = _merge(spec, inputs, outputs, case_dir.name)

    spec["cases"] = counts
    (root / "spec.json").write_text(json.dumps(spec, indent=1))
    return spec


def _merge(spec, inputs, outputs, case):
    """Argument and output types over all test cases; dtype and ndim must not change."""
    current = {
        "arguments": [{"name": n, **describe(a)} for n, a in inputs.items()],
        "outputs": [{"name": f"out_{j}", **describe(a)} for j, a in enumerate(outputs)],
    }
    for entries in current.values():
        for entry in entries:
            entry["shapes"] = [entry.pop("shape")]
    if spec is None:
        return current
    for key in ("arguments", "outputs"):
        if len(spec[key]) != len(current[key]):
            raise ValueError(f"test case {case}: number of {key} changed")
        for old, new in zip(spec[key], current[key]):
            if (old["name"], old["dtype"], old["ndim"]) != (new["name"], new["dtype"], new["ndim"]):
                raise ValueError(f"test case {case}: {new['name']} changed from {old['dtype']}/{old['ndim']}-d "
                                 f"to {new['dtype']}/{new['ndim']}-d")
            if new["shapes"][0] not in old["shapes"]:
                old["shapes"] += new["shapes"]
    return spec


if __name__ == "__main__":
    summary = record(sys.argv[1])
    print(f"{summary['cases']['test']} test cases, {summary['cases']['holdout']} holdout cases, "
          f"{summary['cases']['outside']} outside cases")
    for kind in ("arguments", "outputs"):
        for entry in summary[kind]:
            print(f"  {kind[:-1]:8} {entry['name']:10} {entry['dtype']:8} {entry['ndim']}-d  e.g. {entry['shapes'][0]}")
