"""Step 1: run the target on many inputs under coverage. No inputs or outputs are saved.

Usage: python py2cpp/discover.py <example>
Writes runs/<example>/discovery.json.

A name "<example>@<variant>" runs discovery on fewer inputs (experiment E5) and keeps its own
folder runs/<example>@<variant>/; every later step works on it like on an example.
"""

import importlib.util
import json
import platform
import sys
import time
import types
from pathlib import Path

import coverage

import config


VARIANTS = {"typical": "discovery without the edge cases",
            "one": "discovery from one ordinary input (the first test input)"}


def discovery_inputs(target, example):
    variant = "" if config.is_folder(example) else example.partition("@")[2]
    if variant == "typical":
        return target.discovery_inputs(edge_cases=False)
    if variant == "one":
        return target.test_inputs()[:1]
    return target.discovery_inputs()


def load_target(example):
    """Import the project's target.py as a fresh module, with the project's own modules taken from its folder."""
    folder = config.project_dir(example).resolve()
    if str(folder) in sys.path:
        sys.path.remove(str(folder))
    sys.path.insert(0, str(folder))  # first, so that its modules win over those of other projects
    forget_project_modules(folder)
    path = folder / "target.py"
    spec = importlib.util.spec_from_file_location("target", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forget_project_modules(folder):
    """Drop imported modules that this project's own files must provide: one of the same name imported from
    another folder (an earlier project in the same process, e.g. the web interface) or an older version of the
    project's own file. Otherwise the cached module would run, unmeasured and possibly different."""
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        top = name.split(".")[0]
        own = (folder / f"{top}.py").exists() or (folder / top).is_dir()
        if own or Path(file).resolve().is_relative_to(folder):
            del sys.modules[name]


def package_roots():
    """Folder of each tracked package that is installed."""
    roots = {}
    for name in config.PACKAGES:
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            roots[name] = Path(spec.origin).resolve().parent
    return roots


def module_name(path, roots, example_dir):
    """Dotted module name of a measured file, e.g. .../sklearn/cluster/_kmeans.py -> sklearn.cluster._kmeans."""
    path = Path(path).resolve()
    if path.is_relative_to(example_dir):  # the project's own files, also in subfolders
        return ".".join(path.relative_to(example_dir).with_suffix("").parts)
    for name, root in roots.items():
        if path.is_relative_to(root):
            parts = [name, *path.relative_to(root).with_suffix("").parts]
            if parts[-1] == "__init__":
                parts.pop()
            return ".".join(parts)
    return None


def native_name(func):
    """"module.qualname" of a compiled callable from a tracked package, else None."""
    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None) or getattr(func, "__name__", "?")
    owner = getattr(func, "__self__", None)
    if module is None and owner is not None and not isinstance(owner, types.ModuleType):
        # A bound C method, e.g. np.maximum.reduce or ndarray.sum.
        module = getattr(owner, "__module__", None) or type(owner).__module__
        owner_name = getattr(owner, "__name__", None) or type(owner).__qualname__
        qualname = f"{owner_name}.{func.__name__}"
    if not module or module.split(".")[0] not in config.PACKAGES:
        return None
    return f"{module}.{qualname}"


def versions():
    found = {"python": platform.python_version()}
    for name in config.PACKAGES + ["coverage"]:
        try:
            found[name] = __import__(name).__version__
        except ImportError:
            pass
    return found


def discover(example, inputs=None):
    target = load_target(example)
    inputs = discovery_inputs(target, example) if inputs is None else inputs
    example_dir = config.project_dir(example).resolve()
    roots = package_roots()

    for kwargs in inputs[:1]:  # warm-up: code run by a lazy import (numpy.ma in np.median) is not "needed" code
        try:
            target.run(**kwargs)
        except Exception:
            pass

    cov = coverage.Coverage(
        branch=True,
        data_file=None,
        config_file=False,
        include=[str(folder / "*") for folder in (example_dir, *roots.values())],
    )
    call_order = {}  # file -> None, in order of first call
    native = {}  # compiled callables seen at runtime (Cython functions are not reported here)

    def profiler(frame, event, arg):
        if event == "call":
            call_order.setdefault(frame.f_code.co_filename, None)
        elif event == "c_call":
            name = native_name(arg)
            if name:
                entry = native.setdefault(name, {"name": name, "count": 0, "sites": []})
                entry["count"] += 1
                site = f"{frame.f_code.co_filename}:{frame.f_lineno}"
                if site not in entry["sites"] and len(entry["sites"]) < 5:
                    entry["sites"].append(site)

    errors = []
    start = time.perf_counter()
    cov.start()
    sys.setprofile(profiler)
    try:
        for i, kwargs in enumerate(inputs):
            try:
                target.run(**kwargs)
            except Exception as error:  # an input that raises still shows which code ran
                errors.append(f"input {i}: {type(error).__name__}: {error}")
    finally:
        sys.setprofile(None)
        cov.stop()
    seconds = time.perf_counter() - start

    data = cov.get_data()
    order = {path: i for i, path in enumerate(call_order)}
    files = []
    for path in sorted(data.measured_files(), key=lambda p: order.get(p, len(order))):
        lines = sorted(data.lines(path) or [])
        if lines:
            files.append({
                "path": path,
                "module": module_name(path, roots, example_dir),
                "lines": lines,
                "arcs": len(data.arcs(path) or []),
            })

    result = {
        "example": example,
        "runs": len(inputs),
        "errors": errors,
        "seconds": round(seconds, 2),
        "versions": versions(),
        "files": files,
        "native_calls": sorted(native.values(), key=lambda entry: entry["name"]),
    }
    out_dir = config.work_dir(example)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "discovery.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    summary = discover(sys.argv[1])
    print(f"{summary['runs']} runs in {summary['seconds']} s, {len(summary['errors'])} raised")
    print(f"{len(summary['files'])} files with executed lines, "
          f"{sum(len(f['lines']) for f in summary['files'])} lines, "
          f"{sum(f['arcs'] for f in summary['files'])} arcs")
    print(f"{len(summary['native_calls'])} compiled functions seen at runtime")
