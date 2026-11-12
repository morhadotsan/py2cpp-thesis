"""Source code of compiled (C/Cython) library functions, downloaded from GitHub.

Files come from the release tag of the installed version, so they match the compiled
code that ran, and are cached in sources/<package>-<version>/. Only the functions that
are needed are cut out of them:
    Cython  the function plus the helpers it calls, in the same file or cimported from others
    NumPy C the functions listed in config.NUMPY_C (most NumPy calls are simple enough without)
When a download fails, the installed .pyx copy is used if there is one.
"""

import importlib.util
import re
import urllib.error
import urllib.request
from pathlib import Path

import config
import discover

REPOS = {"sklearn": ("scikit-learn/scikit-learn", "{}"), "numpy": ("numpy/numpy", "v{}"), "scipy": ("scipy/scipy", "v{}")}


def url(package, path):
    repo, tag = REPOS[package]
    return f"https://raw.githubusercontent.com/{repo}/{tag.format(discover.versions()[package])}/{path}"


def fetch(package, path):
    """(text, origin) of a file in the package's repository at the installed version, or (None, None)."""
    cache = config.SOURCES_DIR / f"{package}-{discover.versions()[package]}" / path
    if not cache.exists():
        try:
            with urllib.request.urlopen(url(package, path), timeout=30) as response:
                text = response.read().decode()
        except (urllib.error.URLError, TimeoutError):
            return _installed(path)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
    return cache.read_text(), url(package, path)


def _installed(path):
    """The installed copy of a .pyx file (scikit-learn ships them), for offline use."""
    spec = importlib.util.find_spec(path.split("/")[0])
    local = Path(spec.origin).parent.parent / path if spec and spec.origin else None
    if local and local.exists():
        return local.read_text(), f"installed copy {local}"
    return None, None


# ------------------------------------------------------------------- Cython

def _pyx_blocks(text):
    """Top-level def/cdef/cpdef functions of a .pyx file: {name: source}."""
    blocks, name, current, decorators = {}, None, [], []
    for line in text.splitlines():
        top = line[:1] not in ("", " ", "\t", "#", ")")  # ")" closes a multi-line signature
        if top:
            if name:
                blocks[name] = "\n".join(current).rstrip()
                name, current = None, []
            if line.startswith("@"):
                decorators.append(line)
                continue
            match = re.match(r"(?:cpdef|cdef|def)\s[^:(]*?\b(\w+)\s*\(", line)
            if match:
                name, current = match.group(1), decorators + [line]
            decorators = []
        elif name:
            current.append(line)
    if name:
        blocks[name] = "\n".join(current).rstrip()
    return blocks


def _cimports(text, module):
    """{name: module} for "from <module> cimport a, b" lines; relative modules are resolved."""
    found = {}
    for source, names in re.findall(r"^from\s+(\S+)\s+cimport\s+\(?([^)\n]+)", text, re.M):
        if source.startswith("."):
            dots = len(source) - len(source.lstrip("."))
            source = ".".join(module.split(".")[:-dots] + [source.lstrip(".")]).rstrip(".")
        for name in names.split(","):
            name = name.split(" as ")[0].strip()
            if name:
                found[name] = source
    return found


def _pyx(module):
    """(blocks, cimports, origin) of a Cython module, or None when its source is not found."""
    path = module.replace(".", "/") + ".pyx"
    text, origin = fetch(module.split(".")[0], path)
    if text is None:
        return None
    return _pyx_blocks(text), _cimports(text, module), origin


def cython_source(name, emitted):
    """Cython source of a compiled function and every helper it calls, or None.

    Helpers are followed within the file and through cimports into other files of the same
    package. emitted holds (module, function) pairs already attached, so each appears once.
    """
    module, _, func = name.rpartition(".")
    if module.split(".")[0] not in REPOS:
        return None
    files, wanted, seen = {}, [(module, func)], []
    while wanted:
        current = wanted.pop(0)
        if current in seen:
            continue
        mod, fn = current
        if mod not in files:
            files[mod] = _pyx(mod)
        if not files[mod] or fn not in files[mod][0]:
            continue
        seen.append(current)
        blocks, cimports, _ = files[mod]
        body = blocks[fn]
        wanted += [(mod, other) for other in blocks if other != fn and re.search(rf"\b{other}\b", body)]
        wanted += [(other_mod, other) for other, other_mod in cimports.items()
                   if other_mod.split(".")[0] == module.split(".")[0] and re.search(rf"\b{other}\b", body)]
    new = [item for item in seen if item not in emitted]
    emitted.update(seen)
    if not new:
        return None
    out = []
    for mod in dict.fromkeys(m for m, _ in new):
        out.append(f"# from {files[mod][2]}")
        out += [files[mod][0][fn] for m, fn in new if m == mod]
    return "\n\n".join(out)


# ------------------------------------------------------------------- NumPy C

def c_definition(text, symbol):
    """Source of a C function definition or #define named symbol, or None."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#define") and line.split()[1:2] == [symbol]:
            return line
        if not re.match(rf"(\w[\w\s\*@]*\s\**)?{re.escape(symbol)}\s*\(", line) or line.rstrip().endswith(";"):
            continue
        start = i
        while start > 0 and lines[start - 1].strip() and not lines[start - 1].rstrip().endswith((";", "}", "*/")) \
                and not lines[start - 1].startswith("#"):
            start -= 1
        depth, opened = 0, False
        for end in range(i, len(lines)):
            depth += lines[end].count("{") - lines[end].count("}")
            opened = opened or "{" in lines[end]
            if opened and depth <= 0:
                return "\n".join(lines[start:end + 1])
    return None


def numpy_source(name, emitted):
    """C source for a NumPy function listed in config.NUMPY_C, or None."""
    parts = []
    for path, symbol in config.NUMPY_C.get(name, []):
        if (path, symbol) in emitted:
            continue
        emitted.add((path, symbol))
        text, origin = fetch("numpy", path)
        body = c_definition(text, symbol) if text else None
        if body:
            parts.append(f"# from {origin}\n{body}")
    return "\n\n".join(parts) or None


def native_source(name, emitted):
    """Source attached for a compiled function: Cython for scikit-learn/SciPy, C for listed NumPy functions."""
    return numpy_source(name, emitted) if name.startswith("numpy") else cython_source(name, emitted)
