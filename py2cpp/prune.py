"""Step 2: keep only the code that ran during discovery, and measure its size.

Usage: python py2cpp/prune.py <example>
Reads runs/<example>/discovery.json and writes:
    bundle.txt         pruned code; branches that never ran are sorted by condition   -> size (c)
    bundle_strict.txt  pruned code; every branch that never ran is removed            -> size (c0)
    bundle_whole.txt   executed functions kept whole                                  -> size (b)
    prune.json         sizes, kept/excluded functions, branches, compiled functions
Size (a) is every source file that had an executed line, as written.

A branch that never ran is "data" when its condition tests computed values (kept: other
inputs of the supported kind may need it) and "config" when it tests types, options or
flags (removed and replaced by a marker that names the condition; see config.CONFIG_CALLS).
Error handling is never dropped: a short block that only raises is a "check" and is kept with
its message, and a removed block or an exception "handler" that never ran becomes a marker that
the C++ must turn into a check that fails loudly.
"""

import ast
import fnmatch
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path

import anthropic

import config
import discover
import sources

MARKER = "pruned: not executed"  # text of the NotImplementedError that replaces a removed branch
KEPT = "kept: not executed in discovery, condition depends on data"
KEPT_CHECK = "kept: error check, not executed in discovery"  # a block that only raises: never removed
KEEP_DECORATORS = {"property", "staticmethod", "classmethod"}
DOC_LINES = {"numpy": 3}  # docstring lines shown per compiled function; others get DEFAULT_DOC_LINES
DEFAULT_DOC_LINES = 25


# ---------------------------------------------------------------- AST pruning

def _hit(node, lines):
    """True when any line of this statement executed."""
    return any(n in lines for n in range(node.lineno, node.end_lineno + 1))


def _body_hit(func, lines):
    """True when the function body ran (its def line also runs at import time)."""
    return any(n in lines for n in range(func.body[0].lineno, func.end_lineno + 1))


def _is_docstring(stmt):
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _decorator_name(node):
    node = node.func if isinstance(node, ast.Call) else node
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


VALUE_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def condition_kind(test, data_names=()):
    """"data" when a condition compares or tests computed values; "config" otherwise (see config.DATA_CALLS).

    data_names are local flags set from data, e.g. `converged` in `if shift < tol: converged = True`.
    """
    if test is None:
        return "config"
    values = False
    for node in ast.walk(test):
        if isinstance(node, ast.Name) and node.id in data_names:
            values = True
        elif isinstance(node, ast.Call):
            name = _decorator_name(node)
            if name in config.CONFIG_CALLS:
                return "config"
            values = values or name in config.DATA_CALLS
        elif isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                return "config"
            values = values or any(isinstance(op, VALUE_OPS) for op in node.ops)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            return "config"
        elif isinstance(node, ast.Attribute) and node.attr in config.CONFIG_ATTRS:
            return "config"
    return "data" if values else "config"


def _data_names(func):
    """Local names a function sets from a value comparison or inside a branch with a data condition."""
    names = set()

    def local(target):  # plain names only: `self.x = ...` must not mark `self`
        if isinstance(target, (ast.Tuple, ast.List)):
            return {n for t in target.elts for n in local(t)}
        return {target.id} if isinstance(target, ast.Name) else set()

    def visit(stmts, guarded):
        for stmt in stmts:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and stmt.value is not None:
                if guarded or condition_kind(stmt.value, names) == "data":
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    names.update(n for t in targets for n in local(t))
            elif isinstance(stmt, (ast.If, ast.While)):
                inner = guarded or condition_kind(stmt.test, names) == "data"
                visit(stmt.body, inner)
                visit(stmt.orelse, inner)
            elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(stmt, field, []), guarded)
                for handler in getattr(stmt, "handlers", []):
                    visit(handler.body, guarded)

    visit(func.body, False)
    return names


def _marker(condition):
    text = f"{MARKER} ({condition})" if condition else MARKER
    return ast.Raise(exc=ast.Call(ast.Name("NotImplementedError", ast.Load()), [ast.Constant(text)], []))


class _Pruner:
    """Prunes executed function bodies and records every block that never ran.

    mode "pruned" keeps never-run blocks with a data condition; "strict" removes them all.
    overrides maps a branch id ("module:line") to "keep" or "prune" (chosen in the UI).
    """

    def __init__(self, lines, module, mode, overrides):
        self.lines, self.module, self.mode, self.overrides = lines, module, mode, overrides or {}
        self.branches, self.kept_calls = [], set()
        self.function, self.data_names = None, set()

    def function_body(self, func, qualified):
        self.function, self.data_names = qualified, _data_names(func)  # before the body is changed
        func.body = self.block(func.body)

    def ran(self, stmts):
        return any(isinstance(s, (ast.Global, ast.Nonlocal)) or _hit(s, self.lines) for s in stmts)

    def block(self, stmts):
        """A block with executed statements; runs of statements that never ran are handled by `missed`."""
        stmts = [s for s in stmts if not _is_docstring(s)]
        kept, guard, i = [], None, 0
        while i < len(stmts):
            stmt = stmts[i]
            if isinstance(stmt, (ast.Global, ast.Nonlocal)) or _hit(stmt, self.lines):  # global emits no line event
                self.children(stmt)
                kept.append(stmt)
                guard = stmt if isinstance(stmt, ast.If) else guard
                i += 1
                continue
            j = i
            while j < len(stmts) and not _hit(stmts[j], self.lines):
                j += 1
            # Statements after an `if` that always exited run only when its condition is false.
            if guard is None:
                kept += self.missed(stmts[i:j], None, "after an exit", "config")
            else:
                kept += self.missed(stmts[i:j], guard.test, f"not ({ast.unparse(guard.test)})")
            i = j
        return kept or [_marker(None)]

    def branch(self, stmts, test, condition, kind=None):
        return self.block(stmts) if self.ran(stmts) else self.missed(stmts, test, condition, kind)

    def missed(self, stmts, test, condition, kind=None):
        """Keep a block that never ran whole, or replace it by a marker."""
        stmts = [s for s in stmts if not _is_docstring(s)]
        if not stmts:
            return []
        kind = kind or condition_kind(test, self.data_names)
        if kind != "handler" and _is_check(stmts):
            kind = "check"  # a short block that only raises: kept with its condition and message
        branch_id = f"{self.module}:{stmts[0].lineno}"
        keep = self.mode == "pruned" and kind in ("data", "check")
        action = self.overrides.get(branch_id) or ("keep" if keep else "prune")
        condition = " ".join(condition.split())[:120]
        self.branches.append({"id": branch_id, "function": self.function, "kind": kind, "condition": condition,
                              "action": action, "lines": stmts[-1].end_lineno - stmts[0].lineno + 1})
        if action == "prune":
            return [_marker(condition)]
        if kind == "data":  # an error check keeps its condition and message, not the helpers it calls
            self.kept_calls |= {_decorator_name(n) for s in stmts for n in ast.walk(s) if isinstance(n, ast.Call)}
        label = KEPT if kind == "data" else KEPT_CHECK
        return [ast.Expr(ast.Constant(f"{label} ({condition})")), *stmts]

    def children(self, node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node.body = self.branch(node.body, None, "nested definition never called", "config")
        elif isinstance(node, ast.If):
            test = ast.unparse(node.test)
            node.body = self.branch(node.body, node.test, test)
            if node.orelse:
                node.orelse = self.branch(node.orelse, node.test, f"not ({test})")
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            test = node.test if isinstance(node, ast.While) else node.iter
            node.body = self.branch(node.body, test, f"loop over {ast.unparse(test)} never entered")
            if node.orelse:
                node.orelse = self.branch(node.orelse, None, "loop else never reached", "data")
        elif isinstance(node, (ast.Try, ast.TryStar)):
            node.body = self.branch(node.body, None, "try body never ran", "config")
            for handler in node.handlers:
                caught = ast.unparse(handler.type) if handler.type else "any exception"
                handler.body = self.branch(handler.body, None, f"{caught} never raised", "handler")
            if node.orelse:
                node.orelse = self.branch(node.orelse, None, "try else never reached", "handler")
            if node.finalbody:
                node.finalbody = self.branch(node.finalbody, None, "finally never reached", "handler")
        elif isinstance(node, ast.Match):
            for case in node.cases:
                case.body = self.branch(case.body, None, f"case {ast.unparse(case.pattern)}", "config")
        elif isinstance(getattr(node, "body", None), list):  # with
            node.body = self.branch(node.body, None, "body never ran", "config")


def _prepare(func, pruner, qualified):
    func.decorator_list = [d for d in func.decorator_list if _decorator_name(d) in KEEP_DECORATORS]
    if pruner.mode == "whole":
        func.body = [s for s in func.body if not _is_docstring(s)] or [ast.Pass()]
    else:
        pruner.function_body(func, qualified)


def _is_check(stmts):
    """True for a block that only raises an error, possibly after building its message."""
    return (isinstance(stmts[-1], ast.Raise)
            and all(isinstance(s, (ast.Raise, ast.Assign, ast.AnnAssign)) for s in stmts) and len(stmts) <= 4)


def _excluded(qualified, exclude):
    return any(fnmatch.fnmatchcase(qualified, pattern) for pattern in exclude)


def _assigned_names(node):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}


def prune_module(source, lines, module, mode="pruned", exclude=(), overrides=None):
    """Keep the executed parts of one module.

    mode "pruned" sorts never-run branches (data kept, config removed), "strict" removes them
    all, "whole" keeps executed functions whole. Returns (ast.Module or None, info) where info
    has the kept and excluded names, the line spans of kept functions, the never-run
    branches, and the names called inside kept never-run branches.
    """
    lines = set(lines)
    tree = ast.parse(source)
    pruner = _Pruner(lines, module, mode, overrides)
    kept = []
    info = {"kept": [], "excluded": [], "spans": []}

    def take(func, qualified):
        if not _body_hit(func, lines):
            return False
        if _excluded(qualified, exclude):
            info["excluded"].append(qualified)
            return False
        info["spans"].append((func.lineno, func.end_lineno))
        _prepare(func, pruner, qualified)
        info["kept"].append(qualified)
        return True

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if take(node, f"{module}.{node.name}"):
                kept.append(node)
        elif isinstance(node, ast.ClassDef):
            methods = [item for item in node.body
                       if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and take(item, f"{module}.{node.name}.{item.name}")]
            if methods:  # with the class constants, e.g. the limits in _parameter_constraints
                node.body = [item for item in node.body if isinstance(item, (ast.Assign, ast.AnnAssign))] + methods
                node.decorator_list = []
                kept.append(node)
    info["branches"], info["kept_calls"] = pruner.branches, pruner.kept_calls
    if not kept:
        return None, info

    # Module constants and imports that the kept code (or those constants) use.
    used = {n.id for k in kept for n in ast.walk(k) if isinstance(n, ast.Name)}
    constants = [node for node in tree.body
                 if isinstance(node, (ast.Assign, ast.AnnAssign)) and _assigned_names(node) & used]
    used |= {n.id for c in constants for n in ast.walk(c) if isinstance(n, ast.Name)}
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a for a in node.names if (a.asname or a.name).split(".")[0] in used]
            if names:
                node.names = names
                imports.append(node)
    selected = {id(node) for node in imports + constants + kept}
    body = [node for node in tree.body if id(node) in selected]  # original source order
    return ast.Module(body=body, type_ignores=[]), info


def _callees(names, namespace, kept, exclude):
    """Library functions called only from kept never-run branches: {qualified name: source without docstrings}."""
    found = {}
    for name in names:
        obj = inspect.unwrap(namespace.get(name)) if name in namespace else None
        if not inspect.isfunction(obj) or obj.__module__.split(".")[0] not in config.PACKAGES:
            continue
        qualified = f"{obj.__module__}.{obj.__qualname__}"
        if qualified in kept or _excluded(qualified, exclude):
            continue
        try:
            func = ast.parse(textwrap.dedent(inspect.getsource(obj))).body[0]
        except (OSError, TypeError, SyntaxError):
            continue
        func.decorator_list = []
        for node in ast.walk(func):
            if isinstance(getattr(node, "body", None), list):
                node.body = [s for s in node.body if not _is_docstring(s)] or [ast.Pass()]
        found[qualified] = ast.unparse(func)
    return found


# ---------------------------------------------------------- compiled functions

def _lookup(name):
    """Object for "package.module.attr.attr", importing the longest module prefix."""
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for attr in parts[cut:]:
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            return None
    return None


def _is_native(obj):
    if inspect.isclass(obj) or inspect.ismodule(obj) or not callable(obj):
        return False
    return not (inspect.isfunction(inspect.unwrap(obj)) or inspect.ismethod(obj))


def _names_in(tree, namespace):
    """Compiled callables that functions refer to through module-level names, e.g. np.exp."""
    found = {}
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local = {a.arg for a in ast.walk(func.args) if isinstance(a, ast.arg)}
        local |= {n.id for n in ast.walk(func) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for node in ast.walk(func):
            parts = []
            while isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            if not isinstance(node, ast.Name) or node.id in local or node.id not in namespace:
                continue
            obj = namespace[node.id]
            try:
                for attr in reversed(parts):
                    obj = getattr(obj, attr)
            except AttributeError:
                continue
            if _is_native(obj):
                name = discover.native_name(obj)
                if name:
                    found[name] = obj
    return found


def _describe(name, obj, emitted, attach_source):
    entry = {"name": name, "signature": None, "doc": None, "source": None}
    try:
        entry["signature"] = str(inspect.signature(obj))
    except (TypeError, ValueError):
        pass
    doc = inspect.getdoc(obj) if obj is not None else None
    if doc:
        limit = DOC_LINES.get(name.split(".")[0], DEFAULT_DOC_LINES)
        entry["doc"] = "\n".join(doc.splitlines()[:limit])
    if attach_source:
        entry["source"] = sources.native_source(name, emitted)
    return entry


def _native_section(natives):
    out = ["# ===== Compiled functions called by the code above (C/Cython, no Python source)"]
    for entry in natives:
        out.append(f"\n# --- {entry['name']}{entry['signature'] or ''}")
        cython = entry["source"] and not entry["name"].startswith("numpy")
        if entry["doc"] and not cython:  # Cython source already contains the docstring
            out += [f"#   {line}" for line in entry["doc"].splitlines()]
        if entry["source"]:
            out += ["# Source (only the parts needed):", entry["source"]]
    return "\n".join(out)


# ------------------------------------------------------------------- sizes

_client = None


def count_tokens(text):
    """Input tokens of text for the configured model, or None when the API is not available."""
    global _client
    try:
        _client = _client or anthropic.Anthropic()
        result = _client.messages.count_tokens(model=config.MODEL, messages=[{"role": "user", "content": text}])
        return result.input_tokens
    except (anthropic.AnthropicError, TypeError) as error:
        print(f"token count unavailable: {error}", file=sys.stderr)
        return None


def size(text, tokens=True):
    return {
        "lines": text.count("\n") + 1 if text else 0,
        "chars": len(text),
        "tokens": count_tokens(text) if tokens and text else None,
    }


# ------------------------------------------------------------------ bundle

def build(example, mode="pruned", exclude=None, attach_source=None, overrides=None):
    """Bundle text for one mode, plus kept/excluded functions, compiled functions and never-run branches."""
    exclude = config.EXCLUDE if exclude is None else exclude
    attach_source = config.ATTACH_SOURCE if attach_source is None else attach_source
    found = json.loads((config.RUNS_DIR / example / "discovery.json").read_text())
    target = discover.load_target(example)

    sections, kept, excluded, natives, spans, branches, callees = [], [], [], {}, {}, [], {}
    for f in found["files"]:
        if f["module"] is None:
            continue
        tree, info = prune_module(Path(f["path"]).read_text(), f["lines"], f["module"], mode, exclude, overrides)
        kept += info["kept"]
        excluded += info["excluded"]
        branches += info["branches"]
        spans[f["path"]] = info["spans"]
        if tree is None:
            continue
        sections.append(f"# ===== module {f['module']}\n{ast.unparse(tree)}")
        namespace = vars(target) if f["module"] == "target" else vars(importlib.import_module(f["module"]))
        natives.update(_names_in(tree, namespace))
        callees.update(_callees(info["kept_calls"], namespace, kept, exclude))

    def called_from_kept_code(site):
        path, _, line = site.rpartition(":")
        return any(a <= int(line) <= b for a, b in spans.get(path, []))

    for entry in found["native_calls"]:
        if any(called_from_kept_code(site) for site in entry["sites"]):
            natives.setdefault(entry["name"], _lookup(entry["name"]))

    callees = {name: code for name, code in callees.items() if name not in kept}
    if callees:
        sections.append("# ===== Functions called only from kept branches (never ran in discovery; whole)\n"
                        + "\n\n".join(f"# {name}\n{code}" for name, code in sorted(callees.items())))
    emitted = set()
    described = [_describe(name, natives[name], emitted, attach_source) for name in sorted(natives)]
    if excluded:
        sections.append("# ===== Left out on purpose (configuration and validation helpers; "
                        "inputs are already valid):\n# " + ", ".join(sorted(set(excluded))))
    if described:
        sections.append(_native_section(described))
    return "\n\n".join(sections) + "\n", kept, sorted(set(excluded)), described, branches


def prune(example, exclude=None, attach_source=None, overrides=None, tokens=True):
    exclude = config.EXCLUDE if exclude is None else exclude
    out_dir = config.RUNS_DIR / example
    found = json.loads((out_dir / "discovery.json").read_text())

    all_files = "\n".join(Path(f["path"]).read_text() for f in found["files"])
    whole = build(example, "whole", exclude, attach_source)[0]
    strict = build(example, "strict", exclude, attach_source)[0]
    pruned, kept, excluded, natives, branches = build(example, "pruned", exclude, attach_source, overrides)
    (out_dir / "bundle_whole.txt").write_text(whole)
    (out_dir / "bundle_strict.txt").write_text(strict)
    (out_dir / "bundle.txt").write_text(pruned)

    result = {
        "example": example,
        "model_for_tokens": config.MODEL,
        "exclude": list(exclude),
        "overrides": overrides or {},
        "sizes": {
            "a_all_files": size(all_files, tokens),
            "b_whole_functions": size(whole, tokens),
            "c0_strict": size(strict, tokens),
            "c_pruned": size(pruned, tokens),
        },
        "kept_functions": kept,
        "excluded_functions": excluded,
        "branches": branches,
        "compiled_functions": [{k: v for k, v in n.items() if k != "source"} | {"source": bool(n["source"])}
                               for n in natives],
    }
    (out_dir / "prune.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    summary = prune(sys.argv[1])
    for label, s in summary["sizes"].items():
        print(f"{label:18} {s['lines']:7} lines {s['chars']:9} chars  tokens: {s['tokens']}")
    count = {}
    for b in summary["branches"]:
        count[(b["kind"], b["action"])] = count.get((b["kind"], b["action"]), 0) + 1
    print(f"{len(summary['kept_functions'])} functions kept, {len(summary['excluded_functions'])} excluded, "
          f"{len(summary['compiled_functions'])} compiled functions")
    print("never-run branches: " + ", ".join(f"{k} {a}: {n}" for (k, a), n in sorted(count.items())))
