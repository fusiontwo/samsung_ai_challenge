#!/usr/bin/env python3
"""Refactoring equivalence: every top-level definition of a base revision against the working tree, by AST.

For every Python file of `--base` (default golden/v1.3.5) under src/hermes, and every function, class and module-level
assignment in it, the working tree must hold a definition of the same name whose AST is identical (positions are
ignored, so moving it to another file is not a difference). Reported, one line each:

  CHANGED    name exists, but its AST differs from the base (a unified diff of the unparsed code follows)
  MISSING    no definition of that name anywhere under src/hermes any more
  BINDING    a global name the definition reads resolves to something else in its new module than in its base module
             (e.g. a moved function that now sees another `GiB`, or a module-level state dict that is no longer the
             same object). Resolution follows `import` / `from ... import` chains inside hermes; a definition is
             identified by its name and AST, so a moved definition resolves to itself
  EXPORT     the base module no longer binds the name at module level (old import paths break: re-export it)
  REBIND     a module-level name that a function rebinds with `global` is imported by another module (that importer
             would keep the old object)
  NEW        a top-level definition that the base does not have (helpers introduced by the refactor)
  STATEMENT  a module-level statement other than a definition, an import or the module docstring was added or
             removed (import-time side effects)
  IMPORT     `--import`: importing the base module path from the working tree fails, a name of the base module is not
             an attribute of it, or the attribute is not the object of the module that defines it (vLLM, torch,
             triton, FlashInfer and NVML are replaced by stubs, as in tests/characterization/plugin_inventory.py)
  DOCSTRING  the module docstring changed (informational)
  NOFUTURE   `--ignore-annotations`: a definition whose annotations changed lives in a module without
             `from __future__ import annotations` (there they are evaluated at import: not neutral)

Moved definitions are listed with -v. Exit status 1 if anything but DOCSTRING / NEW is reported.

  python scripts/dev/refactor_equiv.py [--base REV] [--import] [-v] [paths under src/hermes ...]
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
import subprocess
import symtable
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = "src/hermes"
INFO = ("DOCSTRING", "NEW")


def _git_files(rev: str) -> dict[str, str]:
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, SRC], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    out = {}
    for n in names:
        if n.endswith(".py"):
            out[n] = subprocess.run(["git", "show", f"{rev}:{n}"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout
    return out


def _tree_files() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted((ROOT / SRC).rglob("*.py"))
            if "__pycache__" not in p.parts}


def _modname(path: str) -> str:
    mod = path[len("src/"):-len(".py")].replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


_IGNORE_ANN = [False]


class _StripAnnotations(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node.returns = None
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_arg(self, node):
        node.annotation = None
        return node


def _dump(node) -> str:
    if _IGNORE_ANN[0]:
        node = _StripAnnotations().visit(copy.deepcopy(node))
    return ast.dump(node, include_attributes=False)


def _top_statements(tree):
    """Top-level statements, looking into module-level if / try blocks (conditional definitions and imports)."""
    for node in tree.body:
        yield node
        if isinstance(node, (ast.If, ast.Try)):
            for blk in (node.body, getattr(node, "orelse", []), getattr(node, "finalbody", []),
                        *[h.body for h in getattr(node, "handlers", [])]):
                for sub in blk:
                    yield sub


class Module:
    def __init__(self, path: str, text: str):
        self.path, self.text, self.name = path, text, _modname(path)
        self.tree = ast.parse(text)
        self.defs: dict[str, list] = {}        # name -> [node, ...] (functions, classes, assignments)
        self.binds: dict[str, list] = {}       # name -> [("def"|"assign"|"import", payload), ...]
        self.other: list[str] = []             # dumps of other module-level statements
        self.doc = ast.get_docstring(self.tree)
        self.future_annotations = any(isinstance(n, ast.ImportFrom) and n.module == "__future__"
                                      and any(a.name == "annotations" for a in n.names) for n in self.tree.body)
        for i, node in enumerate(_top_statements(self.tree)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defs.setdefault(node.name, []).append(node)
                self.binds.setdefault(node.name, []).append(("def", node.name, _dump(node)))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self.defs.setdefault(n.id, []).append(node)
                            self.binds.setdefault(n.id, []).append(("assign", n.id, _dump(node)))
            elif isinstance(node, ast.Import):
                for a in node.names:
                    bound = a.asname or a.name.split(".")[0]
                    self.binds.setdefault(bound, []).append(("module", a.name if a.asname else a.name.split(".")[0]))
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    pkg = self.name.split(".")
                    pkg = pkg[: len(pkg) - node.level + (1 if path.endswith("__init__.py") else 0)]
                    base = ".".join(pkg + ([node.module] if node.module else []))
                for a in node.names:
                    self.binds.setdefault(a.asname or a.name, []).append(("from", base, a.name))
            elif isinstance(node, (ast.If, ast.Try)):
                continue                        # their contents were yielded above
            elif i == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
                continue                        # module docstring
            elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                      and isinstance(node.value.value, str)):
                self.other.append(_dump(node))
        self.st = symtable.symtable(text, path, "exec")

    def global_reads(self, name: str) -> set[str]:
        """Global names that the function / class `name` (and everything nested in it) reads or rebinds."""
        out: set[str] = set()
        tables = [t for t in self.st.get_children() if t.get_name() == name]
        stack = list(tables)
        while stack:
            t = stack.pop()
            for s in t.get_symbols():
                if s.is_global() and (s.is_referenced() or s.is_assigned()):
                    out.add(s.get_name())
            stack += t.get_children()
        return out

    def global_rebinds(self) -> set[str]:
        out: set[str] = set()
        stack = list(self.st.get_children())
        while stack:
            t = stack.pop()
            for s in t.get_symbols():
                if s.is_declared_global() and s.is_assigned():
                    out.add(s.get_name())
            stack += t.get_children()
        return out


class Tree:
    def __init__(self, files: dict[str, str]):
        self.mods = {m.name: m for m in (Module(p, t) for p, t in files.items())}

    def resolve(self, mod: str, name: str, depth: int = 0):
        """Canonical identity of `name` as seen at module level of `mod` (follows imports inside hermes)."""
        m = self.mods.get(mod)
        if m is None or depth > 20:
            return ("external", mod, name)
        b = m.binds.get(name)
        if not b:
            return ("builtin-or-undefined", name)
        out = []
        for kind, *rest in b:
            if kind == "from":
                base, orig = rest
                if base in self.mods and orig in self.mods[base].binds:
                    out.append(self.resolve(base, orig, depth + 1))
                elif f"{base}.{orig}" in self.mods:
                    out.append(("module", f"{base}.{orig}"))
                else:
                    out.append(("external", base, orig))
            elif kind == "module":
                out.append(("module", rest[0]))
            else:
                out.append((kind, rest[0], hashlib.sha1(rest[1].encode()).hexdigest()[:12]))
        return tuple(out) if len(out) > 1 else out[0]


    def home(self, mod: str, name: str, depth: int = 0) -> str | None:
        """Module that defines `name` as seen from module `mod` (following `from ... import` inside hermes)."""
        m = self.mods.get(mod)
        if m is None or depth > 20 or name not in m.binds:
            return None
        for kind, *rest in m.binds[name]:
            if kind in ("def", "assign"):
                return mod
            if kind == "from" and rest[0] in self.mods:
                return self.home(rest[0], rest[1], depth + 1)
        return None


def _unparse(node) -> str:
    return ast.unparse(node)


def compare(base: Tree, new: Tree, only: list[str] | None, verbose: bool) -> list[tuple[str, str]]:
    rep: list[tuple[str, str]] = []
    new_index: dict[str, list] = {}
    for m in new.mods.values():
        for name, nodes in m.defs.items():
            for node in nodes:
                new_index.setdefault(name, []).append((m, node))
    base_names = {(m.name, n) for m in base.mods.values() for n in m.defs}
    for bm in sorted(base.mods.values(), key=lambda m: m.path):
        if only and not any(bm.path.startswith(o) for o in only):
            continue
        nm = new.mods.get(bm.name)
        if nm is not None and nm.doc != bm.doc:
            rep.append(("DOCSTRING", f"{bm.path}: module docstring changed"))
        if nm is not None:
            for d in sorted(set(bm.other) - set(nm.other)):
                rep.append(("STATEMENT", f"{bm.path}: module-level statement removed: {d[:160]}"))
        for name, nodes in sorted(bm.defs.items()):
            for node in nodes:
                dump = _dump(node)
                cands = new_index.get(name, [])
                same = [(m, n) for m, n in cands if _dump(n) == dump]
                if not same:
                    if not cands:
                        rep.append(("MISSING", f"{bm.path}: {name}"))
                    else:
                        m2, n2 = cands[0]
                        diff = "\n".join(difflib.unified_diff(_unparse(node).splitlines(), _unparse(n2).splitlines(),
                                                              f"{bm.path}:{name}", f"{m2.path}:{name}", lineterm=""))
                        rep.append(("CHANGED", f"{bm.path}: {name} -> {m2.path}\n{diff}"))
                    continue
                if _IGNORE_ANN[0]:
                    _IGNORE_ANN[0] = False
                    raw_same = any(_dump(n) == _dump(node) for m, n in same)
                    _IGNORE_ANN[0] = True
                    if not raw_same:
                        if not all(m.future_annotations for m, n in same) or not bm.future_annotations:
                            rep.append(("NOFUTURE", f"{bm.path}: {name}: annotations changed in a module without "
                                                    "`from __future__ import annotations` (evaluated at import)"))
                        elif verbose:
                            rep.append(("annotated", f"{bm.name}.{name}"))
                where = new.home(bm.name, name)
                home = next(((m, n) for m, n in same if m.name == bm.name), None) \
                    or next(((m, n) for m, n in same if m.name == where), None) or same[0]
                m2 = home[0]
                if verbose and m2.name != bm.name:
                    rep.append(("moved", f"{bm.name}.{name} -> {m2.name}"))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    for g in sorted(bm.global_reads(name)):
                        a, b = base.resolve(bm.name, g), new.resolve(m2.name, g)
                        if a != b:
                            rep.append(("BINDING", f"{bm.name}.{name} -> {m2.name}: global {g!r} was {a}, is {b}"))
            if nm is None or name not in nm.binds:
                rep.append(("EXPORT", f"{bm.name}: {name} no longer bound (old import path breaks)"))
    for m in new.mods.values():
        for g in m.global_rebinds():
            for other in new.mods.values():
                if other is m:
                    continue
                for kind, *rest in other.binds.get(g, []):
                    if kind == "from" and rest[0] == m.name:
                        rep.append(("REBIND", f"{m.name}.{g} is rebound with `global` and imported by {other.name}"))
        for name in m.defs:
            if (m.name, name) not in base_names and not any(name in bm.defs for bm in base.mods.values()):
                rep.append(("NEW", f"{m.name}.{name}"))
        bm = base.mods.get(m.name)
        if bm is not None:
            for d in sorted(set(m.other) - set(bm.other)):
                rep.append(("STATEMENT", f"{m.path}: module-level statement added: {d[:160]}"))
        elif m.other:
            for d in m.other:
                rep.append(("STATEMENT", f"{m.path} (new module): module-level statement: {d[:160]}"))
    return rep


_IMPORT_CHILD = r"""
import importlib, json, sys, types
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from tests.characterization import plugin_inventory as pi
sys.meta_path.insert(0, pi._StubFinder())
names = json.loads(sys.stdin.read())
out = []
for mod, (members, homes) in names.items():
    try:
        m = importlib.import_module(mod)
    except BaseException as e:
        out.append("%s: import failed: %s: %s" % (mod, type(e).__name__, e)); continue
    for n in members:
        if not hasattr(m, n):
            out.append("%s.%s: not an attribute" % (mod, n)); continue
        home = homes.get(n)
        if home and home != mod:
            try:
                h = importlib.import_module(home)
            except BaseException as e:
                out.append("%s: import failed: %s" % (home, e)); continue
            if getattr(h, n, object()) is not getattr(m, n):
                out.append("%s.%s is not %s.%s" % (mod, n, home, n))
json.dump(out, sys.stdout)
"""


def import_check(base: Tree, new: Tree, only) -> list[tuple[str, str]]:
    names = {}
    for bm in base.mods.values():
        if only and not any(bm.path.startswith(o) for o in only):
            continue
        homes = {n: new.home(bm.name, n) for n in bm.defs}
        names[bm.name] = [sorted(bm.defs), {n: h for n, h in homes.items() if h}]
    p = subprocess.run([sys.executable, "-c", _IMPORT_CHILD, str(ROOT / "src"), str(ROOT)], input=json.dumps(names),
                       capture_output=True, text=True, cwd=ROOT, env={"PATH": "/usr/bin:/bin"})
    if p.returncode != 0:
        return [("IMPORT", "import check failed to run:\n" + p.stderr[-3000:])]
    return [("IMPORT", x) for x in json.loads(p.stdout)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="golden/v1.3.5")
    ap.add_argument("--import", dest="do_import", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--ignore-annotations", action="store_true",
                    help="compare function signatures without their type annotations (neutral where the module has "
                         "`from __future__ import annotations`: annotations stay unevaluated strings)")
    ap.add_argument("paths", nargs="*")
    args = ap.parse_args(argv)
    _IGNORE_ANN[0] = args.ignore_annotations
    base, new = Tree(_git_files(args.base)), Tree(_tree_files())
    rep = compare(base, new, args.paths or None, args.verbose)
    if args.do_import:
        rep += import_check(base, new, args.paths or None)
    for kind, text in rep:
        print(f"{kind:9s} {text}")
    return 1 if any(k not in INFO + ("moved", "annotated") for k, _ in rep) else 0


if __name__ == "__main__":
    raise SystemExit(main())
