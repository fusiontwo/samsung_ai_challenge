#!/usr/bin/env python3
"""Characterisation of the vLLM plugin (`hermes.engine.vllm_plugin:register`) without vLLM, torch or a GPU.

Two inventories, both independent of the file a definition lives in (so a refactor that moves code keeps them
byte-identical, and anything else shows up as a difference):

1. `env`: every environment variable the shipped Python sources (src/hermes) touch, from the AST: name, role (read /
   set / mention), default, the expression that parses it and the function it is in ("<module>" = read at import).
2. `register`: what `register()` does for the environment of every config the launcher accepts, plus a few
   diagnostic and research environments: the ordered list of patches (attribute assignments on vLLM classes and
   modules: target <- qualified name of the replacement) interleaved with the lines it logs, and the option
   constants (UPPERCASE scalars of the hermes modules) that differ from their defaults in that environment
   (`defaults`: every hermes module imported with no HERMES_* variable set). vLLM, torch, triton and FlashInfer are
   replaced by recording stubs in a child process.

What this does NOT show: that a patch still fits the real vLLM 0.34 classes, anything the patched functions do when
they run (tensors, kernels, CUDA graphs), and the order of patches that are applied lazily at run time.

  python tests/characterization/plugin_inventory.py --check | --write
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.abc
import importlib.machinery
import json
import linecache
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "plugin_inventory.json"
PRODUCTION = "configs/production/submission.yaml"

# ----------------------------------------------------------------------------------------------------------------
# 1. environment variables in the sources (AST)
# ----------------------------------------------------------------------------------------------------------------
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)+$")
ENV_PREFIXES = ("HERMES_", "VLLM_", "HF_", "TRANSFORMERS_", "TRITON_", "PYTORCH_", "CUDA_", "XDG_")
ENV_PLAIN = {"MODEL_PATH", "SERVED_MODEL_NAME", "PORT", "HOME", "DO_NOT_TRACK"}
ENV_DICT_NAMES = {"env", "environ"}          # local names that hold an environment mapping in src/hermes
_CONVERTERS = {"int", "float", "str", "bool", "max", "min", "set", "len", "abs"}


def _looks_like_env(s) -> bool:
    return isinstance(s, str) and bool(ENV_NAME.match(s)) and (s.startswith(ENV_PREFIXES) or s in ENV_PLAIN)


def _is_environ(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ" and isinstance(node.value, ast.Name)
            and node.value.id == "os") or (isinstance(node, ast.Name) and node.id in ENV_DICT_NAMES)


def _const_str(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


class _EnvScan(ast.NodeVisitor):
    def __init__(self, rel: str, tree: ast.AST):
        self.rel, self.out, self.scope, self.seen = rel, [], [], set()
        self.parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

    def _parser(self, node):
        """The expression that turns the raw value into the option: climb through conversions and comparisons."""
        cur = node
        while True:
            p = self.parent.get(cur)
            if isinstance(p, (ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp)):
                cur = p
            elif isinstance(p, ast.IfExp) and p.test is cur:
                cur = p
            elif isinstance(p, ast.Attribute) and p.value is cur:
                cur = p
            elif isinstance(p, ast.Subscript) and p.value is cur:
                cur = p
            elif isinstance(p, ast.Call) and (p.func is cur or (isinstance(p.func, ast.Name)
                                                                 and p.func.id in _CONVERTERS and cur in p.args)):
                cur = p
            else:
                return cur

    def _add(self, node, name, role, default=None, has_default=False):
        self.seen.add(id(node))
        rec = {"name": name, "role": role, "file": self.rel, "line": node.lineno,
               "scope": ".".join(self.scope) or "<module>"}
        if role == "read":
            rec["default"] = default if has_default else None
            rec["has_default"] = has_default
            top = self._parser(node)
            rec["parser"] = ast.unparse(top)
            stmt = self.parent.get(top)
            if not self.scope and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name) and stmt.value is top:
                rec["option"] = stmt.targets[0].id            # module constant that holds the parsed value
        self.out.append(rec)

    def visit_FunctionDef(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and node.args and _const_str(node.args[0]) is not None:
            name = _const_str(node.args[0])
            is_getenv = f.attr == "getenv" and isinstance(f.value, ast.Name) and f.value.id == "os"
            if (f.attr in ("get", "pop") and _is_environ(f.value)) or is_getenv:
                if len(node.args) > 1:
                    d = node.args[1]
                    self._add(node, name, "read", d.value if isinstance(d, ast.Constant) else ast.unparse(d), True)
                else:
                    self._add(node, name, "read")
                self.seen.add(id(node.args[0]))
            elif f.attr == "setdefault" and _is_environ(f.value):
                self._add(node, name, "set")
                self.seen.add(id(node.args[0]))
        self.generic_visit(node)

    def visit_Subscript(self, node):
        name = _const_str(node.slice)
        if name is not None and _is_environ(node.value):
            self._add(node, name, "read" if isinstance(node.ctx, ast.Load) else "set")
            self.seen.add(id(node.slice))
        self.generic_visit(node)

    def visit_Compare(self, node):
        name = _const_str(node.left)
        if name is not None and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
                and _is_environ(node.comparators[0]):
            self._add(node, name, "read")
            self.seen.add(id(node.left))
        self.generic_visit(node)

    def visit_Dict(self, node):
        for k in node.keys:
            if k is not None and _looks_like_env(_const_str(k)):
                self._add(k, k.value, "set")
        self.generic_visit(node)

    def visit_Constant(self, node):
        if id(node) not in self.seen and _looks_like_env(node.value):
            self._add(node, node.value, "mention")


def scan_env(src: Path = SRC) -> list[dict]:
    """Every environment-variable occurrence in the Python sources under `src`, with its location."""
    out = []
    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text())
        sc = _EnvScan(str(path.relative_to(ROOT)), tree)
        sc.visit(tree)
        out += sc.out
    return out


def env_inventory(occ: list[dict] | None = None) -> dict:
    """Location-free form: name -> sorted unique uses."""
    inv: dict = {}
    for o in scan_env() if occ is None else occ:
        use = {k: v for k, v in o.items() if k not in ("name", "file", "line")}
        uses = inv.setdefault(o["name"], [])
        if use not in uses:
            uses.append(use)
    return {k: sorted(v, key=lambda u: json.dumps(u, sort_keys=True)) for k, v in sorted(inv.items())}


# ----------------------------------------------------------------------------------------------------------------
# 2. register() under recording stubs (child process)
# ----------------------------------------------------------------------------------------------------------------
STUB_ROOTS = ("vllm", "torch", "triton", "flashinfer", "flash_attn", "pynvml")
EVENTS: list = []
# Originals whose SOURCE the plugin inspects before it patches them (the v0.34 anchors it insists on).
_ANCHORED = {
    "vllm.renderers.base.BaseRenderer._tokenize_prompt":
        "def _tokenize_prompt(self, prompt, params):\n"
        "    kwargs = params.get_encode_kwargs()\n"
        "    return self._build_tokens_prompt(tokenizer(prompt[\"prompt\"], **kwargs), prompt)\n",
    "vllm.third_party.flash_linear_attention.ops.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode":
        "def fused_recurrent_gated_delta_rule_packed_decode(*args, **kwargs):\n"
        "    if args:\n"
        "        BV = 4\n"
        "    num_stages = 3\n",
}


def _describe(value) -> str:
    if isinstance(value, type):
        return "class " + value.__qualname__
    if callable(value) and hasattr(value, "__qualname__"):
        return value.__qualname__
    if isinstance(value, (bool, int, float, str, type(None))):
        return repr(value)
    return type(value).__name__


def _anchored(path: str):
    src = _ANCHORED[path]
    fname = "<stub source %s>" % path
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns: dict = {}
    exec(compile(src, fname, "exec"), ns)       # noqa: S102 - fixed text above
    return next(v for v in ns.values() if isinstance(v, types.FunctionType))


def _child(path: str, name: str):
    full = f"{path}.{name}"
    if full in _ANCHORED:
        return _anchored(full)
    if name[:1].isupper():
        return _StubMeta(name, (), {"__stub_path__": full, "__module__": path})
    return StubValue(full)


def _hidden(name: str) -> bool:
    return name.startswith("__") or name.startswith("_hermes")


class _StubMeta(type):
    """A vLLM / torch class: unknown attributes exist (as stubs), assignments are recorded."""

    def __getattr__(cls, name):
        if _hidden(name):
            raise AttributeError(name)
        v = _child(cls.__stub_path__, name)
        type.__setattr__(cls, name, v)
        return v

    def __setattr__(cls, name, value):
        if not name.startswith("_hermes"):               # __init__ and other dunder methods ARE patches
            EVENTS.append(["patch", f"{cls.__stub_path__}.{name}", _describe(value)])
        type.__setattr__(cls, name, value)


class StubValue:
    """A function, constant or sub-namespace of a stubbed package: callable, with attributes, repr = its path."""

    def __init__(self, path: str):
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name):
        if _hidden(name):
            raise AttributeError(name)
        v = _child(self._path, name)
        object.__setattr__(self, name, v)
        return v

    def __setattr__(self, name, value):
        if not _hidden(name):
            EVENTS.append(["patch", f"{self._path}.{name}", _describe(value)])
        object.__setattr__(self, name, value)

    def __call__(self, *a, **k):
        return StubValue(self._path + "()")

    def __repr__(self):
        return "<stub %s>" % self._path

    def __iter__(self):
        return iter(())

    def __getitem__(self, item):
        return StubValue(f"{self._path}[]")


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if _hidden(name):
            raise AttributeError(name)
        v = _child(self.__name__, name)
        types.ModuleType.__setattr__(self, name, v)
        return v

    def __setattr__(self, name, value):
        if not _hidden(name) and not isinstance(value, types.ModuleType):
            EVENTS.append(["patch", f"{self.__name__}.{name}", _describe(value)])
        types.ModuleType.__setattr__(self, name, value)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in STUB_ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        types.ModuleType.__setattr__(m, "__file__", "<stub %s>" % spec.name)
        types.ModuleType.__setattr__(m, "__path__", [])
        return m

    def exec_module(self, module):
        pass


class _Stderr:
    """Collects the plugin's log lines in order with the patches."""

    def __init__(self):
        self.buf = ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            EVENTS.append(["log", re.sub(r"\(pid \d+\)", "(pid N)", line)])
        return len(s)

    def flush(self):
        pass


def _purge():
    for n in [n for n in sys.modules if n.split(".")[0] in STUB_ROOTS + ("hermes",)]:
        del sys.modules[n]


def _constants() -> dict:
    out = {}
    for n, m in sorted(sys.modules.items()):
        if n.split(".")[0] == "hermes" and m is not None:
            for k, v in sorted(vars(m).items()):
                if k.isupper() and not k.startswith("_") and isinstance(v, (bool, int, float, str)):
                    out[f"{n}.{k}"] = v
    return out


def trace_register(env: dict) -> dict:
    """Run register() once in THIS process for `env` (child process only: it replaces sys.modules entries)."""
    _purge()
    del EVENTS[:]
    saved_env, saved_err = dict(os.environ), sys.stderr
    os.environ.clear()
    os.environ.update({"PATH": saved_env.get("PATH", "/usr/bin:/bin"), **env})
    sys.stderr = _Stderr()
    err = None
    try:
        plugin = importlib.import_module("hermes.engine.vllm_plugin")
        plugin.register()
        again = len(EVENTS)
        plugin.register()                              # idempotent: a second call adds nothing
        if len(EVENTS) != again:
            EVENTS.append(["log", "SECOND register() CALL DID SOMETHING"])
    except BaseException as e:  # noqa: BLE001 - the failure is the snapshot
        err = "%s: %s" % (type(e).__name__, e)
    finally:
        sys.stderr = saved_err
        os.environ.clear()
        os.environ.update(saved_env)
    rec = {"events": [list(e) for e in EVENTS], "constants": _constants()}
    if err:
        rec["raised"] = err
    return rec


def default_constants() -> dict:
    """Option constants of every hermes module imported with no HERMES_* variable set (child process only)."""
    import pkgutil
    _purge()
    del EVENTS[:]
    saved_env, saved_err = dict(os.environ), sys.stderr
    os.environ.clear()
    os.environ["PATH"] = saved_env.get("PATH", "/usr/bin:/bin")
    sys.stderr = _Stderr()
    failed = {}
    try:
        pkg = importlib.import_module("hermes")
        for info in pkgutil.walk_packages(pkg.__path__, "hermes."):
            try:
                importlib.import_module(info.name)
            except BaseException as e:  # noqa: BLE001
                failed[info.name] = "%s: %s" % (type(e).__name__, e)
        return {"constants": _constants(), "import_failed": failed}
    finally:
        sys.stderr = saved_err
        os.environ.clear()
        os.environ.update(saved_env)


def _worker() -> int:
    sys.path[:0] = [str(SRC), str(ROOT)]
    sys.meta_path.insert(0, _StubFinder())
    cases = json.load(sys.stdin)
    defaults = default_constants()
    base = defaults["constants"]
    out = {}
    for name, env in cases.items():
        rec = trace_register(env)
        # only what the environment changed (a module that register() did not import contributes nothing)
        rec["constants"] = {k: v for k, v in rec["constants"].items() if k not in base or base[k] != v
                            or type(base[k]) is not type(v)}
        out[name] = rec
    json.dump({"defaults": defaults, "traces": out}, sys.stdout)
    return 0


def plugin_env(exec_env: dict) -> dict:
    """The part of a launcher environment the plugin can see a difference in."""
    return {k: v for k, v in exec_env.items() if k.startswith(("HERMES_", "VLLM_"))}


def register_cases() -> dict:
    """name -> environment: every accepted config as the launcher would start it, and a few extra environments."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import launcher_snapshot as ls
    launch = ls._launch()
    cases = {}
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        for path in ls._config_files():
            with tempfile.TemporaryDirectory() as tmp:
                rec = ls._Run(launch, ls.HOSTS[ls.DEFAULT_HOST], tmp).run(path)
            if "exec" in rec:
                cases[path] = plugin_env(rec["exec"]["env"])
    finally:
        os.chdir(old)
    prod = cases[PRODUCTION]
    cases.update({
        "extra/no_flags": {},
        "extra/production_prewarm_child": {**prod, "HERMES_JIT_PREWARM": "1", "HERMES_JIT_PREWARM_MARKER": "/c/.m"},
        "extra/production_traces": {**prod, "HERMES_STEP_TRACE": "2", "HERMES_SCHED_PROF": "1",
                                    "HERMES_STREAM_TRACE": "1", "HERMES_MEM_TRACE_S": "1", "HERMES_SLO_TRACE": "1"},
        "extra/production_step_prof": {**prod, "HERMES_STEP_PROF": "40", "HERMES_SCHED_PROF": "2",
                                       "HERMES_STEP_TRACE": "1"},
        "extra/production_mtpw": {**prod, "HERMES_MTP_W": "2176", "HERMES_MTP_VOCAB": "98304"},
        "extra/production_final_layer_rows": {**prod, "HERMES_FINAL_LAYER_ROWS": "1"},
        "extra/production_device_cap": {**prod, "HERMES_DEVICE_CAP_GIB": "23.9", "HERMES_NONTORCH_RESERVE_GIB": "0.5",
                                        "HERMES_PREEXISTING_USED_BYTES": "0"},
        "extra/research_flags": {"HERMES_KV_K_SCALES": "3:0.0625,7:0.125", "HERMES_KV_FAKEQUANT": "kv:fp8",
                                 "HERMES_GDN_TUNE_T": "7616", "HERMES_GDN_FI_SM80": "1",
                                 "HERMES_EMBED_ON_CPU": "uva", "HERMES_READY_RESERVE": "1"},
        "extra/embed_flag_1": {"HERMES_EMBED_ON_CPU": "1"},
    })
    return cases


def trace_all(cases: dict) -> dict:
    """Distinct environments are traced once (the plugin echoes HERMES_CONFIG_NAME nowhere): `configs` maps every
    case to the id of its environment, `traces` holds one record per id."""
    import hashlib
    ids, todo = {}, {}
    for name, env in cases.items():
        key = json.dumps({k: v for k, v in env.items() if k != "HERMES_CONFIG_NAME"}, sort_keys=True)
        ids[name] = hashlib.sha1(key.encode()).hexdigest()[:12]
        todo.setdefault(ids[name], env)
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"], input=json.dumps(todo),
                       capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError("plugin inventory worker failed:\n" + p.stderr[-4000:])
    res = json.loads(p.stdout)
    return {"defaults": res["defaults"], "configs": dict(sorted(ids.items())),
            "traces": dict(sorted(res["traces"].items()))}


def build() -> dict:
    cases = register_cases()
    return json.loads(json.dumps({
        "meta": {"what": "plugin characterisation, see tests/characterization/plugin_inventory.py",
                 "stub_roots": list(STUB_ROOTS)},
        "env": env_inventory(),
        "register_env": {n: e for n, e in cases.items() if n.startswith("extra/")},
        "register": trace_all(cases),
    }))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        return _worker()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import launcher_snapshot as ls
    snap = build()
    if args.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(ls.dumps(snap))
        print(f"wrote {FIXTURE.relative_to(ROOT)} ({len(snap['env'])} variables, "
              f"{len(snap['register']['traces'])} distinct environments)")
        return 0
    d = ls.diff(json.loads(FIXTURE.read_text()), snap)
    print("\n".join(d) if d else "plugin inventory: identical")
    return 1 if d else 0


if __name__ == "__main__":
    raise SystemExit(main())
