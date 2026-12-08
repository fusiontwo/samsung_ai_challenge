"""Static guard (no GPU, no torch needed): every plain function called inside a @triton.jit kernel of src/hermes must
be defined or imported in that module. Triton resolves such names from the module globals only when the kernel is
first compiled, i.e. at the first real request on the GPU: 2026-12-08 a renamed helper (load_f32_masked) not imported
in seg_fa2.py turned SEG-FA2 off on the A100 at runtime while every CPU test passed."""
import ast
import builtins
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "hermes"
FILES = sorted(p for p in SRC.rglob("*.py") if "triton.jit" in p.read_text())


def _is_jit(fn):
    for d in fn.decorator_list:
        t = d.func if isinstance(d, ast.Call) else d
        if isinstance(t, ast.Attribute) and t.attr == "jit":
            return True
    return False


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_jit_kernels_call_only_known_names(path):
    tree = ast.parse(path.read_text())
    known = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            known.add(node.name)
        elif isinstance(node, ast.Import):
            known.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            known.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Assign):
            known.update(t.id for t in node.targets if isinstance(t, ast.Name))
    missing = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and _is_jit(n)]:
        local = {a.arg for a in fn.args.args} | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)
                                                and isinstance(n.ctx, ast.Store)}
        for c in ast.walk(fn):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name):
                if c.func.id not in known and c.func.id not in local:
                    missing.append(f"{fn.name} calls {c.func.id}")
    assert not missing, missing
