"""docs/evaluation/evaluator_parity_matrix.json: well-formed, one allowed status per item, evidence that exists."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "docs/evaluation/evaluator_parity_matrix.json"
STATUSES = {"EXACT", "VERIFIED_EQUIVALENT", "APPROXIMATE", "UNKNOWN"}


def test_matrix_items_have_one_allowed_status_and_existing_evidence():
    doc = json.loads(MATRIX.read_text())
    assert set(doc["status_meaning"]) == STATUSES
    assert set(doc["areas"]) == {"metric", "reference", "environment", "workload_distribution"}
    tests: dict[str, set[str]] = {}
    for area, items in doc["areas"].items():
        assert items, area
        for x in items:
            assert x["status"] in STATUSES and x["item"] and x["evidence"], x
            if x["status"] == "UNKNOWN":
                assert x["unpublished"], f"UNKNOWN without saying what is unpublished: {x['item']}"
            for ev in x["evidence"]:
                if ev.startswith("git:"):                  # git:<commit>:<path>: a file of another commit
                    _, rev, path = ev.split(" ")[0].split(":", 2)
                    git = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{rev}:{path}"],
                                         capture_output=True)
                    assert git.returncode == 0 or b"not a git repository" in git.stderr, ev
                    continue
                path = re.match(r"[^\s:]+", ev).group(0)
                assert (ROOT / path).exists(), ev
                if "::" in ev:
                    if path not in tests:
                        tree = ast.parse((ROOT / path).read_text())
                        tests[path] = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
                    assert ev.split("::")[1] in tests[path], ev
