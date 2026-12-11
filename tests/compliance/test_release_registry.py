"""The release registry is well formed and the golden release stays pinned (no GPU, no network, no docker)."""
import hashlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
REG = json.loads((ROOT / "docs/release/RELEASE_REGISTRY.json").read_text())
BY_ID = {r["id"]: r for r in REG["releases"]}

# The first release that passed the official evaluation. These values are facts of a pushed image: a change here is
# never a refactor. To register a NEW golden release add an entry; do not edit these constants to make a test pass.
GOLDEN_ID = "v1.3.5"
GOLDEN_GIT = "35de7caa046d20f328b28ffcdb9b0416fcb4aa04"
GOLDEN_IMAGE = "sha256:31a9730ea49e182e3c1d27eb602804d57a9de3550baad97159786fb61b77e5bb"
GOLDEN_CONFIG_SHA256 = "db048aa4a16bac9ffaeed0c39f8375794ee81ca867f1a0e15e3600452520016a"
GOLDEN_SOURCE_TREE = "d3f3954b0f622b5d98a73bd9ab6fa86fc47d5fc274c0a2f6c7d81c68d086358f"

OFFICIAL_STATUSES = {"PASSED", "FAILED", "NOT SUBMITTED", "NO RESULT ON RECORD", "PENDING"}


def test_ids_are_unique_and_kinds_known():
    ids = [r["id"] for r in REG["releases"]]
    assert len(ids) == len(set(ids))
    assert {r["kind"] for r in REG["releases"]} <= {"submission", "candidate"}


@pytest.mark.parametrize("rel", REG["releases"], ids=lambda r: r["id"])
def test_entry_keeps_official_local_and_model_apart(rel):
    assert rel["official"]["status"] in OFFICIAL_STATUSES
    if rel["kind"] == "candidate":
        assert rel["pushed"] is None and rel["official"]["status"] == "NOT SUBMITTED"
        assert rel["official"]["qps"] is None, "a candidate has no official number"
    if rel["official"]["status"] in ("NOT SUBMITTED", "NO RESULT ON RECORD", "PENDING"):
        assert rel["official"]["qps"] is None
    if rel["official"]["status"] in ("PASSED", "FAILED"):
        assert rel["official"].get("source"), "an official result names where it came from"
    assert "rollback_target" in rel and "known_issues" in rel and "optimizations" in rel


def test_golden_release_is_pinned():
    assert REG["golden"] == GOLDEN_ID
    g = BY_ID[GOLDEN_ID]
    assert g.get("golden") is True
    assert g["git"] == GOLDEN_GIT
    assert g["image_digest"] == GOLDEN_IMAGE
    assert g["config_sha256"] == GOLDEN_CONFIG_SHA256
    assert g["source_tree_sha256"] == GOLDEN_SOURCE_TREE
    assert g["official"]["status"] == "PASSED" and g["official"]["qps"] == 0.045


def test_golden_config_archive_is_byte_identical():
    cfg = ROOT / BY_ID[GOLDEN_ID]["config"]
    assert hashlib.sha256(cfg.read_bytes()).hexdigest() == GOLDEN_CONFIG_SHA256


def test_golden_manifest_agrees_with_registry():
    m = json.loads((ROOT / BY_ID[GOLDEN_ID]["manifest"]).read_text())
    assert m["identity_verdict"] == "PASS"
    assert m["image"]["id"] == GOLDEN_IMAGE
    assert m["git"]["rev"] == GOLDEN_GIT and m["git"]["label_matches_rev"]
    assert m["remote"]["index_digest"] == GOLDEN_IMAGE
    assert m["identity_checks"]["git_source_tree_sha256"] == GOLDEN_SOURCE_TREE
    assert m["identity_checks"]["installed_package_equals_git"] and m["identity_checks"]["production_config_equals_git"]
    assert m["build"]["git_sha256:configs/production/submission.yaml"] == GOLDEN_CONFIG_SHA256


def test_only_one_golden():
    assert [r["id"] for r in REG["releases"] if r.get("golden")] == [GOLDEN_ID]
