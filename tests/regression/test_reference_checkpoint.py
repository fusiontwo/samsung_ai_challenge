"""A reference run on another checkpoint (or with no recorded checkpoint) is not a reference: final_run_gate's
`reference` check needs the same model_revision in both provenance files (ported 2026-12-12 from the release branch,
research/hx-final-1211 db09554), and the per-request CSV carries the joint SLO at 1.0 / 0.9 / 0.8 / 0.7 x 10."""
import csv
import json

import pytest

import detector_lib as dl


@pytest.mark.parametrize("ref_rev", ["other-checkpoint", None])
def test_reference_on_another_or_unknown_checkpoint_fails(tmp_path, ref_rev):
    c, r = dl.release_pair(tmp_path, seed=7)
    p = json.loads((r / "provenance.json").read_text())
    p["model_revision"] = ref_rev
    (r / "provenance.json").write_text(json.dumps(p))
    g = dl.final_gate(c, r)
    assert g["verdict"] == "FAIL"
    assert [k for k, v in g["checks"].items() if v == "FAIL"] == ["reference"], g["checks"]


def test_requests_csv_has_one_row_per_reference_request(tmp_path):
    c, r = dl.release_pair(tmp_path, seed=8, n=9)
    out = tmp_path / "req.csv"
    g = dl.gate_module().evaluate(c, r, dl.IMAGE_ID, True, out)
    rows = list(csv.DictReader(out.open()))
    assert g["verdict"] == "PASS" and len(rows) == 9
    assert all(row["joint_1x"] == "True" for row in rows)
