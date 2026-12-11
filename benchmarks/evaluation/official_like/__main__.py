"""Official-like evaluation of result directories (official output format).

  python -m benchmarks.evaluation.official_like evaluate CAND_DIR --ref REF_DIR [--json OUT]
  python -m benchmarks.evaluation.official_like check DIR [DIR ...] [--tokenizer MODEL_DIR]

`evaluate` prints three separate parts: (1) what the official client reported for the candidate, (2) OUR reading
of the validity rules against the reference (an assumption: the public client has none of it), (3) internal
reference-sensitivity diagnostics. `check` re-derives what the files allow (rundir.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import rundir, sensitivity, validity


def _evaluate(a: argparse.Namespace) -> int:
    cand, ref = validity.load_run_dir(a.candidate), validity.load_run_dir(a.ref)
    v = validity.evaluate(cand, ref)
    scaling = sensitivity.reference_scaling(cand, ref)
    exposure = sensitivity.rounding_exposure(cand, ref)
    summary = json.loads((Path(a.candidate) / "summary.json").read_text())["overall"]
    doc = {"official_client_reported": summary, "validity_ASSUMPTION": v.to_dict(),
           "internal_reference_sensitivity": {"scaling": scaling, "rounding_exposure": exposure}}
    if a.json:
        Path(a.json).write_text(json.dumps(doc, indent=1) + "\n")
    print("== 1. official client, as reported (summary.json overall) ==")
    print("  " + json.dumps(summary))
    print("== 2. validity: OUR ASSUMPTION, not the official verdict ==")
    print(f"  verdict {v.verdict} | raw QPS {v.raw_qps} | valid QPS {v.valid_qps} | errors {v.num_errors}")
    print("  checks " + " ".join(f"{k}={c.value}" for k, c in v.checks.items()))
    for what, ids in (("not run by the candidate", v.missing_in_candidate),
                      ("without reference entry", v.without_reference),
                      ("other prompt under the same id (input tokens differ)", v.prompt_mismatch)):
        if ids:
            print(f"  request set: {len(ids)} {what}: {', '.join(ids[:8])}{' ...' if len(ids) > 8 else ''}")
    s, acc = v.slo, v.accuracy
    print(f"  SLO joint {s.joint_pass}/{s.num_requests} (fail {s.joint_fail}, undetermined {s.joint_undetermined}) | "
          f"worst TTFT {s.worst_ttft_ratio} ({s.worst_ttft_id}) | worst TPOT {s.worst_tpot_ratio} ({s.worst_tpot_id})")
    print(f"  accuracy ratio of means {acc.ratio_of_means} (verdict) | mean of ratios {acc.mean_of_ratios} "
          f"(reported only, {acc.mean_of_ratios_requests} requests) | min request ratio {acc.min_request_ratio} "
          f"({acc.min_request_ratio_id})")
    for rid, rv in v.requests.items():
        if rv.slo is not validity.Check.PASS or rv.accuracy is not validity.Check.PASS:
            print(f"    {rid}: ttft {rv.ttft.value} tpot {rv.tpot.value} accuracy {rv.accuracy.value} | "
                  + "; ".join(rv.notes))
    print("== 3. INTERNAL ONLY: reference sensitivity (reference x m, both metrics) ==")
    for m, row in scaling["both"].items():
        print(f"  x{m}: joint {row['joint_pass']}/{row['num_requests']} fail {row['joint_fail']} "
              f"undetermined {row['joint_undetermined']} | worst TTFT {row['worst_ttft_ratio']} "
              f"TPOT {row['worst_tpot_ratio']}")
    print(f"  passes that depend on the client's 0.1 ms rounding: {exposure['exposed_requests']} requests "
          + ", ".join(f"{e['id']}:{e['metric']}" for e in exposure["exposed"]))
    return 0 if v.verdict == "VALID" else 1


def _check(a: argparse.Namespace) -> int:
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer           # only for this option
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    bad = 0
    for d in a.dirs:
        res = rundir.check_run_dir(d, tok)
        bad += bool(res["findings"])
        print(f"{d}: {res['requests']} requests, checked {res['checked']}, {len(res['findings'])} findings")
        for f in res["findings"]:
            print("   " + f)
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="official_like", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("candidate")
    e.add_argument("--ref", required=True, help="reference run of the SAME requests (each alone and cold)")
    e.add_argument("--json")
    e.set_defaults(fn=_evaluate)
    c = sub.add_parser("check")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--tokenizer")
    c.set_defaults(fn=_check)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
