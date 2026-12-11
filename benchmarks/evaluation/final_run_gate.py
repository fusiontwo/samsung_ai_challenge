"""Evaluate a release-image run against the same pod's actual cold BF16/BF16 proxy."""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

import artifact_check
import gates
import slo_eval


def read(run: Path, name: str):
    return json.loads((run / name).read_text())


def evaluate(candidate: Path, reference: Path, image_id: str, cold: bool) -> dict:
    cand_p, ref_p = (read(p, "provenance.json") for p in (candidate, reference))
    cand, ref = (gates.load_run(p) for p in (candidate, reference))
    ref_cmd = shlex.split(ref_p["server_cmd"])
    ref_memory = ref_p.get("memory_plan") or {}
    ref_client = ref_p.get("client", "")
    same_device = (cand_p.get("gpu") == ref_p.get("gpu") and "A100" in (cand_p.get("gpu") or "")
                   and cand_p.get("host") and cand_p["host"] == ref_p.get("host"))
    bf16_cold = (ref_p.get("config_name") == "ref-bf16-uncapped-cold" and "--disable-prefix-caching" in ref_cmd
                 and "--dtype" in ref_cmd and ref_cmd[ref_cmd.index("--dtype") + 1] == "bfloat16"
                 and "--kv-cache-dtype" in ref_cmd and ref_cmd[ref_cmd.index("--kv-cache-dtype") + 1] == "auto"
                 and "cap_GiB" in ref_memory and ref_memory["cap_GiB"] is None)
    sequential = ref_client == "single" or (
        ref_client.startswith("stress:") and "--arrival closed" in ref_client and "--concurrency 1" in ref_client
    )
    identity = slo_eval.request_set(cand, ref)
    identical = (bool(cand["reqs"]) and cand["reqs"].keys() == ref["reqs"].keys()
                 and identity["status"] in ("same", "same_length") and identity["compared"] == len(cand["reqs"]))
    art = artifact_check.check(cand_p, image_id)
    jit = read(candidate, "jit_cache.json")
    dev_peak = (cand.get("mem") or {}).get("peak_device_used_GiB")
    official = gates.evaluate(cand, ref, ref, gates.OFFICIAL)
    internal = gates.evaluate(cand, ref, ref, gates.INTERNAL)
    latency = slo_eval.against(cand, ref)
    sensitivity = latency["sensitivity"]["both"]
    checks = {
        "reference": bool(same_device and bf16_cold and sequential and identical
                          and all(not r.get("error") and r.get("score") is not None for r in ref["reqs"].values())),
        "artifact": art["ok"] and not cand_p.get("overlay_site_drift"),
        "cold_start": not cold or cand_p.get("cache_state") == "cold",
        "features": official["measures_its_config"] is True,
        "errors": official["checks"]["errors"],
        "accuracy_official": official["checks"]["mean_accuracy"] and official["checks"]["min_accuracy"],
        "accuracy_internal": internal["checks"]["mean_accuracy"] and internal["checks"]["min_accuracy"],
        "slo_official": official["checks"]["slo"],
        "slo_internal_7x": internal["checks"]["slo"],
        "sensitivity_0.8x": sensitivity["0.8"]["pass"],
        "memory_official": dev_peak is not None and dev_peak <= gates.OFFICIAL["mem_cap_gib"],
        "memory_internal": dev_peak is not None and dev_peak <= gates.INTERNAL["mem_cap_gib"],
        "runtime_triton_jit": isinstance(jit.get("at_ready"), int) and jit["at_ready"] == jit.get("at_end"),
    }
    return {"candidate": str(candidate), "reference": str(reference), "image": image_id,
            "gpu": cand_p.get("gpu"), "checks": {k: "PASS" if v else "FAIL" for k, v in checks.items()},
            "verdict": "PASS" if all(checks.values()) else "FAIL", "official": official, "internal": internal,
            "artifact": art, "peak_device_GiB": dev_peak, "sensitivity": sensitivity}


SUITE = {
    "release-official": "release-ref",
    "release-burst": "release-ref",
    "release-burst-repeat": "release-ref",
    "release-returning": "release-ref",
    "release-no-reuse": "release-no-reuse-ref",
    "release-holdout": "release-holdout-ref",
}


def check_run(candidate: Path, reference: Path, image_id: str, cold: bool) -> dict:
    try:
        return evaluate(candidate, reference, image_id, cold)
    except (OSError, ValueError, KeyError) as e:
        return {"verdict": "NOT MEASURED", "error": str(e)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path, nargs="?")
    p.add_argument("reference", type=Path, nargs="?")
    p.add_argument("--image-id", required=True)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--suite", type=Path)
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args()
    if a.suite:
        if a.candidate or a.reference or a.cold:
            p.error("--suite uses the fixed workload and cold-start requirements")
        runs = {name: check_run(a.suite / name, a.suite / reference, a.image_id, name == "release-official")
                for name, reference in SUITE.items()}
        record = {"verdict": "PASS" if all(r["verdict"] == "PASS" for r in runs.values()) else "FAIL",
                  "image": a.image_id, "runs": runs}
        for name, run in runs.items():
            print(name, run["verdict"], " ".join(k for k, v in run.get("checks", {}).items() if v == "FAIL"))
    else:
        if not a.candidate or not a.reference:
            p.error("provide the candidate and reference directories or --suite")
        record = check_run(a.candidate, a.reference, a.image_id, a.cold)
    a.json.write_text(json.dumps(record, indent=2) + "\n")
    print(record["verdict"], " ".join(f"{k}={v}" for k, v in record.get("checks", {}).items()), record.get("error", ""))
    return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
