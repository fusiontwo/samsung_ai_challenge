"""Candidate choice from a session ledger by a fixed rule (used by the queue scripts; no hand picking).

usage: lib_pick.py [--by-qps] SESSION_DIR name [name ...] -> prints "name qps verdict" of the best arm ("" 0 NONE)

Per arm (W03 run with gates against the SXM4 reference `w03cold` and the same-pod reference `w03cold-pcie`):
  valid    same-pod gate VALID, or its only failure is `memory` AND the sampler attributes the excess to a foreign
           process (gpu_mem.json foreign_events non-empty, peak without them <= 24 GiB)              -> "VALID-xf"
  robust   the arm's own peak (without foreign events) + 0.414 GiB (the host's periodic foreign blip) <= 24 GiB
  viol     SLO violations under the SXM4 reference + under the same-pod reference
Order: valid, robust, fewest violations, highest QPS (--by-qps: valid, highest QPS). Both raw gate verdicts stay in
the ledger untouched. An arm whose run dir says `features_active.json` verdict MISMATCH is skipped.
"""
import json
import pathlib
import re
import sys

BLIP = 0.414


def arms(session, names):
    d = pathlib.Path(session)
    g = {}
    for line in open(d / "ledger.tsv"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 7 or f[1] != "gate" or f[2] not in names or f[5] != "GATED":
            continue
        m = re.search(r"failed=(\S+) qps ([0-9.]+) .* viol (\d+)", f[6])
        if m:
            g.setdefault(f[2], {})[f[3]] = (f[4], m.group(1), float(m.group(2)), int(m.group(3)))
    out = []
    for n in names:
        p, s = g.get(n, {}).get("w03cold-pcie"), g.get(n, {}).get("w03cold")
        if not p:
            continue
        try:        # an arm that ran without a feature its config requested is not a measurement of that config
            fa = json.loads((d / n / "features_active.json").read_text())
            if fa.get("verdict") == "MISMATCH":
                print(f"# {n}: skipped, features MISMATCH ({','.join(x['flag'] for x in fa['not_active'])})",
                      file=sys.stderr)
                continue
        except (OSError, ValueError, KeyError):
            pass    # no record (runs before 2026-12-10): unchanged behaviour
        try:
            mem = json.loads((d / n / "gpu_mem.json").read_text())
            own = mem.get("peak_device_used_excl_foreign_GiB") or mem["peak_device_used_GiB"]
            foreign = bool(mem.get("foreign_events"))
        except Exception:  # noqa: BLE001
            own, foreign = 99.0, False
        verdict = p[0]
        if verdict != "VALID" and p[1] == "memory" and foreign and own <= 24.0:
            verdict = "VALID-xf"
        valid = verdict.startswith("VALID")
        viol = p[3] + (s[3] if s else 0)
        out.append(((valid, own + BLIP <= 24.0, -viol, p[2]), n, p[2], verdict, own))
    return sorted(out, reverse=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    by_qps = "--by-qps" in args            # valid first, then QPS (used for "is K3 faster than the best exact arm")
    args = [a for a in args if a != "--by-qps"]
    r = arms(args[0], args[1:])
    if by_qps:
        r = sorted(r, key=lambda x: (x[0][0], x[0][3]), reverse=True)
    for key, n, q, v, own in r:
        print(f"# {n}: qps {q} {v} own peak {own} robust {key[1]} violations(both refs) {-key[2]}", file=sys.stderr)
    print(*(r[0][1:4] if r else ("", "0", "NONE")))
