#!/usr/bin/env python3
"""Audits from the raw run files (CPU only): T8 interval decomposition, the 82.08 s prefill floor, the conditional
Amdahl bound 22 / 337 s.

Outputs: t8_interval_audit.json (+ the floor and Amdahl audits inside performance_audit.json).

(a) T8 wall clock = first send -> last completion on the client clock. A traced run (step + request lines) is split
    into mutually exclusive intervals: client -> engine before the first step, engine steps by class (they tile the
    engine's busy time: one step at a time), engine -> client after the last step; anything else is UNKNOWN.
    The record (docs/research/hx_1212/bubble_inventory.md section 2) mixes the rc11 trace with rc9 client timestamps
    and controller counters; each of its four numbers is traced to its build and checked for overlap.
(b) The floor of docs/research/hx_1211/break_local_optimum.md (results/a100pod/20261211-architecture/
    prefill_budget.json) recomputed from operator_inventory.json for the same token counts.
(c) 22 / 337 s re-evaluated with the prefill time of the T8 prompts under each rate regime.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import model_inventory as mi  # noqa: E402
import rates  # noqa: E402
import sim  # noqa: E402
import traces  # noqa: E402

DOC = "docs/research/hx_1212/bubble_inventory.md"
FLOOR_DOC = "docs/research/hx_1211/break_local_optimum.md"
FLOOR_JSON = "results/a100pod/20261211-architecture/prefill_budget.json"
AMP_JSON = "results/a100pod/20261211-architecture/compute_amplification.json"


def interval_audit(run_key: str) -> dict:
    st = traces.steps(run_key)
    rows = st["rows"]
    cre = st["client_requests"]
    anchor = st["anchor_engine_to_client_s"]
    sends = [c["sent_s"] for c in cre]
    dones = [c["done_s"] for c in cre]
    first_send, last_done = min(sends), max(dones)
    wall = last_done - first_send
    e0 = rows[0]["t0"] + anchor
    e1 = rows[-1]["t1"] + anchor
    # last step that matters: the step whose end is the last engine completion
    ends = [e["end"] + anchor for e in st["engine_requests"]]
    cls_logged, cls_attr, cls_steps = {}, {}, {}
    for r in rows:
        if r["t1"] + anchor > max(ends) + 1e-3:
            continue                                  # idle polling after the workload
        cls_logged[r["cls"]] = cls_logged.get(r["cls"], 0.0) + r["dt"]
        cls_attr[r["cls"]] = cls_attr.get(r["cls"], 0.0) + r["dt_attr"]
        cls_steps[r["cls"]] = cls_steps.get(r["cls"], 0) + 1
    engine_s = sum(cls_logged.values())
    last_engine_end = max(ends)
    firsts = [c["sent_s"] + c["ttft_s"] for c in cre]
    last_first = max(firsts)
    pre = e0 - first_send
    post = last_done - last_engine_end
    explained = pre + engine_s + post
    pf = cls_attr.get("prefill-only", 0) + cls_attr.get("mixed", 0)
    tail_steps = [r for r in rows if r["t0"] + anchor >= last_first - 1e-3 and r["t1"] + anchor <= last_engine_end + 1e-3]
    out = {
        "run": st["run"], "tag": common.MEASURED, "clock": "client (seconds since the client's t0)",
        "anchor_engine_to_client": {"median_s": anchor, "spread_s": st["anchor_spread_s"],
                                    "method": "client first-token time - engine first-token time, per request"},
        "wall_clock_s": wall, "first_send_s": first_send, "last_done_s": last_done,
        "intervals": [
            {"name": "client send -> first engine step (API, tokenization, admission)", "s": pre},
            *[{"name": f"engine steps: {k}", "s_logged": v, "s_attributed": cls_attr[k], "steps": cls_steps[k]}
              for k, v in sorted(cls_logged.items(), key=lambda kv: -kv[1])],
            {"name": "last engine completion -> last client completion (output path)", "s": post}],
        "explained_s": explained, "explained_share": explained / wall, "unknown_s": wall - explained,
        "mutually_exclusive": "yes: the engine runs one step at a time and the step lines tile its busy time "
                              "(dt = time between two update_from_output calls); 'attributed' moves the eager launch "
                              "of a prompt step out of the decode-only step logged in front of it (critical_path.py)",
        "derived": {
            "prefill_carrying_attributed_s": pf,
            "decode_only_attributed_s": sum(v for k, v in cls_attr.items() if k.startswith("decode-only")),
            "kv_wait_attributed_s": sum(v for k, v in cls_attr.items() if "kv-" in k),
            "end_tail_s": last_done - last_first,
            "end_tail_steps": len(tail_steps),
            "end_tail_note": "last first token -> last completion; inside 'decode-only, nothing waiting'",
            "check_prefill_tokens": st["check"]},
        "kv_pool_tokens": st["kv_pool_tokens"],
    }
    return out


def controller_counter(run_key: str) -> dict:
    p = traces.run_path(run_key) / "server.log"
    last = None
    for line in open(p, errors="replace"):
        if "slo: kappa=" in line:
            last = line
    if not last:
        return {}
    g = {k: int(v) for k, v in re.findall(r"'(\w+)': (\d+)(?=[,}])", last)}
    return {"run": common.rel(traces.run_path(run_key)), "last_printed_stats": {
        k: g.get(k) for k in ("updates", "steps_controlled", "decode_only_steps", "bank_steps", "sprint_steps")},
        "note": "the controller prints its counters every 500 updates; the last line is a snapshot, not the run "
                "total. decode_only_steps counts the steps where the TPOT pacing chose no prompt work "
                "(src/hermes/scheduler/slo_controller.py:1216), whatever the KV state"}


def t8_audit(regs, cur8) -> dict:
    rc11 = interval_audit("t8_rc11_trace")
    res = {"schema": 1, "generated_by": "profiling/ceiling/audit.py", "record": DOC, "rc11_trace": rc11}
    if (traces.run_path("t8_golden_trace") / "server.log").exists():
        res["golden_trace"] = interval_audit("t8_golden_trace")
    else:
        res["golden_trace"] = {"status": "NOT AVAILABLE at generation time",
                               "expected": traces.RUNS["t8_golden_trace"],
                               "hook": "rerun profiling/ceiling/audit.py and ceilings.py once the directory exists: the "
                                       "same reconstruction runs on it and ceilings.py fits its step model"}
    g = traces.makespan_from_first_send("t8_golden")
    greqs = traces.client_requests("t8_golden")
    last_first = max(c["sent_s"] + c["ttft_s"] for c in greqs)
    w8 = traces.workload("t8")
    import ceilings as C
    calib = sim.simulate(C.sim_requests(w8), sim.Stepper(cur8), pool=traces.kv_pool_tokens("t8_golden"),
                         kappa=C.KAPPA_PROD)
    calib.pop("requests")
    gm = g["makespan_s"]
    tail = g["last_done_s"] - last_first
    model_cls = dict(calib["class_s"])
    res["golden_rc9"] = {
        "run": traces.RUNS["t8_golden"], "tag": common.MEASURED + " (client) + MODEL (split)",
        "wall_clock_s": gm, "measured_parts": {"end_tail_s": tail,
                                                "note": "the only interval the client file measures directly"},
        "measured_share": tail / gm,
        "model_split": {"source": "sim.simulate, current step model of the rc11 trace, golden pool, kappa 6, "
                                  "golden output lengths", "class_s": model_cls, "makespan_s": calib["makespan_s"],
                        "tail_s": calib["tail_s"]},
        "unknown_s": gm - calib["makespan_s"], "unknown_share": (gm - calib["makespan_s"]) / gm,
        "controller_counter": controller_counter("t8_golden"),
        "differences_to_rc11": {"kv_pool_tokens": [traces.kv_pool_tokens("t8_golden"),
                                                   traces.kv_pool_tokens("t8_rc11_trace")],
                                "output_tokens": [w8["output_tokens"],
                                                  traces.workload("t8", golden="t8_rc11_trace")["output_tokens"]],
                                "speculation": "rc9: prompt lookup k = 1 (vllm:spec_decode_num_drafts 6,282, "
                                               "accepted 789); rc11: none",
                                "other": "rc9 adds S14 burst settle and API-FLUSH"}}
    rc11c = controller_counter("t8_rc11_trace")
    pol = next((i for i in rc11["intervals"] if "policy" in i["name"]), {})
    res["record_check"] = [
        {"record": "~337 s prefill-carrying", "build": "rc11 (20261211-s2/nr-cand step trace)",
         "reconstructed_s": rc11["derived"]["prefill_carrying_attributed_s"],
         "verdict": "reproduced (prefill-only + mixed, attributed); NOT a golden (rc9) measurement"},
        {"record": "~40 s KV-capacity wait", "build": "rc11 trace",
         "reconstructed_s": next(i["s_attributed"] for i in rc11["intervals"] if "kv-paced" in i["name"]),
         "verdict": "= the decode-only steps classed kv-paced only; kv-admission adds "
                    f"{next((i['s_attributed'] for i in rc11['intervals'] if 'kv-admission' in i['name']), 0):.1f} s. "
                    "These seconds are decode-only steps: the GPU decodes during them (not idle)"},
        {"record": "23-25 s decode-only (1,757 steps x 12.4-14.4 ms)", "build": "rc9 controller counter",
         "reconstructed_s": None,
         "verdict": "not comparable to the other three: the counter (a) is the snapshot printed at update 5,000, not "
                    "the run total, (b) counts the controller's pacing decisions, which also fall in kv-paced steps: "
                    f"in rc11 the same counter reads {rc11c.get('last_printed_stats', {}).get('decode_only_steps')} "
                    f"at update 5,000 while the trace has only {pol.get('steps')} 'policy' decode-only steps in the "
                    f"whole run, so >= {(rc11c.get('last_printed_stats', {}).get('decode_only_steps') or 0) - (pol.get('steps') or 0)} "
                    "of its steps overlap the KV-wait class. All decode-only steps of rc11 = "
                    f"{rc11['derived']['decode_only_attributed_s']:.1f} s"},
        {"record": "9.1 s end tail", "build": "rc9 client timestamps",
         "reconstructed_s": tail, "verdict": f"reproduced from the rc9 client file; rc11: "
                                             f"{rc11['derived']['end_tail_s']:.1f} s; both lie inside the "
                                             "decode-only 'nothing waiting' class, not on top of it"},
        {"record": "sum 337 + 40 + 24 + 9 = ~410 s against 414.2 s", "build": "mixed",
         "verdict": "the four parts are not mutually exclusive (KV wait and the counter overlap; the tail is a "
                    "decode-only interval) and come from two builds; the rc11 trace alone explains "
                    f"{rc11['explained_share'] * 100:.2f}% of its own {rc11['wall_clock_s']:.1f} s; for the golden "
                    f"{gm:.1f} s only the tail ({tail / gm * 100:.1f}%) is measured, the calibrated model explains "
                    f"{calib['makespan_s'] / gm * 100:.1f}%, {gm - calib['makespan_s']:.1f} s stay UNKNOWN"}]
    return res


def floor_audit(inv, regs) -> dict:
    """82.08 s = (dense + attention FLOPs) / 312 TF/s for the T2 prompt work."""
    rec = json.loads((common.records_root() / FLOOR_JSON).read_text())
    amp = json.loads((common.records_root() / AMP_JSON).read_text())["w03s-base"]
    pt = inv["per_token"]
    fpp = inv["pairs"]["flops_per_pair_all_layers"]
    fpp7 = inv["pairs"]["flops_per_pair_without_last_layer"]
    P = 312e12
    out = {"record": {"doc": FLOOR_DOC, "json": FLOOR_JSON, "floor_s": rec["prefill_conditional_floor_seconds"],
                      "dense_flops": rec["dense_with_perfect_final_layer_row_elimination_flops"],
                      "attention_flops": rec["full_attention_with_final_layer_sampled_rows_flops"],
                      "tokens": rec["unique_prefix_trie_tokens"], "pairs": rec["unique_causal_query_key_pairs"]},
           "tag": common.MODEL}
    cases = {}
    for label, tok, pairs, nreq in (("ideal prefix trie (the record's counts)", rec["unique_prefix_trie_tokens"],
                                     rec["unique_causal_query_key_pairs"], 60),
                                    ("executed (recorded first prefix hits, rc11 T2)",
                                     amp["actual_prompt_tokens_after_recorded_hits"],
                                     amp["logical_causal_pairs_before_last_layer_elimination"], 60)):
        dense = tok * pt["gemm_flops_with_last_layer_elimination"]
        att = pairs * fpp7          # last layer: only the sampled rows (one per request, negligible)
        gdn = tok * pt["gdn_recurrence_flops_prefill_chunked"]
        lm = nreq * pt["lm_head_flops_per_sampled_row"]
        cases[label] = {"tokens": tok, "pairs": pairs, "dense_flops": dense, "attention_flops": att,
                        "gdn_chunk_flops": gdn, "lm_head_flops": lm,
                        "floor_dense_plus_attention_s_at_312": (dense + att) / P,
                        "with_gdn_and_lm_head_s_at_312": (dense + att + gdn + lm) / P}
    out["recomputed"] = cases
    ideal = cases["ideal prefix trie (the record's counts)"]
    out["holds_arithmetically"] = abs(ideal["floor_dense_plus_attention_s_at_312"] - out["record"]["floor_s"]) < 0.05
    # per-operator roofline of the prompt work alone (chunks of 7,616 behind the recorded hits), nominal 40GB
    w2 = traces.workload("t2")
    pf = {}
    for k in ("theoretical40", "theoretical80", "empirical80", "empirical40"):
        pf[k] = prompt_work_seconds(w2["requests"], regs[k])
    out["prompt_work_per_operator_roofline_s"] = {
        "tag": common.MODEL, "value": pf,
        "note": "every prompt chunk of the T2 run (7,616 tokens, recorded hits) as its own step; per-operator "
                "roofline (sequential kernels, compulsory bytes; GEMM / attention / GDN / memory-bound ops), no "
                "decode rows, no host or launch time"}
    out["assumptions"] = [
        "312 TF/s sustained for every matmul: NOMINAL; the pods ran power-capped near 1.2 GHz SM clock (records), "
        "312 x 1.2 / 1.41 = 266 TF/s at that clock (MODEL); the 40GB card's sustained clock under its 250 W limit "
        "is UNKNOWN",
        "the record's token counts are the IDEAL prefix trie (1,204,793 tokens, 8.217e10 pairs), the run executed "
        "1,238,317 tokens and 8.599e10 pairs: the executed-work floor is "
        f"{cases['executed (recorded first prefix hits, rc11 T2)']['floor_dense_plus_attention_s_at_312']:.2f} s",
        "attention counted as causal pairs only (masked-tile waste, softmax and the SEG-FA2 dequant / merge are "
        "excluded: a floor, not an estimate)",
        "GDN chunk FLOPs, LM head, norms / activations / KV writes, weight reads, decode (9,850 tokens) and host "
        "transfers are not in 82.08 s; the per-operator roofline above adds the GDN and memory-bound operators",
        "the floor is a compute floor of the prompt work only; it is not a makespan floor (decode-only steps and the "
        "end tail come on top unless hidden in prompt steps)"]
    return out


def prompt_work_seconds(reqs, regime) -> float:
    t = 0.0
    for r in reqs:
        start, n = r["hit"], r["n"]
        while start < n:
            take = min(7616, n - start)
            fin = start + take >= n
            t += regime.step(take, 1 if fin else 0, sim.chunk_pairs(take, start), n if fin else 0, start, 1,
                             pf_rows=take)
            start += take
    return t


def amdahl_audit(regs, cur8) -> dict:
    w8 = traces.workload("t8")
    reqs = w8["requests"]
    out = {"record": "22 / 337 s = 0.0653 QPS if 337 s of prompt work were irreducible and all else removed",
           "tag": common.MODEL, "requests": len(reqs)}
    vals = {}
    pairs = sum(sim.chunk_pairs(min(7616, r["n"] - s), s) for r in reqs for s in range(0, r["n"], 7616))
    toks = sum(r["n"] for r in reqs)
    f = cur8.fit
    vals["current (MEASURED fit, prompt part only)"] = f["c_tok"] * toks + f["c_pair"] * pairs
    for k in ("theoretical40", "empirical80", "empirical40", "sota80"):
        vals[k] = prompt_work_seconds(reqs, regs[k])
    out["prompt_work_s"] = vals
    out["qps_bound"] = {k: len(reqs) / v for k, v in vals.items()}
    out["note"] = ("the bound assumes decode costs nothing on the critical path (every decode row rides a prompt step "
                   "for free and no tail); the rc11 trace's 336.8 s prompt-carrying time also carries 221 decode rows "
                   "(~2.8 s at the fitted 12.6 ms per row) and the launch time moved in from decode-only steps")
    return out


def main():
    inv = mi.build()
    regs = rates.make_regimes(inv)
    st8 = traces.steps("t8_rc11_trace")
    cur8 = rates.Current(rates.fit_no_intercept(st8))
    if (traces.run_path("t8_golden_trace") / "server.log").exists():
        cur8 = rates.Current(rates.fit_no_intercept(traces.steps("t8_golden_trace")))
    t8 = t8_audit(regs, cur8)
    common.write_json(HERE / "t8_interval_audit.json", t8)
    res = {"schema": 1, "generated_by": "profiling/ceiling/audit.py", "floor_82s": floor_audit(inv, regs),
           "amdahl_22_over_337": amdahl_audit(regs, cur8)}
    common.write_json(HERE / "performance_audit.json", res)
    r = t8["rc11_trace"]
    print(f"[MEASURED] rc11 T8 wall {r['wall_clock_s']:.1f} s, explained {r['explained_share'] * 100:.2f}%")
    g = t8["golden_rc9"]
    print(f"[MODEL] golden T8 wall {g['wall_clock_s']:.1f} s, model {g['model_split']['makespan_s']:.1f} s, "
          f"unknown {g['unknown_s']:.1f} s")
    fl = res["floor_82s"]
    print(json.dumps({k: round(v["floor_dense_plus_attention_s_at_312"], 2) for k, v in fl["recomputed"].items()}))
    print(json.dumps({k: round(v, 1) for k, v in fl["prompt_work_per_operator_roofline_s"]["value"].items()}))
    print(json.dumps({k: round(v, 4) for k, v in res["amdahl_22_over_337"]["qps_bound"].items()}))


if __name__ == "__main__":
    main()
