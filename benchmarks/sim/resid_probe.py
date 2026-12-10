#!/usr/bin/env python3
"""Step-time prediction error of the SLO controller in closed loop, and what truth-side mis-prediction does to the
SLO (MODEL, not a measurement: ctrl_sim with the real controller code in the loop).

The controller paces every step with `StepModel` (online ridge fit). Its mean-TPOT bound ("worst TPOT = kappa_max x
the reference") holds as far as the prediction does not UNDER-predict. This probe

  1. records, for every executed step, the prediction the plan was made with (the controller's own pending entry)
     and the time the controller then observed (exactly the pair behind `slo: step done ... pred= actual=`), by step
     class: decode-only, mixed-partial (decode rows + < 7,000 prefill tokens), mixed-full, prefill-only;
  2. injects step-time behaviour on the TRUTH side only, i.e. the simulated GPU, never the references and never
     anything the controller can read in advance:
       mix115 / mix130   every step that carries prefill tokens AND decode rows takes x1.15 / x1.30
       mixrand           30% of those steps (random) take x1.30: no fit can remove it, the mean moves by 9%.
                         P95 overrun of a mixed step +0.13-0.25 s, i.e. at or above the P95 the controller's own
                         trace lines show on an A100 (2026-12-08, builds v1.0.6-v1.1.0: +0.11 s partial chunks,
                         +0.15 s full chunks; benchmarks/analysis/step_model_error.py trace)
       mixrand150 / 200  the same with x1.5 / x2.0: beyond that P95 (stress levels)
       trace1208         the RELATIVE tail of those trace lines on the mixed steps: partial chunks x1.5 / x2 / x3 /
                         x4.5 with probability 10 / 5 / 4 / 1% (measured there: 20% of them more than 30% over the
                         prediction, P95 +122%, P99 +358%, on steps of ~0.15 s), full chunks x1.2 / x1.3 / x2 with
                         5 / 4 / 1% (measured: P90 +15%, P95 +25%, P99 +106%). The candidate's partial chunks are
                         ~0.7 s (step cap, banking), so the same factors are overruns of 0.5-2.5 s here: a stress
                         level, not an expectation (v1.3.0 replay of 2026-12-10: full chunks P99 +14%, max +35%)
       stall             ONE step takes 2 s longer (a JIT compile): the first MIXED step after 10% / 40% / 70% of the
                         policy's undisturbed makespan (three runs per seed)
       stallany          the same on whichever step runs at that time (95% of the steps are decode-only)
       tail / tail1      heavy-tailed noise: Student-t(3) at 5% instead of the Gaussian 3%, and 0.1% / 1% of ALL
                         steps take Exp(mean 0.2 s) longer. Measured on the v1.3.0 line (A100 80GB PCIe, 2026-12-10,
                         5 runs): 1 of 35,365 decode-only steps is more than 0.1 s over its class median without a
                         prefill launch behind it (the launch of the next chunk is modelled by ctrl_sim itself), so
                         `tail` is ~35x and `tail1` ~350x the measured frequency
  3. reports attainment, the worst TPOT / TTFT ratio against the cold reference (R1) and QPS per scenario x
     injection x policy, and for every answer above 7x the reference TPOT (realised, or at some stopping point)
     whether the step behind the largest token gap in front of it carried prefill tokens (a step without prefill
     tokens has no prefill allowance that could have been smaller).

"TPOT at any stop" is ctrl_sim's worst running-mean TPOT over the stopping points behind the tiny range (the EOS
position belongs to the model): the realised ratio of an answer that would have ended there. It is not a realised
ratio of the run: the SLO counts the mean over the answer as it ended.

usage: resid_probe.py [--scenarios T2 T5 PN@0.05 PN@0.07] [--policies v132 v132+SAFETY=0.75] [--inject none mix115 ...]
                      [--seeds 5] [--errors] [--over] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ctrl_sim as cs  # noqa: E402

LABEL = "MODEL (resid_probe: ctrl_sim, real controller code, simulated A100 80GB PCIe costs + injected truth-side error)"
CLASSES = ("decode-only", "mixed-partial", "mixed-full", "prefill-only")
INJECTIONS = ("none", "mix115", "mix130", "mixrand", "mixrand150", "mixrand200", "trace1208", "stall", "stallany",
              "tail", "tail1")
MIX = {"mix115": 1.15, "mix130": 1.30}
MIXRAND = {"mixrand": 1.30, "mixrand150": 1.50, "mixrand200": 2.00}
TRACE_1208 = {True: ((0.01, 2.0), (0.05, 1.3), (0.10, 1.2)),                 # full chunk: (cumulative p, factor)
              False: ((0.01, 4.5), (0.05, 3.0), (0.10, 2.0), (0.20, 1.5))}    # partial chunk
TAIL_P = {"tail": 0.001, "tail1": 0.01}
STALL_S = 2.0
STALL_AT = (0.1, 0.4, 0.7)
FULL_CHUNK = 7000
OVER_X = 7.0                 # "materially toward the limit"
SLO_X = 10.0                 # the limit itself
# the reference the candidate is calibrated to (results/sim/ctrl_sim/s12_reference_anchor.txt, block B)
REF = dict(ref_dec0=0.01186, ref_dec_ctx=0.01986, ref_prefill_ratio=1.10)


def step_class(n_pf: int, n_dec: int) -> str:
    if n_pf == 0:
        return "decode-only"
    if n_dec == 0:
        return "prefill-only"
    return "mixed-full" if n_pf >= FULL_CHUNK else "mixed-partial"


class ProbeSim(cs.Sim):
    """ctrl_sim.Sim + truth-side injection + the controller's (prediction, observation) pair of every step."""

    def __init__(self, *a, inject: str = "none", stall_at: float | None = None, **k):
        super().__init__(*a, **k)
        self.inject, self.stall_at, self.stalled_step = inject, stall_at, None
        self.inj_rng = random.Random(f"{self.seed}:inject")
        self.pairs: list = []            # (class, predicted s, observed s)

    def _duration(self, out) -> float:
        inj, g = self.inject, self.inj_rng
        if inj in TAIL_P:
            d = self.cost.step(out.pieces, out.rows, out.ctx / 1e6)
            t3 = g.gauss(0.0, 1.0) / (sum(g.gauss(0.0, 1.0) ** 2 for _ in range(3)) / 3.0) ** 0.5
            d *= 1.0 + 0.05 * max(-3.0, min(20.0, t3))
            if g.random() < TAIL_P[inj]:
                d += g.expovariate(1.0 / 0.2)
                out.stalled = True
            return d
        d = super()._duration(out)
        mixed = bool(out.pieces) and out.rows > 0
        if inj in ("stall", "stallany"):
            if self.stalled_step is None and self.clock.t >= (self.stall_at or 0.0) and (mixed or inj == "stallany"):
                self.stalled_step = len(self.steps)
                out.stalled = True
                d += STALL_S
        elif not mixed:
            pass
        elif inj in MIX:
            d *= MIX[inj]
        elif inj in MIXRAND:
            if g.random() < 0.30:
                d *= MIXRAND[inj]
        elif inj == "trace1208":
            u = g.random()
            d *= next((f for p, f in TRACE_1208[sum(n for _, n in out.pieces) >= FULL_CHUNK] if u < p), 1.0)
        return d

    def _loop(self, sch) -> None:
        orig, pairs, clock = sch.update_from_output, self.pairs, self.clock

        def update_from_output(out, model_output=None):
            st = getattr(sch, "_hermes_slo_state", None)
            entry = next((p for p in st.pending if p[0] is out), None) if st is not None else None
            last = st.last_update if st is not None else 0.0
            res = orig(out, model_output)
            if entry is not None and (entry[2][0] or entry[2][2]):
                # exactly what the controller's update hook measures and feeds to StepModel.observe
                pairs.append((step_class(entry[2][0], entry[2][2]), entry[3], clock.t - max(entry[1], last)))
            return res
        sch.update_from_output = update_from_output
        super()._loop(sch)


def _q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))] if v else float("nan")


def error_stats(pairs) -> dict:
    """Per class: error = observed - predicted (positive = under-prediction)."""
    out = {}
    for c in CLASSES:
        rows = [(p, a) for k, p, a in pairs if k == c]
        if not rows:
            continue
        e = [a - p for p, a in rows]
        rel = [(a - p) / max(p, 1e-9) for p, a in rows]
        out[c] = {"n": len(rows), "mean_pred_ms": 1e3 * statistics.mean(p for p, _ in rows),
                  "mae_ms": 1e3 * statistics.mean(abs(x) for x in e), "bias_ms": 1e3 * statistics.mean(e),
                  "p95_ms": 1e3 * _q(e, 0.95), "p95_rel": _q(rel, 0.95), "p99_rel": _q(rel, 0.99),
                  "max_under_ms": 1e3 * max(e), "max_under_rel": max(rel),
                  "over_15pct": sum(1 for x in rel if x > 0.15) / len(rows)}
    return out


def over_requests(res: dict, sim: ProbeSim) -> list:
    """Requests above OVER_X x the reference TPOT, realised (`tpot_x`) or at some stopping point behind the tiny
    range (`stop_x` at `stop_token`: ctrl_sim's "TPOT at any stop"), with the longest step inside the largest token
    gap in front of that point."""
    out = []
    for q in res["requests"]:
        r1 = q["R1"]
        if q["out"] <= cs.TINY_TOKENS or max(r1["tpot_x"] or 0.0, r1["stop_tpot_x"] or 0.0) <= OVER_X:
            continue
        tt = next(r for r in sim.reqs if r.request_id == q["id"]).token_times
        run = [((tt[k - 1] - tt[0]) / (k - 1) / r1["tpot_ref"], k) for k in range(cs.TINY_TOKENS + 2, len(tt) + 1)]
        peak, k_peak = max(run) if run else (r1["tpot_x"], len(tt))
        gap, i = max((tt[j] - tt[j - 1], j) for j in range(1, k_peak))
        inside = [s for s in sim.steps if s.t_start < tt[i] and s.t_end > tt[i - 1]]
        s = max(inside, key=lambda s: s.dur) if inside else None
        out.append({"id": q["id"], "kind": q["kind"], "out": q["out"], "tpot_x": r1["tpot_x"], "stop_x": peak,
                    "stop_token": k_peak, "last_stop_over_slo": max((k for x, k in run if x > SLO_X), default=0),
                    "gap_s": gap, "gap_before_token": i + 1,
                    "step_prefill_tokens": sum(n for _, n in s.pieces) if s else None, "step_s": s.dur if s else None})
    return out


def run_one(scenario: str, policy: str, seed: int, inject: str, stall_at: float | None = None):
    cost = cs.TrueCost()
    specs = cs.build_scenario(scenario, seed, None, cost)
    sim = ProbeSim(specs, cs.resolve_policy(policy), cost, cs.SimConfig(**REF), seed, scenario, policy,
                   inject=inject, stall_at=stall_at).run()
    return sim.result(), sim


def run_cell(scenario: str, policy: str, inject: str, seeds) -> dict:
    """One table cell: all seeds of (scenario, policy, injection). Pass counts are summed, worst ratios are the
    maximum over seeds (and over the three stall positions), QPS is the mean."""
    runs, pairs, over = [], [], []
    for seed in seeds:
        positions = [None]
        if inject in ("stall", "stallany"):
            base, _ = run_one(scenario, policy, seed, "none")
            positions = [f * base["makespan"] for f in STALL_AT]
        for at in positions:
            res, sim = run_one(scenario, policy, seed, inject, at)
            runs.append(res)
            pairs += sim.pairs
            over += over_requests(res, sim)
    r1 = [r["slo"]["R1"] for r in runs]
    return {"scenario": scenario, "policy": policy, "inject": inject, "runs": len(runs),
            "n": sum(x["n"] for x in r1), "joint": sum(x["joint_pass"] for x in r1),
            "ttft_pass": sum(x["ttft_pass"] for x in r1), "tpot_pass": sum(x["tpot_pass"] for x in r1),
            "worst_tpot": max(x["worst_tpot"] for x in r1), "worst_stop_tpot": max(x["worst_stop_tpot"] for x in r1),
            "worst_ttft": max(x["worst_ttft"] for x in r1), "qps": statistics.mean(r["qps"] for r in runs),
            "over": over, "errors": error_stats(pairs)}


def table(cells) -> str:
    out = ["| scenario | injection | policy | within SLO (R1) | TTFT ok | TPOT ok | worst TPOT | TPOT at any stop | "
           f"answers > {OVER_X:g}x TPOT: realised (behind a step without prefill) | a stop > {OVER_X:g}x / > {SLO_X:g}x "
           "(behind a step without prefill) | worst TTFT | QPS |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        real = [o for o in c["over"] if (o["tpot_x"] or 0.0) > OVER_X]
        nopf = lambda rows: sum(1 for o in rows if not o["step_prefill_tokens"])  # noqa: E731
        out.append(f"| {c['scenario']} | {c['inject']} | {c['policy']} | {c['joint']}/{c['n']} | {c['ttft_pass']} | "
                   f"{c['tpot_pass']} | {c['worst_tpot']:.2f}x | {c['worst_stop_tpot']:.2f}x | {len(real)} ({nopf(real)}) | "
                   f"{len(c['over'])} / {sum(1 for o in c['over'] if o['stop_x'] > SLO_X)} ({nopf(c['over'])}) | "
                   f"{c['worst_ttft']:.2f}x | {c['qps']:.4f} |")
    return "\n".join(out)


def over_table(cells) -> str:
    out = ["| scenario | injection | request | answer tokens | realised TPOT | worst stop | at token | last stop > "
           f"{SLO_X:g}x at token | largest gap in front of it | step behind the gap |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in cells:
        for o in sorted(c["over"], key=lambda o: -o["stop_x"]):
            out.append(f"| {c['scenario']} | {c['inject']} | {o['id']} | {o['out']} | {o['tpot_x']:.2f}x | "
                       f"{o['stop_x']:.2f}x | {o['stop_token']} | {o['last_stop_over_slo'] or '-'} | {o['gap_s']:.2f} s | "
                       f"{o['step_s']:.2f} s, {o['step_prefill_tokens']} prefill tokens |")
    return "\n".join(out)


def error_table(cells) -> str:
    out = ["| scenario | injection | policy | class | steps | mean pred ms | MAE ms | bias ms | P95 err ms | P95 rel | "
           "P99 rel | max under-prediction | > +15% |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        for k, s in c["errors"].items():
            out.append(f"| {c['scenario']} | {c['inject']} | {c['policy']} | {k} | {s['n']} | {s['mean_pred_ms']:.1f} | "
                       f"{s['mae_ms']:.1f} | {s['bias_ms']:+.1f} | {s['p95_ms']:+.1f} | {s['p95_rel']:+.2f} | "
                       f"{s['p99_rel']:+.2f} | {s['max_under_ms']:.0f} ms ({s['max_under_rel']:+.2f}) | "
                       f"{100 * s['over_15pct']:.1f}% |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=["T2", "T5", "PN@0.05", "PN@0.07"])
    ap.add_argument("--policies", nargs="+", default=["v132"])
    ap.add_argument("--inject", nargs="+", default=list(INJECTIONS), choices=INJECTIONS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--errors", action="store_true", help="also print the prediction-error table by step class")
    ap.add_argument("--over", action="store_true", help=f"also list the answers above {OVER_X:g}x the reference TPOT")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    cells = []
    for s in a.scenarios:
        for inj in a.inject:
            for p in a.policies:
                cells.append(run_cell(s, p, inj, range(a.seeds)))
                print(f"  done {s} {inj} {p}", file=sys.stderr)
    print(f"# {LABEL}\n# seeds 0..{a.seeds - 1}; reference: cold single run, TPOT line 0.01186 + 0.01986 x Mtok, "
          f"cold TTFT 1.10x our prefill; worst ratios = maximum over seeds; answers of <= {cs.TINY_TOKENS} tokens are "
          f"not counted in TPOT (as in ctrl_sim)\n")
    print(table(cells))
    if a.over:
        print(f"\n# answers above {OVER_X:g}x the reference TPOT, realised or at some stopping point (seeds pooled)\n")
        print(over_table(cells))
    if a.errors:
        print("\n# step-time prediction error as the controller sees it (prediction of the plan vs observed step)\n")
        print(error_table(cells))
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps({"label": LABEL, "cells": cells}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
