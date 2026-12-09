"""Preemption forensics from a HERMES_STEP_TRACE=2 server log (read-only analysis, B11 redundant work).

A preemption shows in the step trace as: waiting +1 with no arrival, running -1, free blocks jumping up by the
victim's blocks, and one partial prefill fewer (or a decode fewer). For every such step this prints the state of the
step before (free, reserved by decodes, outstanding prefill blocks, overcommit credit), what was scheduled, the blocks
freed (= tokens to recompute) and the admission that preceded it (last step where `partial prefills` went up).

usage: python benchmarks/analysis/preempt_forensics.py <run dir> [--block 1088] [--json out.json]
"""
import argparse
import json
import pathlib
import re

COLS = "t dt pf_tok pf_req dec_tok dec_req run wait free held part pf_out credit need hit".split()


def load(run):
    steps, reqs = [], []
    for line in (pathlib.Path(run) / "server.log").read_text(errors="replace").splitlines():
        if "[hermes] step " in line:
            v = line.split("[hermes] step ", 1)[1].split(",")
            if len(v) >= len(COLS):
                steps.append(dict(zip(COLS, [float(v[0]), float(v[1])] + [int(x) for x in v[2:len(COLS)]])))
        elif "[hermes] req {" in line:
            try:
                reqs.append(json.loads(line.split("[hermes] req ", 1)[1]))
            except ValueError:
                pass
    return steps, reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--block", type=int, default=1088)
    ap.add_argument("--json")
    a = ap.parse_args()
    steps, reqs = load(a.run)
    t_burst = min((r["s0"] for r in reqs if r["prompt"] > 1000), default=steps[0]["t"])
    victims = [r for r in reqs if r.get("preempt", 0) > 0]
    ev = []
    last_adm = None
    for i in range(1, len(steps)):
        p, s = steps[i - 1], steps[i]
        if s["part"] > p["part"]:
            last_adm = i
        # all requests of a burst are in the queue from the start: waiting only grows by a preemption
        if s["t"] > t_burst + 5 and s["wait"] > p["wait"] and s["free"] - p["free"] > 8:
            adm = steps[last_adm] if last_adm else None
            ev.append({
                "t": round(s["t"] - t_burst, 2), "step": i,
                "before": {k: p[k] for k in ("free", "part", "pf_out", "credit", "run", "wait", "dec_req", "pf_tok", "held")},
                "after": {k: s[k] for k in ("free", "part", "pf_out", "credit", "run", "wait", "dec_req", "pf_tok")},
                "blocks_freed": s["free"] - p["free"], "tokens_lost_est": (s["free"] - p["free"]) * a.block,
                "last_admission": None if adm is None else {
                    "t": round(adm["t"] - t_burst, 2), "dt_before_preempt": round(s["t"] - adm["t"], 2),
                    "free": adm["free"], "part": adm["part"], "pf_out": adm["pf_out"], "credit": adm["credit"],
                    "dec_req": adm["dec_req"], "run": adm["run"]},
            })
    print(f"run {a.run}: {len(steps)} steps, burst t0 {t_burst:.2f}, requests with preempt>0: {len(victims)}")
    for r in victims:
        print(f"  victim prompt {r['prompt']} out {r['out']} first sched +{r['s0'] - t_burst:.1f}s first token "
              f"+{r['ft'] - t_burst:.1f}s end +{r['end'] - t_burst:.1f}s preempt {r['preempt']}")
    for e in ev:
        b, c, ad = e["before"], e["after"], e["last_admission"]
        print(f"preemption at +{e['t']}s (step {e['step']}): freed {e['blocks_freed']} blocks "
              f"(~{e['tokens_lost_est']} tokens)")
        print(f"   before: free {b['free']} partial prefills {b['part']} outstanding {b['pf_out']} credit {b['credit']} "
              f"running {b['run']} decodes {b['dec_req']} pf_tok {b['pf_tok']} waiting {b['wait']} held {b['held']}")
        print(f"   after : free {c['free']} partial prefills {c['part']} outstanding {c['pf_out']} credit {c['credit']} "
              f"running {c['run']} decodes {c['dec_req']} pf_tok {c['pf_tok']} waiting {c['wait']}")
        if ad:
            print(f"   last admission {ad['dt_before_preempt']}s earlier (+{ad['t']}s): free {ad['free']} partial "
                  f"{ad['part']} outstanding {ad['pf_out']} credit {ad['credit']} decodes {ad['dec_req']}")
        ctx = steps[max(0, e["step"] - 4):e["step"] + 2]
        for s in ctx:
            print("      " + ",".join(str(s[k]) if k != "t" else f"{s['t'] - t_burst:.2f}" for k in COLS))
    tot = sum(e["tokens_lost_est"] for e in ev)
    print(f"total: {len(ev)} preemption steps, ~{tot} tokens recomputed (block {a.block})")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"events": ev, "victims": victims, "tokens_lost_est": tot}, indent=1))


if __name__ == "__main__":
    main()
