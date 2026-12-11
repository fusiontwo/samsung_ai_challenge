#!/usr/bin/env python3
"""Wall-time decomposition of a run from `[hermes] step` lines (HERMES_STEP_TRACE=1):
steps classed prefill-only / mixed / decode-only; per class: steps, wall s, prefill tokens, prefill tok/s, decode
tokens; gaps (> 50 ms between steps: engine idle, e.g. nothing schedulable); time with waiting > 0 but no prefill
scheduled (queued work not admitted). Usage: steptrace.py RUN_DIR [RUN_DIR ...]"""
import collections
import sys
from pathlib import Path


def main():
    for d in sys.argv[1:]:
        rows = []
        for line in open(Path(d, "server.log"), errors="replace"):
            i = line.find("[hermes] step ")
            if i >= 0:
                try:
                    fields = line[i + 14:].strip().split(",")
                    if len(fields) >= 8:
                        rows.append([float(x) for x in fields[:8]])
                except ValueError:
                    pass
        if not rows:
            print(f"{d}: NOT MEASURED (no step trace)")
            continue
        c = collections.defaultdict(lambda: [0, 0.0, 0, 0])
        blocked = gap = 0.0
        idle_gap = 0.0
        for t, dt, pf, pr, dc, dr, run, wait in rows[1:]:
            if dt > 2.0 and run <= 1 and (pf or dc):
                # a step that ends after a long idle period (readiness probe -> client start, arrival gaps): the
                # engine was idle, not working; count only a typical step for it
                idle_gap += dt - min(dt, 0.6)
                dt = min(dt, 0.6)
            k = "prefill-only" if pf and not dc else "mixed" if pf else "decode-only"
            if dt > 0.05 and not pf and dc == 0:
                k = "empty"
            e = c[k]
            e[0] += 1
            e[1] += dt
            e[2] += pf
            e[3] += dc
            if wait > 0 and not pf:
                blocked += dt
        tot = sum(e[1] for e in c.values())
        print(f"{d}: {len(rows)} steps, {tot:.1f} s traced")
        for k, (n, w, pf, dc) in sorted(c.items(), key=lambda x: -x[1][1]):
            print(f"  {k:13s} {n:6d} steps {w:8.1f} s ({100*w/max(tot,1e-9):4.1f}%)  prefill {pf/1e3:8.1f}K tok "
                  f"({pf/max(w,1e-9):7.0f} tok/s)  decode {dc} tok  mean step {1e3*w/max(n,1):.1f} ms")
        print(f"  time with requests waiting but no prefill scheduled: {blocked:.1f} s; idle gaps excluded: {idle_gap:.1f} s")


if __name__ == "__main__":
    main()
