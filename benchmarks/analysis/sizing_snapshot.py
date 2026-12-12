#!/usr/bin/env python3
"""Attribute the reserved high-water mark of one vLLM KV sizing step (HERMES_SIZING_SNAPSHOT pickle).

usage: sizing_snapshot.py <snap.N.pickle> [--top 25]

Replays the allocator trace (alloc / free_completed / segment_map / segment_unmap / segment_alloc / segment_free) and
prints: allocated and reserved peaks (relative to the start of the recording), the event at which reserved peaked, the
live blocks at that moment (size, offset in the address range, allocating frame inside vllm/hermes), and the
fragmentation = reserved - allocated there.
"""
import argparse
import pickle
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("snap")
ap.add_argument("--top", type=int, default=25)
a = ap.parse_args()
snap = pickle.load(open(a.snap, "rb"))
traces = snap.get("device_traces") or []
tr = max(traces, key=len) if traces else []
MiB = 2 ** 20


def frame(ev):
    for f in ev.get("frames") or []:
        fn = f.get("filename", "")
        if ("/vllm/" in fn or "/hermes/" in fn) and "caching_allocator" not in fn and "memory.py" not in fn:
            return f"{fn.split('/site-packages/')[-1].split('/dist-packages/')[-1]}:{f.get('line')} {f.get('name')}"
    return "?"


live = {}
alloc = reserved = 0
peak_alloc = peak_res = 0
peak_res_i = -1
snap_live = None
kinds = defaultdict(int)
for i, ev in enumerate(tr):
    act, size, addr = ev.get("action"), ev.get("size", 0), ev.get("addr")
    kinds[act] += 1
    if act == "alloc":
        live[addr] = (size, i)
        alloc += size
    elif act in ("free_completed",):
        s = live.pop(addr, (0, 0))[0]
        alloc -= s
    elif act in ("segment_map", "segment_alloc"):
        reserved += size
    elif act in ("segment_unmap", "segment_free"):
        reserved -= size
    if alloc > peak_alloc:
        peak_alloc = alloc
    if reserved > peak_res:
        peak_res, peak_res_i = reserved, i
        snap_live = dict(live)
        alloc_at_res = alloc

print(f"events {len(tr)} {dict(kinds)}")
print(f"allocated peak {peak_alloc / MiB:.1f} MiB, reserved peak {peak_res / MiB:.1f} MiB (relative to the recording start)")
if peak_res_i >= 0:
    ev = tr[peak_res_i]
    print(f"reserved peaked at event {peak_res_i}: {ev.get('action')} {ev.get('size', 0) / MiB:.1f} MiB, live then "
          f"{alloc_at_res / MiB:.1f} MiB -> fragmentation {(peak_res - alloc_at_res) / MiB:.1f} MiB")
    # the allocation that forced the growth: the next alloc after the map
    for j in range(peak_res_i, min(peak_res_i + 5, len(tr))):
        if tr[j].get("action") == "alloc":
            print(f"  growth was for alloc {tr[j]['size'] / MiB:.1f} MiB at {frame(tr[j])}")
            break
    rows = sorted(snap_live.items(), key=lambda kv: -kv[1][0])[: a.top]
    base = min(snap_live) if snap_live else 0
    print(f"live blocks at the reserved peak (largest {a.top}):")
    for addr, (size, j) in rows:
        print(f"  {size / MiB:8.1f} MiB  @+{(addr - base) / MiB:8.1f}  {frame(tr[j])}")
