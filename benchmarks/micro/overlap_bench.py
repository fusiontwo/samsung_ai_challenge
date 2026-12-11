#!/usr/bin/env python3
"""Idea I-05 feasibility: can a memory-bound decode step run *concurrently* with a compute-bound prefill chunk on one
A100 (two CUDA streams, same weights) without slowing the prefill much?

Model of one Qwen3.5-9B forward's linear layers (the 6.9B-parameter BF16 weights, 32 layers: MLP gate_up 4096x24576,
down 12288x4096, + per-layer attention/GDN projections approximated by one 4096x16384 and one 4096x4096 GEMM).
  prefill pass: M = CHUNK rows through every layer (compute-bound)
  decode step : M = B rows through every layer (weight-read bound, ~13.8 GB)
Measures (CUDA events, median of reps):
  T_p  prefill alone, T_d decode step alone,
  concurrent: one prefill pass on stream 1 while decode steps loop on stream 2 -> prefill slowdown, decode steps
  completed and their mean time. Gain estimate for a 'decode-on-the-side' engine: decode steps that would otherwise
  serialise (k x T_d) vs the prefill slowdown they cause.
Usage: overlap_bench.py [--chunk 7616] [--batch 4] [--out FILE]"""
import argparse
import json
import statistics

import torch


def layers(device, n=32):
    g = torch.Generator(device=device).manual_seed(0)
    mk = lambda k, n: (torch.randn(k, n, device=device, dtype=torch.bfloat16, generator=g) * 0.02)
    return [(mk(4096, 24576), mk(12288, 4096), mk(4096, 16384), mk(4096, 4096)) for _ in range(n)]


def forward(W, x):
    for gu, dn, pj, o in W:
        h = x @ pj
        x = x + h[:, :4096] @ o
        a = x @ gu
        a = torch.nn.functional.silu(a[:, :12288]) * a[:, 12288:]
        x = x + a @ dn
    return x


def timed(fn, stream, reps):
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            s.record(stream)
            fn()
            e.record(stream)
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=7616)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, default=32)
    a = ap.parse_args()
    dev = torch.device("cuda")
    W = layers(dev, a.layers)
    xp = torch.randn(a.chunk, 4096, device=dev, dtype=torch.bfloat16) * 0.1
    xd = torch.randn(a.batch, 4096, device=dev, dtype=torch.bfloat16) * 0.1
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    for _ in range(2):
        forward(W, xp), forward(W, xd)
    torch.cuda.synchronize()
    Tp = timed(lambda: forward(W, xp), s1, a.reps)
    Td = timed(lambda: forward(W, xd), s2, a.reps * 4)
    # decode as a CUDA graph (as vLLM replays it)
    gx = xd.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s2):
        forward(W, gx)
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(graph, stream=s2):
            gy = forward(W, gx)
    Tdg = timed(graph.replay, s2, a.reps * 4)
    res = []
    for prio_name, stream2 in (("decode-high-priority", s2),):
        rows = []
        for _ in range(a.reps):
            torch.cuda.synchronize()
            ps, pe = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s1):
                ps.record(s1)
                forward(W, xp)
                pe.record(s1)
            n, dts = 0, []
            while not pe.query():
                ds, de = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream2):
                    ds.record(stream2)
                    graph.replay()
                    de.record(stream2)
                de.synchronize()
                dts.append(ds.elapsed_time(de))
                n += 1
            pe.synchronize()
            rows.append((ps.elapsed_time(pe), n, statistics.median(dts) if dts else None))
        tp_c = statistics.median(r[0] for r in rows)
        n_c = statistics.median(r[1] for r in rows)
        td_c = statistics.median(r[2] for r in rows if r[2] is not None)
        serial = Tp + n_c * Tdg
        res.append({"mode": prio_name, "prefill_concurrent_ms": tp_c, "decode_steps_during_prefill": n_c,
                    "decode_step_concurrent_ms": td_c, "serial_equivalent_ms": serial,
                    "time_saved_frac": 1 - tp_c / serial if serial else None,
                    "prefill_slowdown": tp_c / Tp})
    out = {"gpu": torch.cuda.get_device_name(), "chunk": a.chunk, "batch": a.batch, "prefill_alone_ms": Tp,
           "decode_eager_ms": Td, "decode_graph_ms": Tdg, "concurrent": res}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
