"""Does a decode step run concurrently with a prefill chunk save time on a power-capped A100? (2026-12-12, q69)

Golden on T8 spends 74.8 s in decode-only steps (14.5 ms at 1 row) next to 336 s of prefill chunks, and both phases
were seen at the 300 W board limit (prefill 307 W / 1155 MHz, decode-only 295-306 W / 1305-1320 MHz, nvidia-smi 5 s
samples aligned to the step trace). Spatial sharing (POD-Attention, NanoFlow style) only pays if the two phases leave
different resources idle AND the board has power left to drive both. This micro measures it directly instead of
assuming it.

  P  one prefill chunk of the model's dense layers: the six projection GEMMs at M = rows (7,616), with the layer counts
     of Qwen3.5-9B (gate_up / down x32, GDN in_proj_qkvz / out_proj x24, attention qkv / o_proj x8), optionally plus the
     8 full-attention FA2 calls of the chunk (non-causal against `--keys` cached keys + the causal diagonal).
  D  one decode step's weight traffic: the same weights at M = 2 (one row, n-gram k=1) plus the LM head (248,320 x
     4,096), i.e. all 15.86 GB once, no attention / GDN state (those add ~3-4 ms of KV reads at 125K context).
  Both are CUDA graphs. Modes: P alone, D alone, and N_P chunks on a normal stream with K = ratio x N_P decode steps
  on a high- or equal-priority stream, enqueued together. Saving = (N_P x t_P + K x t_D) - T_concurrent, reported per
  co-run decode step and as a fraction of the decode work. NVML SM clock and board power are sampled every 20 ms in every mode.

Weights are the real shapes but random values; D and P read the same weight tensors (as in the engine). `--scale`
shrinks every N (dev GPUs with less memory; the A100 run uses 1.0). Diagnostic only, nothing here goes into a release.
"""
from __future__ import annotations

import argparse
import json
import threading
import time

import torch

H, FFN, VOCAB = 4096, 12288, 248320
# (name, N, K, count per forward) for the BF16 dense projections of Qwen3.5-9B
SHAPES = [("gate_up", 2 * FFN, H, 32), ("down", H, FFN, 32), ("gdn_qkvz", 12288, H, 24), ("gdn_out", H, H, 24),
          ("attn_qkv", 10240, H, 8), ("attn_o", H, H, 8)]


class Nvml:
    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h, self.ok = pynvml, pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device()), True
        except Exception:  # noqa: BLE001
            pass

    def run(self, f):
        """f() runs the measured work and returns a dict; the clock / power average over its duration is added."""
        samples, stop = [], threading.Event()

        def loop():
            while not stop.is_set():
                try:
                    samples.append((self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM),
                                    self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
                                    self.nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.h)))
                except Exception:  # noqa: BLE001
                    return
                time.sleep(0.02)

        th = threading.Thread(target=loop, daemon=True) if self.ok else None
        if th:
            th.start()
        r = f()
        stop.set()
        if th:
            th.join()
        if samples:
            r["sm_mhz"] = round(sum(s[0] for s in samples) / len(samples))
            r["power_w"] = round(sum(s[1] for s in samples) / len(samples), 1)
            r["power_cap_frac"] = round(sum(1 for s in samples if s[2] & 0x4) / len(samples), 2)
        return r


def build(a):
    dev = torch.device("cuda")
    sc = a.scale
    W = {n: [torch.randn(max(64, int(N * sc)) // 64 * 64, K, device=dev, dtype=torch.bfloat16) * 0.02
             for _ in range(c)] for n, N, K, c in SHAPES}
    lm = torch.randn(max(64, int(VOCAB * sc)) // 64 * 64, H, device=dev, dtype=torch.bfloat16) * 0.02
    xp = {K: torch.randn(a.rows, K, device=dev, dtype=torch.bfloat16) for K in (H, FFN)}
    xd = {K: torch.randn(2, K, device=dev, dtype=torch.bfloat16) for K in (H, FFN)}
    yp = {n: torch.empty(a.rows, W[n][0].shape[0], device=dev, dtype=torch.bfloat16) for n, *_ in SHAPES}
    yd = {n: torch.empty(2, W[n][0].shape[0], device=dev, dtype=torch.bfloat16) for n, *_ in SHAPES}
    yl = torch.empty(2, lm.shape[0], device=dev, dtype=torch.bfloat16)
    wbytes = sum(w.numel() * 2 for ws in W.values() for w in ws) + lm.numel() * 2
    attn = None
    if a.attn:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        q = torch.randn(a.rows, 16, 256, device=dev, dtype=torch.bfloat16)
        kc = torch.randn(a.keys, 4, 256, device=dev, dtype=torch.bfloat16)
        vc = torch.randn(a.keys, 4, 256, device=dev, dtype=torch.bfloat16)
        kd = torch.randn(a.rows, 4, 256, device=dev, dtype=torch.bfloat16)
        vd = torch.randn(a.rows, 4, 256, device=dev, dtype=torch.bfloat16)
        cq = torch.tensor([0, a.rows], dtype=torch.int32, device=dev)
        ck = torch.tensor([0, a.keys], dtype=torch.int32, device=dev)

        def attn():
            for _ in range(8):
                flash_attn_varlen_func(q, kc, vc, max_seqlen_q=a.rows, cu_seqlens_q=cq, max_seqlen_k=a.keys,
                                       cu_seqlens_k=ck, causal=False, softmax_scale=256 ** -0.5,
                                       return_softmax_lse=True, fa_version=2)
                flash_attn_varlen_func(q, kd, vd, max_seqlen_q=a.rows, cu_seqlens_q=cq, max_seqlen_k=a.rows,
                                       cu_seqlens_k=cq, causal=True, softmax_scale=256 ** -0.5,
                                       return_softmax_lse=True, fa_version=2)

    def prefill():
        for n, N, K, c in SHAPES:
            for w in W[n]:
                torch.matmul(xp[K], w.t(), out=yp[n])
        if attn is not None:
            attn()

    def decode():
        for n, N, K, c in SHAPES:
            for w in W[n]:
                torch.matmul(xd[K], w.t(), out=yd[n])
        torch.matmul(xd[H], lm.t(), out=yl)

    graphs = {}
    for name, f in (("P", prefill), ("D", decode)):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                f()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        # each graph on its own capture stream = its own cuBLAS workspace: two graphs captured with the same
        # workspace deadlock when replayed concurrently (workspace semaphores of split-K kernels; dev GPU, 12-12)
        with torch.cuda.graph(g, stream=s):
            f()
        graphs[name] = g
    torch.cuda.synchronize()
    return graphs, wbytes


def alone(g, n):
    s = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    with torch.cuda.stream(s):
        e0.record()
        for _ in range(n):
            g.replay()
        e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def corun(gp, gd, n_p, k, prio_d):
    """n_p chunks on a normal stream and k decode steps on a stream of priority prio_d (-1 = high, 0 = equal), all
    enqueued at once. A back-to-back decode loop on a high-priority stream starves the chunk completely (found on the
    dev GPU): the decode work is therefore a fixed count, the T8 ratio of decode-only steps per chunk."""
    lo, hi = torch.cuda.Stream(priority=0), torch.cuda.Stream(priority=prio_d)
    t0 = torch.cuda.Event(True)
    pe, de = torch.cuda.Event(True), torch.cuda.Event(True)
    t0.record()
    lo.wait_event(t0)
    hi.wait_event(t0)
    with torch.cuda.stream(lo):
        for _ in range(n_p):
            gp.replay()
        pe.record()
    with torch.cuda.stream(hi):
        for _ in range(k):
            gd.replay()
        de.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(pe), t0.elapsed_time(de)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=7616)
    ap.add_argument("--keys", type=int, default=65536, help="cached keys per FA2 call (context of the chunk)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--min-s", type=float, default=3.0)
    ap.add_argument("--ratios", type=float, nargs="+", default=[4.0, 12.0],
                    help="decode steps per chunk co-run (T8 golden: 12.4 decode-only steps per chunk on average)")
    ap.add_argument("--out")
    a = ap.parse_args()
    nv = Nvml()
    rows = []
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "nvml": nv.ok, "scale": a.scale}), flush=True)
    for attn_on in (False, True):
        a.attn = attn_on
        try:
            graphs, wbytes = build(a)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"attn": attn_on, "error": f"{type(e).__name__}: {e}"}), flush=True)
            continue
        gp, gd = graphs["P"], graphs["D"]
        tp0 = alone(gp, 2)
        td0 = alone(gd, 10)
        n_p = max(4, int(a.min_s * 1e3 / tp0))
        n_d = max(20, int(a.min_s * 1e3 / td0))
        rp = nv.run(lambda: {"mode": "P alone", "ms": alone(gp, n_p), "n": n_p})
        rd = nv.run(lambda: {"mode": "D alone", "ms": alone(gd, n_d), "n": n_d, "weight_GB": round(wbytes / 1e9, 2)})
        rd["weight_GBps"] = round(wbytes / (rd["ms"] * 1e-3) / 1e9, 1)

        for ratio in a.ratios:
            for prio in (-1, 0):
                k = max(1, round(ratio * n_p))

                def co():
                    tpe, tde = corun(gp, gd, n_p, k, prio)
                    return {"mode": "P || D", "decode_prio": "high" if prio < 0 else "equal", "n_p": n_p, "k_d": k,
                            "t_p_end_ms": round(tpe, 1), "t_d_end_ms": round(tde, 1), "t_all_ms": round(max(tpe, tde), 1)}
                rc = nv.run(co)
                serial = n_p * rp["ms"] + k * rd["ms"]
                save = serial - rc["t_all_ms"]
                rc.update({"decode_steps_per_chunk": ratio, "serial_equiv_ms": round(serial, 1), "saved_ms": round(save, 1),
                           "saved_per_decode_step_ms": round(save / k, 3), "decode_step_alone_ms": round(rd["ms"], 3),
                           "saved_frac_of_decode": round(save / (k * rd["ms"]), 3)})
                rows.append(rc)
                print(json.dumps({**rc, "attn": attn_on}), flush=True)
        for r in (rp, rd):
            r.update({"attn": attn_on, "rows": a.rows, "keys": a.keys if attn_on else 0})
            if "ms" in r:
                r["ms"] = round(r["ms"], 3)
            rows.append(r)
            print(json.dumps(r), flush=True)
        del graphs, gp, gd
        torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
