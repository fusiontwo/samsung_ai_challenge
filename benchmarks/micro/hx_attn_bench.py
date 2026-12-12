"""HX-PV2 vs vLLM FA2 vs unmodified FA2 2.7.4 (same tile) at the SEG-FA2 call shapes of T8 (A100 micro).

Per shape: bit identity (HX vs vLLM FA2, FA2-2.7.4 vs vLLM FA2), median kernel time of interleaved rounds (CUDA
events), achieved TFLOP/s (exact pair count, causal bottom-right), and SM clock / board power sampled by NVML while
each kernel runs (efficiency against the clock-adjusted dense BF16 peak: 108 SMs x 1024 FMA x 2 x f).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hermes.kernels import hx_attn  # noqa: E402

SHAPES = [  # name, causal, [(q_len, k_len)] ; SEG-FA2: 16,384-key segments, 7,616-row chunks, packing for short C
    ("seg16k_q7616", False, [(7616, 16384)]),
    ("seg6k_q7616", False, [(7616, 6000)]),
    ("chunk_causal_7616", True, [(7616, 7616)]),
    ("ctx_causal_q7616_k23232", True, [(7616, 23232)]),
    ("seg16k_q2048", False, [(2048, 16384)]),
    ("packed_4x_q512_k4096", False, [(512, 4096)] * 4),
]


class Sampler:
    def __init__(self, period=0.01):
        self.tag, self.samples, self.stop = None, [], False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            self.nv = pynvml
        except Exception:  # noqa: BLE001
            self.nv = None
        self.t = threading.Thread(target=self.run, args=(period,), daemon=True)
        self.t.start()

    def run(self, period):
        while not self.stop:
            if self.nv is not None and self.tag is not None:
                try:
                    clk = self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM)
                    pw = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0
                    self.samples.append((self.tag, clk, pw))
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(period)

    def stats(self, tag):
        s = [x for x in self.samples if x[0] == tag]
        if not s:
            return None, None
        return statistics.median(x[1] for x in s), statistics.median(x[2] for x in s)


def flops(causal, seqs, h=16, d=256):
    pairs = 0
    for lq, lk in seqs:
        if causal:   # bottom-right: query i (0-based) of lq sees lk - lq + i + 1 keys
            pairs += lq * (lk - lq) + lq * (lq + 1) // 2
        else:
            pairs += lq * lk
    return 4.0 * pairs * h * d


def make(seqs, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    tq, tk = sum(s[0] for s in seqs), sum(s[1] for s in seqs)
    q = torch.randn(tq, 16, 256, device=dev, dtype=torch.bfloat16, generator=g)
    k = torch.randn(tk, 4, 256, device=dev, dtype=torch.bfloat16, generator=g)
    v = torch.randn(tk, 4, 256, device=dev, dtype=torch.bfloat16, generator=g)
    cq, ck = [0], [0]
    for a, b in seqs:
        cq.append(cq[-1] + a)
        ck.append(ck[-1] + b)
    return (q, k, v, torch.tensor(cq, dtype=torch.int32, device=dev), torch.tensor(ck, dtype=torch.int32, device=dev),
            max(s[0] for s in seqs), max(s[1] for s in seqs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=7)
    a = ap.parse_args()
    from vllm.vllm_flash_attn import flash_attn_varlen_func as fa2

    dev = torch.device("cuda")
    mod = hx_attn.load_so(a.so)
    props = torch.cuda.get_device_properties(dev)
    smp = Sampler()
    res = {"gpu": props.name, "sms": props.multi_processor_count, "config": list(mod.config()), "shapes": []}
    print("gpu %s, %d SMs, HX config %s" % (props.name, props.multi_processor_count, list(mod.config())), flush=True)
    for name, causal, seqs in SHAPES:
        q, k, v, cu_q, cu_k, mq, mk = make(seqs, dev)
        scale = 0.0625
        o_v = torch.empty_like(q)

        def run_vllm():
            return fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=causal,
                       softmax_scale=scale, out=o_v, return_softmax_lse=True, fa_version=2)

        o_h, o_r = torch.empty_like(q), torch.empty_like(q)
        l_h = torch.empty(16, q.shape[0], dtype=torch.float32, device=dev)
        l_r = torch.empty_like(l_h)

        def run_hx():
            mod.fwd(q, k, v, o_h, l_h, cu_q, cu_k, mq, mk, scale, causal, False)

        def run_ref():
            mod.fwd(q, k, v, o_r, l_r, cu_q, cu_k, mq, mk, scale, causal, True)

        _, l_v = run_vllm()
        run_hx()
        run_ref()
        torch.cuda.synchronize()
        bit = {
            "hx_vs_vllm": bool(torch.equal(o_h.view(torch.int16), o_v.view(torch.int16))
                               and torch.equal(l_h.view(torch.int32), l_v.view(torch.int32))),
            "fa2ref_vs_vllm": bool(torch.equal(o_r.view(torch.int16), o_v.view(torch.int16))
                                   and torch.equal(l_r.view(torch.int32), l_v.view(torch.int32))),
            "hx_vs_fa2ref": bool(torch.equal(o_h.view(torch.int16), o_r.view(torch.int16))),
            "max_abs_hx_vs_vllm": float((o_h.float() - o_v.float()).abs().max().item()),
        }
        times = {"vllm": [], "hx": [], "fa2ref": []}
        fns = {"vllm": run_vllm, "hx": run_hx, "fa2ref": run_ref}
        for f in fns.values():   # warm-up
            for _ in range(3):
                f()
        torch.cuda.synchronize()
        for r in range(a.rounds):
            order = ["vllm", "hx", "fa2ref"] if r % 2 == 0 else ["fa2ref", "hx", "vllm"]
            for key in order:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                smp.tag = (name, key)
                e0.record()
                for _ in range(a.iters):
                    fns[key]()
                e1.record()
                e1.synchronize()
                smp.tag = None
                times[key].append(e0.elapsed_time(e1) / a.iters)
        fl = flops(causal, seqs)
        row = {"name": name, "causal": causal, "seqs": seqs, "gflop": fl / 1e9, "bit": bit}
        for key in fns:
            ms = statistics.median(times[key])
            clk, pw = smp.stats((name, key))
            tf = fl / (ms * 1e-3) / 1e12
            peak = props.multi_processor_count * 1024 * 2 * (clk or 1410) * 1e6 / 1e12
            row[key] = {"ms": round(ms, 4), "ms_all": [round(x, 4) for x in times[key]], "tflops": round(tf, 1),
                        "sm_mhz": clk, "power_w": pw, "eff_vs_clock_peak": round(tf / peak, 3)}
        row["speedup_hx_vs_vllm"] = round(row["vllm"]["ms"] / row["hx"]["ms"], 4)
        row["speedup_fa2ref_vs_vllm"] = round(row["vllm"]["ms"] / row["fa2ref"]["ms"], 4)
        res["shapes"].append(row)
        print("%-26s bit hx=vllm %s ref=vllm %s | vllm %.3f ms %.0f TF/s (%s MHz, %s W, eff %.2f) | hx %.3f ms %.0f TF/s "
              "(%s MHz, eff %.2f) x%.3f | fa2ref %.3f ms x%.3f" % (
                  name, bit["hx_vs_vllm"], bit["fa2ref_vs_vllm"], row["vllm"]["ms"], row["vllm"]["tflops"],
                  row["vllm"]["sm_mhz"], row["vllm"]["power_w"], row["vllm"]["eff_vs_clock_peak"], row["hx"]["ms"],
                  row["hx"]["tflops"], row["hx"]["sm_mhz"], row["hx"]["eff_vs_clock_peak"], row["speedup_hx_vs_vllm"],
                  row["fa2ref"]["ms"], row["speedup_fa2ref_vs_vllm"]), flush=True)
        del q, k, v, o_v, o_h, o_r
        torch.cuda.empty_cache()
    smp.stop = True
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
