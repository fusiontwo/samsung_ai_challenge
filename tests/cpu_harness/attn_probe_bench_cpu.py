# Run: docker run --rm --network none --entrypoint python3 -v $PWD:/src:ro -v OUTDIR:/out ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.5 /src/tests/cpu_harness/attn_probe_bench_cpu.py
"""CPU harness for attn_probe_bench.main: CUDA events, synchronize, the probe module and vLLM's FA2 are faked; every
code path of the bench runs (interleave, pairs, records, lazy counts, edge) on tiny shapes."""
import sys, types, time, torch
sys.path.insert(0, "/src/benchmarks/micro"); sys.path.insert(0, "/src/src")
class Ev:
    def __init__(self, enable_timing=True): self.t = None
    def record(self): self.t = time.perf_counter()
    def synchronize(self): pass
    def elapsed_time(self, o): return (o.t - self.t) * 1e3 + 0.5
torch.cuda.Event = Ev
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.empty_cache = lambda: None
class P: multi_processor_count = 108; name = "fake A100"
torch.cuda.get_device_properties = lambda d: P()
torch.cuda.current_device = lambda: 0
_dev = torch.device
torch.device = lambda s: _dev("cpu")
import attn_probe_bench as apb
apb.SHAPES = [("seg_small", False, [(256, 512)]), ("causal_small", True, [(256, 256)])]
apb.EXACT = [(n, c, [(min(a, 300), min(b, 600)) for a, b in seqs]) for n, c, seqs in apb.EXACT]
apb.EDGE = tuple((n, c, [(256, 512)] if not c else [(256, 256), (128, 384)]) for n, c, _ in apb.EDGE)
def fake_fa2(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, causal, softmax_scale, out, return_softmax_lse, fa_version):
    out.zero_(); return out, torch.zeros(16, q.shape[0])
class Mod:
    def layout(self): return [4, 8, 8, 1, 2, 3, 4]
    def run(self, kind, bits, q, k, v, o, l, cu_q, cu_k, mq, mk, scale, causal, rec):
        o.zero_(); l.zero_()
        r = rec.view(-1, apb.KH + apb.NW * apb.NP)
        r[:, 0] = 1; r[:, 1] = 100; r[:, 2] = 5000; r[:, 3] = 4
        r[:, apb.KH:] = 7
        if bits & apb.COUNT:
            x = r[:, apb.KH:].view(-1, apb.NW, apb.NP); x[:, :, 0] = 3; x[:, :, 1] = 2; x[:, :, 2] = 80
apb.hx_attn.load_so = lambda p: Mod()
vf = types.ModuleType("vllm.vllm_flash_attn"); vf.flash_attn_varlen_func = fake_fa2
sys.modules["vllm"] = types.ModuleType("vllm"); sys.modules["vllm.vllm_flash_attn"] = vf
sys.argv = ["x", "--so", "fake", "--json", "/out/h.json", "--iters", "1", "--rounds", "2", "--pairs",
            "vllm,fa2_timer,hx_timer,fa2_noexp,fa2_lazyrs,fa2_halfk,fa2_halfkv,fa2_64x64_1cta", "--pair-ms", "1", "--pair-rounds", "2", "--edge"]
apb.main()
# the q77 call (KSQ): exact sweep, variant filter, KSQ pairs
sys.argv = ["x", "--so", "fake", "--json", "/out/k.json", "--iters", "1", "--rounds", "2", "--exact", "--edge",
            "--variants", "fa2_lazyrs,fa2_halfk,ksq,ksq_lazyrs,ksq_noxchg",
            "--pairs", "vllm,fa2_lazyrs,fa2_halfk,ksq,ksq_lazyrs,ksq_noxchg", "--pair-ms", "1", "--pair-rounds", "2"]
apb.main()
import json; k = json.load(open("/out/k.json"))
print("ksq run: exact rows", len(k["exact"]), "variants", list(k["shapes"][0]["variants"]), "pairs", list(k["shapes"][0]["pairs"]),
      "causal variants", list(k["shapes"][1]["variants"]), "edge ksq", [e["ksq"]["bit_identical_vs_vllm"] for e in k["edge"]])
import json; d = json.load(open("/out/h.json"))
s0 = d["shapes"][0]
print("shapes", [s["name"] for s in d["shapes"]], "pairs", list(s0["pairs"])[:4], "count", s0["variants"]["fa2_lazyrs_count"].get("timer"))
print("edge", [(e["name"], e["fa2_lazyrs_count"]["skip_rate"]) for e in d["edge"]])
