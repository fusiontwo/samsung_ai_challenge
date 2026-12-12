"""Nsight Compute driver (diagnostic only): one launch each of vLLM's FA2, the FA2 2.7.4 probe copy (bits 0) and HX-PV2
(bits 0) at the dominant T8 SEG-FA2 shape (7,616 queries x 16,384 keys, HQ 16 / HKV 4, d 256), after a warm-up that
ncu skips (--launch-skip). Run under: ncu -k regex:"flash_fwd|fa2_probe|hx_probe" --launch-skip 3 --launch-count 3 ..."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hermes.kernels import hx_attn  # noqa: E402
from hx_attn_bench import make  # noqa: E402

so = sys.argv[1]
from vllm.vllm_flash_attn import flash_attn_varlen_func as fa2  # noqa: E402

dev = torch.device("cuda")
mod = hx_attn.load_so(so)
q, k, v, cu_q, cu_k, mq, mk = make([(7616, 16384)], dev)
o, l = torch.empty_like(q), torch.empty(16, q.shape[0], dtype=torch.float32, device=dev)
rec = torch.full((60 * 16 * (4 + 64),), -1, dtype=torch.int64, device=dev)
calls = [
    lambda: fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=False,
                softmax_scale=0.0625, out=o, return_softmax_lse=True, fa_version=2),
    lambda: mod.run("fa2", 0, q, k, v, o, l, cu_q, cu_k, mq, mk, 0.0625, False, rec),
    lambda: mod.run("hx", 0, q, k, v, o, l, cu_q, cu_k, mq, mk, 0.0625, False, rec),
]
for c in calls:   # warm-up (skipped by --launch-skip 3)
    c()
torch.cuda.synchronize()
for c in calls:
    c()
torch.cuda.synchronize()
print("ncu driver done")
