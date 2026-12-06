"""KVX = K3-exact (flag HERMES_KVX=1, needs HERMES_KVC=1 and HERMES_SEG_FA2=1): lossless decode-time KV release.

K3 (kv_compress.py) frees the KV blocks of long-output requests under memory pressure and lets decode attend only to
the kept ones (lossy: some books lose summary quality). KVX keeps the GPU part minimal (block 0 + the prompt tail +
generated tokens) and computes the attention over the released blocks EXACTLY on the CPU, from a pinned host copy,
then merges both partial results with their log-sum-exp (the same FP8 values the GPU would read; only the summation
order differs). Design and estimates: docs/research/qps_deepdive2/F_cpu_decode_attention.md (Track F, design A).

Lifecycle of a request r (REQ[rid] in kv_compress):
  pressure trigger -> select(): host region allocated, page ids of blocks [1, tail0) recorded, copy queued
  -> every attention layer's decode call of that step copies its pages D2H on a side stream (explicit DMA)
  -> after the 8th layer an event is recorded; once it has completed: "armed" (next step) -> "ready": K3 compaction
     with keep = [block 0] + tail; from then on every decode step runs the CPU part for this row and merges
  -> K3's scheduler hook frees blocks [1, tail0) after >= 2 compacted steps (unchanged)
  -> request removed: host region released after HOST_FREE_DELAY_S (no in-flight copy/job can still touch it).
Per step and attention layer (design A, no host blocking): at the start of FlashInferImpl.forward, a side stream
waits for the query, copies the KVX rows' queries D2H into a pinned slot, runs the CPU attention as a CUDA host
function (src/hermes/csrc/kvx_cpu_attn.cpp) and copies (o, lse) back; the main stream runs the normal attention
(FlashInfer decode over block 0 + tail, with LSE), waits for that event and merges. The CPU work overlaps the rest
of the layer's attention (prefill chunks in mixed steps).
FULL CUDA graphs would replay without these hooks: while any KVX request is live, decode steps are dispatched to
piecewise graphs (attention eager), and a request is compacted only from the step after it was armed.
Failure policy (zero-error rule): any error disables KVX; requests whose blocks were already freed are preempted
(recompute) through K3's must_preempt path; requests not yet freed simply stop being compacted.
"""
from __future__ import annotations

import collections
import os
import re
import time

ENABLED = os.environ.get("HERMES_KVX", "0") == "1"
HOST_GIB = float(os.environ.get("HERMES_KVX_HOST_GIB", "16"))
MAX_ROWS = int(os.environ.get("HERMES_KVX_MAX_ROWS", "8"))          # concurrent exact requests per step
MIN_GBPS = float(os.environ.get("HERMES_KVX_MIN_GBPS", "15"))       # self-check: below this KVX stays off
SLOTS = int(os.environ.get("HERMES_KVX_SLOTS", "24"))                # pinned job slots (>= 2 steps x 8 layers)
HOST_FREE_DELAY_S = float(os.environ.get("HERMES_KVX_HOST_FREE_DELAY_S", "5"))
COPY_CHUNK_BYTES = 32 << 20

STATS = collections.Counter()
STATE = {"enabled": ENABLED, "log": print, "rows": [], "lse": None, "merge": None, "live": 0, "attn_ord": None,
         "copies": [], "pending_free": []}
_LAYER_RE = re.compile(r"layers\.(\d+)\.")
_RT = {}        # runtime objects: lib, pool, streams, slots


def disable(where, e=None):
    if STATE["enabled"]:
        STATE["enabled"] = False
        STATS["errors"] += 1
        STATE["log"](f"kvx: DISABLED after {where}: {type(e).__name__ if e else ''}: {e}")
    # requests already reading through a compacted table must not continue without their CPU part
    from hermes.engine import kv_compress as kc
    for rid, r in list(kc.REQ.items()):
        x = r.get("kvx")
        if x and x.get("ready"):
            if r.get("freed"):
                kc.STATE.setdefault("must_preempt", set()).add(rid)
            r["keep"] = []           # stop compaction (blocks still allocated): full-context decode again
            x["ready"] = False


# ------------------------------------------------------------------------------------------------ runtime
def _runtime():
    if "lib" in _RT:
        return _RT
    import torch
    from hermes.engine import kvx_core as K
    ok, gbps, msg = K.selfcheck(page=64, n_tok=65536, min_gbps=MIN_GBPS)
    STATE["log"]("kvx: " + msg + ("" if ok else f" < {MIN_GBPS} GB/s -> KVX off"))
    if not ok:
        raise RuntimeError("self-check failed: " + msg)
    _RT["lib"] = K.lib()
    _RT["gbps"] = gbps
    t0 = time.time()
    _RT["pool"] = K.HostPool(int(HOST_GIB * 2**30))
    STATE["log"](f"kvx: pinned host pool {HOST_GIB:.1f} GiB in {time.time() - t0:.1f} s")
    dev = torch.device("cuda", torch.cuda.current_device())
    _RT["s_cpu"] = torch.cuda.Stream(dev)
    _RT["s_copy"] = torch.cuda.Stream(dev)
    _RT["slots"] = [{"q": torch.empty(MAX_ROWS, K.HQ, K.D, dtype=torch.float32, pin_memory=True),
                     "o": torch.empty(MAX_ROWS, K.HQ, K.D, dtype=torch.float32, pin_memory=True),
                     "lse": torch.empty(MAX_ROWS, K.HQ, dtype=torch.float32, pin_memory=True),
                     "o_dev": torch.empty(MAX_ROWS, K.HQ, K.D, dtype=torch.float32, device=dev),
                     "lse_dev": torch.empty(MAX_ROWS, K.HQ, dtype=torch.float32, device=dev),
                     "ev": None} for _ in range(SLOTS)]
    _RT["slot_i"] = 0
    _RT["K"] = K
    return _RT


def _attn_ordinals():
    if STATE["attn_ord"] is None:
        from vllm.config import get_current_vllm_config
        hf = get_current_vllm_config().model_config.hf_text_config
        idx = [i for i, t in enumerate(hf.layer_types) if t == "full_attention"]
        STATE["attn_ord"] = {i: k for k, i in enumerate(idx)}
    return STATE["attn_ord"]


# ------------------------------------------------------------------------------------------------ selection (builder)
def select(rid, r, i, common, page_size, block, tail0) -> list | None:
    """Called by kv_compress.compact for a pressure-selected request. Returns None while the host copy is pending,
    [] for "do not compress", or the keep list [0, tail0] once the host part is ready (compaction from now on)."""
    x = r.get("kvx")
    if x is None:
        if not STATE["enabled"]:
            return []
        rt = _runtime()
        per = block // page_size
        n_pages = (tail0 - 1) * per
        if n_pages <= 0 or STATE["live"] >= MAX_ROWS:
            return []
        K = rt["K"]
        page_bytes = K.HKV * page_size * K.D
        n_attn = len(_attn_ordinals())
        nbytes = n_attn * 2 * n_pages * page_bytes
        got = rt["pool"].alloc(nbytes)
        if got is None:
            STATS["host_pool_full"] += 1
            return []
        pages = common.block_table_tensor[i, per:tail0 * per].to(dtype=__import__("torch").long).clone()
        x = r["kvx"] = {"pages": pages, "n_pages": n_pages, "page": page_size, "page_bytes": page_bytes,
                        "off": got[0], "nbytes": got[1], "copied": set(), "event": None, "armed": False,
                        "ready": False, "tail0": tail0, "n_tok": n_pages * page_size, "t0": time.monotonic()}
        STATE["copies"].append(x)
        STATS["selected"] += 1
        return None
    if x["ready"]:
        return [0, x["tail0"]]
    if x["event"] is not None and x["event"].query():
        if not x["armed"]:
            x["armed"] = True            # dispatch sees it from the next step on (no FULL graph for KVX rows)
            STATE["live"] += 1
            return None
        x["ready"] = True
        STATS["ready"] += 1
        STATE["log"](f"kvx: {rid[:16]} prompt {r['prompt_len']}: {x['n_tok']} tokens on the CPU "
                     f"(host copy {x['nbytes'] / 2**30:.2f} GiB in {time.monotonic() - x['t0']:.2f} s), "
                     f"GPU keeps block 0 + tail from block {x['tail0']}")
        return [0, x["tail0"]]
    return None


def set_step_rows(changes, common):
    """Builder: the decode rows of this step that need the CPU part: (token index, r)."""
    rows = []
    qsl = common.query_start_loc_cpu
    for i, r in changes:
        x = r.get("kvx")
        if x and x["ready"]:
            rows.append((int(qsl[i]), r))
    STATE["rows"] = rows if STATE["enabled"] else []


def on_remove(rid, r):
    x = r.get("kvx") if r else None
    if not x:
        return
    if x.get("armed"):
        STATE["live"] = max(0, STATE["live"] - 1)
    STATE["pending_free"].append((time.monotonic(), x))


def _release_host(force=False):
    if not STATE["pending_free"]:
        return
    now = time.monotonic()
    keep = []
    for t, x in STATE["pending_free"]:
        ev = x.get("event")
        if (now - t >= HOST_FREE_DELAY_S and (ev is None or ev.query()) and x not in STATE["copies"]) or force:
            _RT["pool"].release(x["off"], x["nbytes"])
            STATS["host_released"] += 1
        else:
            keep.append((t, x))
    STATE["pending_free"] = keep


# ------------------------------------------------------------------------------------------------ copies (per layer)
def _host_view(x, ord_, kv):
    import torch
    K = _RT["K"]
    base = x["off"] + (ord_ * 2 + kv) * x["n_pages"] * x["page_bytes"]
    return _RT["pool"].view(base, x["n_pages"] * x["page_bytes"]).view(x["n_pages"], K.HKV, x["page"], K.D)


def _do_copies(ord_, k_cache, v_cache):
    import torch
    if not STATE["copies"]:
        return
    cs = _RT["s_copy"]
    cs.wait_stream(torch.cuda.current_stream())
    n_attn = len(_attn_ordinals())
    done = []
    with torch.cuda.stream(cs):
        for x in STATE["copies"]:
            if ord_ in x["copied"]:
                continue
            if k_cache.shape[2] != x["page"]:
                raise RuntimeError(f"kernel page {k_cache.shape[2]} != {x['page']}")
            per_chunk = max(1, COPY_CHUNK_BYTES // x["page_bytes"])
            for kv, cache in ((0, k_cache), (1, v_cache)):
                hv = _host_view(x, ord_, kv)
                c8 = cache.view(torch.uint8)
                for a in range(0, x["n_pages"], per_chunk):
                    b = min(a + per_chunk, x["n_pages"])
                    hv[a:b].copy_(c8.index_select(0, x["pages"][a:b]), non_blocking=True)
            x["copied"].add(ord_)
            if len(x["copied"]) == n_attn:
                ev = torch.cuda.Event()
                ev.record(cs)
                x["event"] = ev
                done.append(x)
    for x in done:
        STATE["copies"].remove(x)
        STATS["host_copies"] += 1


# ------------------------------------------------------------------------------------------------ install
def install(log=print) -> None:
    STATE["log"] = log
    import torch
    from vllm.v1.attention.backends import flashinfer as fib
    from hermes.engine import kv_compress as kc

    kc.KVX = __import__("hermes.engine.kvx", fromlist=["x"])
    Impl = fib.FlashInferImpl
    orig_fwd = Impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw):
        ord_ = getattr(layer, "_hermes_attn_ord", None)
        if ord_ is None:
            m = _LAYER_RE.search(getattr(layer, "layer_name", "") or "")
            ord_ = layer._hermes_attn_ord = _attn_ordinals().get(int(m.group(1))) if m else -1
        STATE["cur_ord"] = ord_
        if not _RT and STATE["enabled"]:
            # first forward of the worker = vLLM's startup profiling run: self-check + pinned pool before serving
            try:
                _runtime()
            except Exception as e:  # noqa: BLE001
                disable("runtime init", e)
        rows = STATE["rows"] if STATE["enabled"] else []
        job = None
        if rows and ord_ >= 0:
            try:
                job = _start_cpu(self, layer, query, rows, ord_)
            except Exception as e:  # noqa: BLE001
                disable("start", e)
        STATE["lse"] = None
        STATE["want_lse"] = job is not None
        res = orig_fwd(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw)
        STATE["want_lse"] = False
        if job is not None:
            try:
                _finish(job, output)
            except Exception as e:  # noqa: BLE001
                disable("merge", e)
        return res

    Impl.forward = forward

    Base = fib.BatchDecodeWithPagedKVCacheWrapper

    class KvxDecodeWrapper(Base):
        def run(self, q, paged_kv_cache, *args, **kw):
            if STATE["copies"] and STATE["enabled"]:
                try:
                    k_cache, v_cache = paged_kv_cache
                    _do_copies(STATE.get("cur_ord", -1), k_cache, v_cache)
                except Exception as e:  # noqa: BLE001
                    disable("copy", e)
            if STATE.get("want_lse") and not kw.get("return_lse"):
                kw["return_lse"] = True
                out, lse = super().run(q, paged_kv_cache, *args, **kw)
                STATE["lse"] = lse
                return out
            return super().run(q, paged_kv_cache, *args, **kw)

    fib.BatchDecodeWithPagedKVCacheWrapper = KvxDecodeWrapper

    # remove hook (host memory) and periodic release
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh
    MS = mh.MambaHybridModelState
    orig_rm = getattr(MS, "remove_request", None)

    def remove_request(self, req_id, *a, **kw):
        try:
            on_remove(req_id, kc.REQ.get(req_id))
            _release_host()
        except Exception as e:  # noqa: BLE001
            disable("remove", e)
        return orig_rm(self, req_id, *a, **kw) if orig_rm else None

    MS.remove_request = remove_request

    # no FULL CUDA graph while a KVX request is live (its CPU part runs in Python hooks)
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as cu
        orig_dispatch = cu.CudaGraphManager.dispatch

        def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, *a, **kw):
            if STATE["live"] > 0 and STATE["enabled"]:
                # no decode-graph lookup (uniform_token_count=None): token-keyed PIECEWISE graphs or eager
                d = orig_dispatch(self, num_reqs, num_tokens, None, num_active_loras, *a, **kw)
                if d.cg_mode == cu.CUDAGraphMode.FULL:
                    STATS["full_graph_to_eager"] += 1
                    d = cu.BatchExecutionDescriptor(cg_mode=cu.CUDAGraphMode.NONE, num_tokens=num_tokens,
                                                    num_reqs=num_reqs, num_active_loras=d.num_active_loras,
                                                    num_ubatches=d.num_ubatches)
                STATS["kvx_steps_non_full"] += 1
                return d
            return orig_dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, *a, **kw)

        cu.CudaGraphManager.dispatch = dispatch
    except Exception as e:  # noqa: BLE001
        disable("dispatch patch", e)
    log(f"kvx: installed (host pool {HOST_GIB} GiB, max rows {MAX_ROWS}, min {MIN_GBPS} GB/s)")


def _start_cpu(impl, layer, query, rows, ord_):
    import torch
    rt = _runtime()
    K, L = rt["K"], rt["lib"]
    n = len(rows)
    if n > MAX_ROWS:
        raise RuntimeError(f"{n} KVX rows > {MAX_ROWS}")
    slot = rt["slots"][rt["slot_i"]]
    rt["slot_i"] = (rt["slot_i"] + 1) % len(rt["slots"])
    if slot["ev"] is not None:
        if not slot["ev"].query():
            STATS["slot_waits"] += 1
        slot["ev"].synchronize()
    s0 = torch.cuda.current_stream()
    s1 = rt["s_cpu"]
    ev_q = torch.cuda.Event()
    ev_q.record(s0)
    idx = torch.tensor([t for t, _ in rows], dtype=torch.long).to(query.device, non_blocking=True)
    kp, vp, nt = [], [], []
    for _, r in rows:
        x = r["kvx"]
        kp.append(_host_view(x, ord_, 0).data_ptr())
        vp.append(_host_view(x, ord_, 1).data_ptr())
        nt.append(x["n_tok"])
    page = rows[0][1]["kvx"]["page"]
    ka = torch.tensor(kp, dtype=torch.int64)
    va = torch.tensor(vp, dtype=torch.int64)
    na = torch.tensor(nt, dtype=torch.int64)
    qr = torch.arange(n, dtype=torch.int64)
    with torch.cuda.stream(s1):
        s1.wait_event(ev_q)
        q3 = query.view(query.shape[0], K.HQ, K.D)
        slot["q"][:n].copy_(q3.index_select(0, idx).float(), non_blocking=True)
        rc = L.kvx_enqueue(s1.cuda_stream, slot["q"].data_ptr(), slot["o"].data_ptr(), slot["lse"].data_ptr(),
                           ka.data_ptr(), va.data_ptr(), na.data_ptr(), qr.data_ptr(), n, page, float(impl.scale),
                           float(layer._k_scale_float), float(layer._v_scale_float))
        if rc != 0:
            raise RuntimeError(f"kvx_enqueue rc {rc}")
        slot["o_dev"][:n].copy_(slot["o"][:n], non_blocking=True)
        slot["lse_dev"][:n].copy_(slot["lse"][:n], non_blocking=True)
        ev_o = torch.cuda.Event()
        ev_o.record(s1)
    slot["ev"] = ev_o
    STATS["cpu_jobs"] += 1
    STATS["cpu_rows"] += n
    return {"slot": slot, "n": n, "idx": idx, "ev": ev_o}


def _finish(job, output):
    import torch
    K = _RT["K"]
    lse = STATE["lse"]
    if lse is None:
        raise RuntimeError("decode LSE not captured (decode path is not the native FlashInfer wrapper)")
    if _RT["lib"].kvx_errors():
        raise RuntimeError("CPU attention job failed")
    torch.cuda.current_stream().wait_event(job["ev"])
    n, idx, slot = job["n"], job["idx"], job["slot"]
    o3 = output.view(output.shape[0], K.HQ, K.D)
    rows_o = o3.index_select(0, idx)
    rows_lse = lse.index_select(0, idx)
    K.merge_(rows_o, rows_lse, slot["o_dev"][:n], slot["lse_dev"][:n], lse_gpu_base2=True)
    o3.index_copy_(0, idx, rows_o)
