"""CPU cost of the per-prompt-token request path in vLLM v0.34 for one long prompt (CPU only; RCR-8).
Run inside the hermes image: docker run --rm --network none -v MODEL_DIR:/model:ro -v DIR_WITH_ctr/prompts.jsonl:/w:ro
  --entrypoint python3 hermes:v1.2.2 -I /w/request_cpu_path.py   (prompts.jsonl: {"id", "prompt"} lines, git-ignored)
On a pod (no container): MODEL_DIR=/root/models/Qwen3.5-9B PROMPTS=/root/tmp/prompts.jsonl python3 -I THIS
(prompts from benchmarks/analysis/dump_official_prompts.py, written outside results/)."""
import json, os, sys, time, statistics
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(os.environ.get("MODEL_DIR", "/model"))
P = [json.loads(l) for l in open(os.environ.get("PROMPTS", "/w/ctr/prompts.jsonl"))]
print("cpus: os.cpu_count", os.cpu_count(), "affinity", len(os.sched_getaffinity(0)))
r = [x for x in P if x["id"] == "en_sum_blank/147/1"][0]
prompt = r["prompt"]
print("request", r["id"], "chars", len(prompt))


def t(fn, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3, out


ms, enc = t(lambda: tok(prompt)["input_ids"], 3)
ids = enc
N = len(ids)
print(f"tokens {N}; HF tokenizer {ms:.1f} ms ({ms * 1e3 / N:.2f} us/token)")
try:    # FE-TOK (HERMES_FE_TOK): the same ids from one encode_batch over split points
    from hermes.engine import fe_tok
    be = tok.backend_tokenizer
    ms, fids = t(lambda: fe_tok.encode_ids(be, prompt, fe_tok.PIECES), 3)
    print(f"FE-TOK encode_ids ({fe_tok.PIECES} pieces): {ms:.1f} ms; ids identical: {fids == ids}")
except Exception as e:  # noqa: BLE001
    print("FE-TOK not timed:", type(e).__name__, e)

body = json.dumps({"model": "submission", "prompt": prompt, "max_tokens": r.get("max_tokens", 16), "temperature": 0,
                   "stream": True})
ms, _ = t(lambda: json.loads(body)); print(f"json.loads body ({len(body)} B): {ms:.2f} ms")
try:
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
except Exception:
    try:
        from vllm.entrypoints.openai.protocol import CompletionRequest
    except Exception as e:
        CompletionRequest = None; print("no CompletionRequest:", e)
if CompletionRequest is not None:
    d = json.loads(body)
    ms, _ = t(lambda: CompletionRequest.model_validate(d)); print(f"pydantic CompletionRequest: {ms:.2f} ms")
    ms, _ = t(lambda: CompletionRequest.model_validate_json(body)); print(f"pydantic validate_json: {ms:.2f} ms")

ms, arr = t(lambda: np.array(ids, dtype=np.int32)); print(f"list -> np.int32: {ms:.2f} ms")
ms, _ = t(lambda: np.asarray(ids)); print(f"list -> np.asarray (int64): {ms:.2f} ms")
ms, _ = t(lambda: max(ids)); print(f"max(list): {ms:.2f} ms")
ms, _ = t(lambda: arr.tolist()); print(f"np -> list: {ms:.2f} ms")

from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.serial_utils import MsgpackEncoder, MsgpackDecoder
sp = SamplingParams(max_tokens=16, temperature=0.0)
er = EngineCoreRequest(request_id="x", prompt_token_ids=arr, mm_features=None, sampling_params=sp, pooling_params=None,
                       arrival_time=time.time(), lora_request=None, cache_salt=None, data_parallel_rank=None)
encd, decd = MsgpackEncoder(), MsgpackDecoder(EngineCoreRequest)
ms, bufs = t(lambda: encd.encode(er)); print(f"msgpack encode: {ms:.2f} ms ({sum(len(b) for b in bufs)} B in {len(bufs)} bufs)")
ms, er2 = t(lambda: decd.decode(bufs)); print(f"msgpack decode: {ms:.2f} ms; type {type(er2.prompt_token_ids).__name__}")

from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request
hf = get_hash_fn_by_name("sha256")
init_none_hash(hf)
for bs in (1088, 64):
    hasher = get_request_block_hasher(bs, hf)
    ms, rq = t(lambda: Request.from_engine_core_request(er2, hasher), 3)
    print(f"Request + block hashes (block {bs}, {len(rq.block_hashes)} hashes): {ms:.2f} ms")
ms, _ = t(lambda: Request.from_engine_core_request(er2, None), 3); print(f"Request without hasher: {ms:.2f} ms")

import tokenizers
rt = tok._tokenizer
nxt = ids[-1]
def prime_full():
    s = tokenizers.decoders.DecodeStream(ids=list(ids), skip_special_tokens=True)
    return s.step(rt, nxt)
def prime_full_np():
    s = tokenizers.decoders.DecodeStream(ids=arr.tolist(), skip_special_tokens=True)
    return s.step(rt, nxt)
ms, o1 = t(prime_full, 3); print(f"DecodeStream(full prompt) + first step: {ms:.1f} ms -> {o1!r}")
def prime_ctor():
    return tokenizers.decoders.DecodeStream(ids=list(ids), skip_special_tokens=True)
ms, _ = t(prime_ctor, 3); print(f"  ctor only: {ms:.2f} ms")
def prime_short():
    s = tokenizers.decoders.DecodeStream(ids=list(ids[-24:]), skip_special_tokens=True)
    return s.step(rt, nxt)
ms, o2 = t(prime_short, 3); print(f"DecodeStream(24-token suffix) + first step: {ms:.2f} ms -> {o2!r}")
ms, _ = t(lambda: rt.decode(ids, skip_special_tokens=True), 3); print(f"full decode of the prompt: {ms:.1f} ms")
