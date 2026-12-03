#!/usr/bin/env python3
"""Summarise a vLLM /metrics snapshot (metrics.prom written by scripts/run_bench.sh) into the engine-side
numbers our reports need: prompt tokens, cached vs recomputed prefill tokens, prefix hit rate, preemptions,
queue / prefill / decode time sums. Usage: prom_summary.py RESULT_DIR [RESULT_DIR...]"""
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r'^(vllm:[a-zA-Z0-9_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$')


def parse(path):
    vals = {}
    for line in Path(path).read_text().splitlines():
        m = LINE.match(line.strip())
        if not m or m.group(1).endswith("_created"):
            continue
        name, labels, v = m.group(1), m.group(2) or "", float(m.group(3))
        if 'le="' in labels:
            continue
        key = name + (labels if any(k in labels for k in ("source=", "reason=")) else "")
        vals[key] = vals.get(key, 0.0) + v
    return vals


def summarize(d):
    v = parse(Path(d) / "metrics.prom")
    prompt = v.get("vllm:prompt_tokens_total", 0)
    cached = v.get("vllm:prompt_tokens_cached_total", 0)
    q, h = v.get("vllm:prefix_cache_queries_total", 0), v.get("vllm:prefix_cache_hits_total", 0)
    return {
        "dir": str(d),
        "requests_ok": v.get("vllm:request_success_total"),
        "prompt_tokens": prompt, "prompt_tokens_cached": cached,
        "prefill_tokens_computed": prompt - cached,
        "cached_fraction": round(cached / prompt, 4) if prompt else None,
        "prefix_cache_hit_rate": round(h / q, 4) if q else None,
        "generation_tokens": v.get("vllm:generation_tokens_total"),
        "preemptions": v.get("vllm:num_preemptions_total"),
        "queue_time_s_sum": v.get("vllm:request_queue_time_seconds_sum"),
        "prefill_time_s_sum": v.get("vllm:request_prefill_time_seconds_sum"),
        "decode_time_s_sum": v.get("vllm:request_decode_time_seconds_sum"),
    }


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(summarize(d)))
