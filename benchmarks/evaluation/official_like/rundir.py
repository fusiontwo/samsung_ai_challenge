"""Re-derive what can be re-derived from a result directory in the official output format.

A directory written by the official client (or by one of our clients that reuse its writers) holds rounded values
only, so most checks are "consistent within the rounding the client applied". With requests.jsonl the scores are
recomputed exactly (rouge.py); with the model's tokenizer the output token counts are too.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from . import rouge
from .records import Tokenizer, count_output_tokens


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol + 1e-9


def check_run_dir(path: str | Path, tokenizer: Optional[Tokenizer] = None) -> dict[str, Any]:
    """Findings: every place where the files disagree with the official definitions applied to the files' own
    numbers. An empty list means "consistent as far as the rounded values can tell"."""
    d = Path(path)
    findings: list[str] = []
    checked = {"tpot": 0, "score": 0, "output_tokens": 0}
    tasks = [t for st in json.loads((d / "tasks.json").read_text())["stages"] for t in st["requests"]]
    for t in tasks:
        n, ttft, e2e, tpot = t["output_tokens"], t["ttft_ms"], t["e2e_ms"], t["tpot_ms"]
        defined = t["error"] is None and ttft is not None and n > 1
        if (tpot is not None) != defined:
            findings.append(f"{t['id']}: tpot_ms {'present' if tpot is not None else 'missing'} but the definition "
                            f"says {'defined' if defined else 'undefined'} (tokens {n}, ttft {ttft}, error {t['error']})")
        elif defined:
            checked["tpot"] += 1
            # ttft_ms, e2e_ms are each within 0.05 ms of the raw values; tpot_ms within 0.05 ms of the raw TPOT
            if not _close(tpot, (e2e - ttft) / (n - 1), 0.1 / (n - 1) + 0.05):
                findings.append(f"{t['id']}: tpot_ms {tpot} != (e2e_ms - ttft_ms) / (output_tokens - 1) = "
                                f"{(e2e - ttft) / (n - 1):.4f}")
    summary_path = d / "summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text())["overall"]
        ok = [t for t in tasks if t["error"] is None]
        if s["num_requests"] != len(tasks) or s["num_errors"] != len(tasks) - len(ok):
            findings.append(f"summary counts {s['num_requests']} / {s['num_errors']} != tasks.json "
                            f"{len(tasks)} / {len(tasks) - len(ok)}")
        dur = s["duration_s"]
        if dur > 0.005:
            lo, hi = len(ok) / (dur + 0.005), len(ok) / (dur - 0.005)
            if not (lo - 5e-5 - 1e-9 <= s["req_throughput"] <= hi + 5e-5 + 1e-9):
                findings.append(f"req_throughput {s['req_throughput']} outside [{lo:.5f}, {hi:.5f}] = "
                                f"{len(ok)} ok / duration_s {dur}")
            toks = sum(t["output_tokens"] for t in ok)
            if not (toks / (dur + 0.005) - 0.05 - 1e-9 <= s["output_tok_throughput"] <= toks / (dur - 0.005) + 0.05 + 1e-9):
                findings.append(f"output_tok_throughput {s['output_tok_throughput']} != {toks} / {dur}")
        accs = [t["accuracy"] for t in tasks if t["accuracy"] is not None]
        mean = sum(accs) / len(accs) if accs else None
        if (mean is None) != (s["accuracy"] is None) or (mean is not None and not _close(mean, s["accuracy"], 1e-4)):
            findings.append(f"accuracy {s['accuracy']} != mean of the per-request accuracies {mean}")
    rows_path = d / "requests.jsonl"
    if rows_path.exists():
        by_id = {t["id"]: t for t in tasks}
        for line in rows_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["error"] is None and r.get("gold") is not None and "output" in r:
                checked["score"] += 1
                mine = round(rouge.score(r["kind"], r["output"], r["gold"]), 4)
                if r["score"] is None or not _close(mine, r["score"], 5e-5):
                    findings.append(f"{r['id']}: score {r['score']} != ROUGE-Lsum F1 of the stored output {mine}")
            if tokenizer is not None and "output" in r:
                checked["output_tokens"] += 1
                n = count_output_tokens(r["output"], tokenizer)
                if n != r["output_tokens"]:
                    findings.append(f"{r['id']}: output_tokens {r['output_tokens']} != {n} tokens of the stored output")
            t = by_id.get(r["id"])
            if t is not None and r.get("ttft_s") is not None and t["ttft_ms"] is not None \
                    and not _close(1000 * r["ttft_s"], t["ttft_ms"], 0.1):
                findings.append(f"{r['id']}: ttft_s {r['ttft_s']} and ttft_ms {t['ttft_ms']} disagree")
    return {"dir": str(d), "requests": len(tasks), "checked": checked, "findings": findings}
