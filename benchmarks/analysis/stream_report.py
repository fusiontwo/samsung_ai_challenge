"""Where the time of a short streamed answer goes, on one clock (read-only).

Joins benchmarks/official/stream_probe.py (client: arrival of every SSE line) with the server's
`[hermes] stream rid=..` lines (HERMES_STREAM_TRACE: engine output timestamp, arrival in the API process, end of
processing, tokens, detokenizer ms; hand-offs to the stream generator). Both use CLOCK_MONOTONIC of the same host.

The client's TPOT is (done - first text) / (n - 1). For every request the report prints, in ms relative to the engine's
first output:
  gen      last engine output - first engine output      (true token generation after the first token: GPU + scheduler)
  detok1   detokenizer time of the first batch           (primes the DecodeStream with the whole prompt)
  lag1     client's first text - first engine output     (how late the first token reaches the client)
  lagN     client's done - last engine output            (how late the end reaches the client)
  span     client's done - client's first text           (= what TPOT measures) = gen - lag1 + lagN
  merged   tokens that reached the stream in the first hand-off
A request of which gen and span differ by more than a few ms is measured by the stream path, not by the GPU.

usage: python benchmarks/analysis/stream_report.py <run dir> [<run dir> ...] [--md out.md]"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

LINE = re.compile(r"stream rid=(\S+) prompt=(\d+) batches=(\[.*\]) handoffs=(\[.*\])\s*$")
SSE = re.compile(r"sse trace response=(\S+) frames=(\[.*\])\s*$")


def server_lines(run: Path) -> list[dict]:
    out = []
    for ln in (run / "server.log").read_text(errors="replace").splitlines():
        m = LINE.search(ln)
        if m:
            out.append({"rid": m[1], "prompt": int(m[2]), "b": json.loads(m[3]), "h": json.loads(m[4])})
    return out


def join(run: Path) -> list[dict]:
    srv, rows = server_lines(run), []
    sse = {}
    for ln in (run / "server.log").read_text(errors="replace").splitlines():
        if m := SSE.search(ln):
            sse[m[1]] = json.loads(m[2])
    for p in json.loads((run / "stream_probe.json").read_text()):
        t0, lines = p["t0_ms"], p["lines"]
        text = [x for x in lines if x[1] not in (None, "", "[DONE]")]
        if not text:
            continue
        done = t0 + p.get("done_ms", lines[-1][0])
        first_text = p.get("first_text_ms") or text[0][0]
        # one request at a time per client connection: the trace whose first output lies inside the request and whose
        # prompt length matches (the background summary is not traced: max_tokens > 128)
        c = [s for s in srv if t0 <= s["b"][0][0] <= done and abs(s["prompt"] - p["input_tokens"]) <= 8]
        if len(c) != 1:
            rows.append({"id": p["id"], "label": p["label"], "unmatched": len(c)})
            continue
        s = c[0]
        n = sum(b[3] for b in s["b"])
        client_n = p.get("client_output_tokens")
        denominator = n if client_n is None else client_n  # old captures only record engine tokens
        first, last = s["b"][0], s["b"][-1]
        span = done - (t0 + first_text)
        frames = sse.get(p.get("response_id"), [])
        done_frame = next((frame for frame in reversed(frames) if frame[2]), None)
        rows.append({
            "id": p["id"], "label": p["label"], "prompt": s["prompt"], "n": n, "client_n": client_n,
            "batches": len(s["b"]),
            "handoffs": len(s["h"]), "merged": s["h"][0][1], "text_chunks": len(text),
            "ttft": first_text, "gen": last[0] - first[0], "ipc1": first[1] - first[0], "detok1": first[4],
            "lag1": t0 + first_text - first[0], "lagN": done - last[0], "span": span,
            "sse_done_after_engine_ms": None if not done_frame else done_frame[0] - last[0],
            "sse_done_send_ms": None if not done_frame else done_frame[1] - done_frame[0],
            "sse_done_to_client_ms": None if not done_frame else done - done_frame[0],
            "tpot": span / (denominator - 1) if denominator > 1 else None,
            "gen_tpot": (last[0] - first[0]) / (n - 1) if n > 1 else None})
    return rows


def table(name: str, rows: list[dict]) -> str:
    cols = ("prompt", "n", "client_n", "merged", "text_chunks", "gen", "ipc1", "detok1", "lag1", "lagN", "span", "tpot", "gen_tpot",
            "sse_done_after_engine_ms", "sse_done_send_ms", "sse_done_to_client_ms")
    out = [f"## {name}", "", "| request | phase | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for r in rows:
        if "unmatched" in r:
            out.append(f"| {r['id']} | {r['label']} | NOT MATCHED ({r['unmatched']} server lines) |" + " |" * (len(cols) - 1))
            continue
        out.append(f"| {r['id']} | {r['label']} | " + " | ".join(
            "-" if r[c] is None else (f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")
    if any(r.get("client_n") is None and "unmatched" not in r for r in rows):
        out += ["", "Earlier captures estimate TPOT with the last SSE timestamp and engine token count.", ""]
    return "\n".join(out) + "\n"


def compare(a_name, a, b_name, b) -> str:
    """Candidate (a) against reference (b): the ratio the official metric sees and the ratio of true generation."""
    def key(rows):
        d = {}
        for r in rows:
            if r.get("tpot"):
                d.setdefault((r["id"], r["label"]), []).append(r)
        return d
    ka, kb = key(a), key(b)
    out = [f"## {a_name} / {b_name}", "",
           "| request | phase | TPOT ms | reference TPOT ms | ratio (metric) | generation ms/token | reference | ratio (generation) |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in ka:
        ref = kb.get((k[0], "alone")) or []
        if not ref:
            continue
        for r in ka[k]:
            t, g = st.median(x["tpot"] for x in ref), st.median(x["gen_tpot"] for x in ref)
            out.append(f"| {k[0]} | {k[1]} | {r['tpot']:.2f} | {t:.2f} | {r['tpot'] / t:.2f} | {r['gen_tpot']:.2f} | {g:.2f} | "
                       f"{r['gen_tpot'] / g if g else float('nan'):.2f} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="candidate first, reference second")
    ap.add_argument("--md")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    rows = [join(r) for r in runs]
    parts = [table(r.name, x) for r, x in zip(runs, rows)]
    if len(runs) == 2:
        parts.append(compare(runs[0].name, rows[0], runs[1].name, rows[1]))
    txt = "\n".join(parts)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)


if __name__ == "__main__":
    main()
