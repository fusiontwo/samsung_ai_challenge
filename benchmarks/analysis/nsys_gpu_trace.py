"""Summarize Nsight Systems SQLite activities and CPU-side NVTX launch attribution."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from heapq import heappop, heappush
import json
from pathlib import Path
import sqlite3
from statistics import median


def schema(connection):
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def nvtx_intervals(connection, tables, prefix):
    if "NVTX_EVENTS" not in tables:
        return {}
    by_thread = defaultdict(list)
    query = """SELECT n.globalTid, n.start, n.end, coalesce(n.text, s.value)
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
               WHERE n.end > n.start AND n.eventType = 59 ORDER BY n.start"""
    for tid, start, stop, label in connection.execute(query):
        if label and (prefix is None or label.startswith(prefix)):
            by_thread[tid].append((start, stop, label))
    return by_thread


def launch_annotations(connection, tables, prefix):
    ranges = nvtx_intervals(connection, tables, prefix)
    result = {}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return result
    positions, active = Counter(), defaultdict(list)
    for tid, start, stop, correlation in connection.execute(
            "SELECT globalTid, start, end, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"):
        if tid not in ranges:
            continue
        intervals, heap = ranges[tid], active[tid]
        pos = positions[tid]
        while pos < len(intervals) and intervals[pos][0] <= start:
            begin, end, label = intervals[pos]
            if end > start:
                heappush(heap, (-begin, end, label))
            pos += 1
        positions[tid] = pos
        partial = []
        while heap and heap[0][1] < stop:
            entry = heappop(heap)
            if entry[1] > start:
                partial.append(entry)
        if heap:
            neg_begin, _, label = heap[0]
            # Nsight stores the process as a serialized global ID with the thread bits cleared.
            result[tid & ~0xFFFFFF, correlation] = (label, -neg_begin)
        for entry in partial:
            heappush(heap, entry)
    return result


def interval_summary(activities):
    marks = []
    for kind, start, end in activities:
        marks.extend(((start, kind, 1), (end, kind, -1)))
    active = Counter()
    bins = Counter()
    span = max(m[0] for m in marks) - min(m[0] for m in marks)
    previous = min(m[0] for m in marks)
    for ts, kind, delta in sorted(marks):
        if ts > previous:
            executing = active["kernel"] > 0
            copying = active["memcpy"] > 0 or active["memset"] > 0
            overlap = ("compute_and_copy" if executing and copying else "compute_only" if executing
                       else "copy_only" if copying else "idle")
            bins[overlap] += ts - previous
        active[kind] += delta
        previous = ts
    return {key: value / 1e6 for key, value in {"span": span, **bins}.items()}


def analyse(connection, prefix):
    tables = schema(connection)
    annotations = launch_annotations(connection, tables, prefix)
    per_call = defaultdict(list)
    shapes = defaultdict(list)
    traffic = Counter()
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError("no CUDA kernels in the export. Capture with -t cuda,nvtx")
    kernel_query = """SELECT k.start, k.end, k.globalPid, k.correlationId, s.value,
                             k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                             k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory
                      FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName"""
    for start, end, pid, corr, kernel, *launch in connection.execute(kernel_query):
        group = annotations.get((pid, corr), ("unattributed", 0))
        if end <= start or (prefix is not None and group[1] == 0):
            continue
        per_call[group].append(("kernel", start, end))
        shapes[(group[0], kernel, *launch)].append(end - start)

    for kind, details in (("MEMCPY", "b.copyKind"), ("MEMSET", "0")):
        table = f"CUPTI_ACTIVITY_KIND_{kind}"
        if table not in tables:
            continue
        query = f"SELECT b.start, b.end, b.globalPid, b.correlationId, b.bytes, {details} FROM {table} b"
        for start, end, pid, corr, size, copy_kind in connection.execute(query):
            group = annotations.get((pid, corr), ("unattributed", 0))
            if end <= start or (prefix is not None and group[1] == 0):
                continue
            per_call[group].append((kind.lower(), start, end))
            direction = {1: "H2D", 2: "D2H", 8: "D2D"}.get(copy_kind, str(copy_kind))
            traffic[group[0], f"{kind.lower()}:{direction}"] += size

    durations = defaultdict(list)
    for (group, _), activities in per_call.items():
        durations[group].append(interval_summary(activities))
    intervals = {group: {"windows": len(rows), **{f"median_{k}_ms": median(row.get(k, 0) for row in rows)
                                                    for k in ("span", "compute_only", "copy_only",
                                                              "compute_and_copy", "idle")}}
                 for group, rows in durations.items()}
    raw_traffic = [{"range": g, "kind": k, "bytes": v} for (g, k), v in sorted(traffic.items())]
    histogram = [{"range": s[0], "kernel": s[1], "grid": s[2:5], "block": s[5:8], "regs": s[8],
                  "shared_bytes": s[9], "calls": len(d), "inclusive_ms": sum(d) / 1e6}
                 for s, d in sorted(shapes.items(), key=lambda item: -sum(item[1]))]
    return {"gpu_intervals": intervals, "explicit_transfers": raw_traffic}, histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--range-prefix")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--histogram", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        summary, rows = analyse(connection, args.range_prefix)
    if not rows:
        parser.error("no kernel launches matched the selected NVTX ranges")
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    with args.histogram.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
