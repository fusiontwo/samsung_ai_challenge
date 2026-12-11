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
import subprocess

if __package__:
    from .t2_timeline import gpu_family
else:
    from t2_timeline import gpu_family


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


def timeline(connection, tables):
    """Count one copy of each span, with CPU activity shown as an intersection."""
    marks = []
    calls = Counter()
    inclusive = Counter()
    explicit_bytes = Counter()

    def add(domain, label, start, end):
        if end > start:
            marks.extend(((start, domain, label, 1), (end, domain, label, -1)))
            if domain == "gpu":
                calls[label] += 1
                inclusive[label] += end - start

    for start, end, name in connection.execute(
            "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.demangledName"):
        add("gpu", gpu_family(name), start, end)
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for start, end, kind, count in connection.execute(
                "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            label = {1: "PCIe H2D", 2: "PCIe D2H", 8: "Device copy"}.get(kind, f"CUDA copy kind {kind}")
            add("gpu", label, start, end)
            explicit_bytes[label] += count
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for start, end in connection.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET"):
            add("gpu", "CUDA memset", start, end)
    for ranges in nvtx_intervals(connection, tables, None).values():
        for start, end, label in ranges:
            add("cpu", label.split("|", 1)[0].split(" ", 1)[0], start, end)
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for start, end in connection.execute(
                "SELECT r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON s.id = r.nameId WHERE lower(s.value) LIKE '%synchronize%'"):
            add("cpu", "CUDA blocking synchronization", start, end)

    bounds = [ts for ts, domain, _, _ in marks if domain == "gpu"]
    if not bounds:
        raise ValueError("no timed CUDA activities in the export")
    start, end = min(bounds), max(bounds)
    prev = start
    active = defaultdict(Counter)
    exclusive = Counter()
    host = Counter()
    overlap = Counter()
    transfers = {"PCIe H2D", "PCIe D2H"}
    for ts, domain, label, delta in sorted(marks):
        width = min(ts, end) - max(prev, start)
        if width > 0:
            gpu = active["gpu"]
            family = (next(iter(gpu)) if len(gpu) == 1 else "Concurrent GPU families" if gpu else "GPU idle")
            exclusive[family] += width
            for name in active["cpu"]:
                host[name, bool(gpu)] += width
            if gpu.keys() & transfers:
                overlap["PCIe with kernel" if gpu.keys() - transfers - {"Device copy", "CUDA memset"}
                        else "PCIe without kernel"] += width
        active[domain][label] += delta
        if not active[domain][label]:
            del active[domain][label]
        prev = ts

    return {
        "scope": "first CUDA activity start to last CUDA activity end",
        "gpu_span_ms": (end - start) / 1e6,
        "gpu_active_ms": (end - start - exclusive["GPU idle"]) / 1e6,
        "gpu_exclusive_ms": {name: t / 1e6 for name, t in exclusive.items()},
        "gpu_inclusive_ms": {name: t / 1e6 for name, t in inclusive.items()},
        "gpu_calls": dict(calls),
        "cpu_nvtx_interval_ms": {f"{name} | {'overlaps GPU' if on else 'GPU idle'}": t / 1e6
                                 for (name, on), t in host.items()},
        "pcie_intersection_ms": {name: t / 1e6 for name, t in overlap.items()},
        "explicit_cuda_copy_bytes": dict(explicit_bytes),
        "activity_calls_by_stream": stream_calls(connection, tables),
        "measured_hbm_bytes": None,
    }


def stream_calls(connection, tables):
    rows = []
    for kind in ("KERNEL", "MEMCPY", "MEMSET", "SYNCHRONIZATION"):
        table = f"CUPTI_ACTIVITY_KIND_{kind}"
        if table not in tables:
            continue
        for pid, device, context, stream, calls in connection.execute(
                f"SELECT globalPid, deviceId, contextId, streamId, count(*) FROM {table} "
                "GROUP BY globalPid, deviceId, contextId, streamId"):
            rows.append({"kind": kind.lower(), "process": pid, "device": device, "context": context,
                         "stream": stream, "calls": calls})
    return rows


def iterations(connection, tables):
    if "NVTX_EVENTS" not in tables:
        return {}
    records = defaultdict(dict)
    for start, name in connection.execute(
            "SELECT n.start, coalesce(n.text, s.value) FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON s.id = n.textId WHERE n.end IS NULL ORDER BY n.start"):
        if not name or not name.startswith(("ITER_PLAN ", "ITER_GPU ", "ITER_DONE ")):
            continue
        kind, payload = name.split(" ", 1)
        entry = json.loads(payload)
        entry["nsys_timestamp_ns"] = start
        records[entry["iteration_id"]][kind] = entry
    return dict(records)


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
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export or .nsys-rep")
    parser.add_argument("--nsys", default="nsys", help="Nsight Systems CLI used for .nsys-rep input")
    parser.add_argument("--range-prefix")
    parser.add_argument("--timeline", action="store_true", help="also report the full capture and iteration markers")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--histogram", type=Path, required=True)
    args = parser.parse_args()
    db_path = args.trace
    if db_path.suffix == ".nsys-rep":
        db_path = db_path.with_suffix(".sqlite")
        subprocess.run([args.nsys, "export", "--type=sqlite", "--force-overwrite=true",
                        f"--output={db_path}", str(args.trace)], check=True)
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        summary, rows = analyse(connection, args.range_prefix)
        if args.timeline:
            tables = schema(connection)
            summary["timeline"] = timeline(connection, tables)
            metadata = iterations(connection, tables)
            for number, record in metadata.items():
                label = f"MODEL_FORWARD|{number}"
                record["gpu_launch_window"] = summary["gpu_intervals"].get(label)
            summary["iterations"] = metadata
    if not rows:
        parser.error("no kernel launches matched the selected NVTX ranges")
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    with args.histogram.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
