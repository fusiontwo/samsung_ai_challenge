#!/usr/bin/env python3
"""Summarise `[hermes] memtrace` lines of a server.log (plugin flag HERMES_MEM_TRACE_S): peak torch live (allocated)
bytes, peak torch reserved, peak device used (cudaMemGetInfo), and the reserved - live gap (fragmentation + cache) at
the device peak. Usage: memtrace.py RUN_DIR [RUN_DIR ...]"""
import json
import sys
from pathlib import Path


def main(dirs):
    for d in dirs:
        recs = [json.loads(l.split("memtrace ", 1)[1]) for l in Path(d, "server.log").read_text().splitlines()
                if "[hermes] memtrace " in l]
        if not recs:
            print(d, "no memtrace"); continue
        dev = max(recs, key=lambda r: r["device_used"])
        print(f"{d}: n={len(recs)} live_peak={max(r['live_peak'] for r in recs):.3f} "
              f"reserved_peak={max(r['reserved_peak'] for r in recs):.3f} device_used_peak={dev['device_used']:.3f} "
              f"(at that line: live {dev['live']:.3f}, reserved {dev['reserved']:.3f}, kv {dev['kv_used_blocks']}/"
              f"{dev['kv_blocks']}, running {dev['running']}, waiting {dev['waiting']})")


if __name__ == "__main__":
    main(sys.argv[1:])
