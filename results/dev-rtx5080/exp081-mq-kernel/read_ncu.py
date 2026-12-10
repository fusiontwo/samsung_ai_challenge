"""Sums the Nsight Compute counters of exp081 per case (NVTX range): python read_ncu.py ncu.csv"""
import collections
import csv
import re
import sys
CALLS = 2
agg = collections.defaultdict(lambda: collections.defaultdict(float))
with open(sys.argv[1]) as f:
    rows = [ln for ln in f if not ln.startswith("==")]
for r in csv.DictReader(rows):
    rng = next((v for k, v in r.items() if k and k.startswith("thread Domain")), "")
    m = re.search(r":(\w+)\|(\d+)x(\d+)", rng)
    if m and r["Metric Value"] not in ("n/a", ""):
        agg[(int(m[3]), int(m[2]), m[1])][r["Metric Name"]] += float(r["Metric Value"].replace(",", "")) / CALLS
print("| rows x total context | path | KV once, MB | DRAM read, MB | L2 read, MB | L2 read hit rate | kernel time, us |\n|---|---|---:|---:|---:|---:|---:|")
for (n, tot, path), v in sorted(agg.items(), key=lambda x: (x[0][0], -x[0][1], ["stock", "pseudo", "mq", "single"].index(x[0][2]))):
    g = v.get
    rd = g("lts__t_sectors_op_read.sum", 0)
    hit = g("lts__t_sectors_op_read_lookup_hit.sum")
    miss = g("lts__t_sectors_op_read_lookup_miss.sum")
    h = "n/a" if hit is None and miss is None else f"{100 * (hit / rd if hit is not None else 1 - miss / rd):.1f}%"
    d = g("dram__bytes_op_read.sum")
    print(f"| {n} x {tot // 1000}K | {path} | {tot * 2080 / 1e6:.0f} | {'n/a' if d is None else f'{d / 1e6:.0f}'} | {rd * 32 / 1e6:.0f} | {h} | {g('gpu__time_duration.sum', 0) / 1e3:.0f} |")
