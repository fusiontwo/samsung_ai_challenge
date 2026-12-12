"""Join an extended Golden step trace to request lifetimes using engine monotonic time."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    requests = [json.loads(line) for line in (args.run / "requests.jsonl").read_text().splitlines()]
    if len({r["input_tokens"] for r in requests}) != len(requests):
        raise ValueError("ambiguous engine/client join by prompt length")
    ids = {r["input_tokens"]: r["id"] for r in requests}
    steps, engine = [], []
    with gzip.open(args.run / "engine_trace.log.gz", "rt") as f:
        for line in f:
            if "[hermes] step " in line:
                steps.append([float(x) for x in line.split("[hermes] step ")[1].split(",")])
            elif "[hermes] req " in line:
                req = json.loads(line.split("[hermes] req ")[1])
                if req["prompt"] in ids:
                    engine.append(req)
    if {r["prompt"] for r in engine} != set(ids) or len(engine) != len(ids):
        raise ValueError("incomplete request lifetimes")
    origin = min(r["s0"] for r in engine)
    intervals, timelines, counts = [], [], Counter()
    for r in engine:
        timelines.append(dict(id=ids[r["prompt"]], scheduled_s=r["s0"]-origin, first_engine_s=r["ft"]-origin,
                              finished_engine_s=r["end"]-origin, hit_gpu=r["hit_gpu"], hit_host=r["hit_host"],
                              preemptions=r["preempt"], max_tokens=r["max_tokens"]))
    for row in csv.DictReader((args.run / "critical_path/steps.csv").open()):
        s = steps[int(row["k"])]
        if "kv-paced" not in row["cls"]:
            continue
        # Exclude rows that start or finish during the observation interval.
        live = [ids[r["prompt"]] for r in engine if r["ft"] <= s[0]-s[1] and r["end"] >= s[0]]
        free, held, partial, outstanding, credit, need, hit = map(int, s[8:15])
        counts[free] += float(row["dt_attr"])
        intervals.append(dict(step=row["k"], end_s=s[0]-origin, attributed_s=row["dt_attr"], waiting=row["waiting"],
                              free_pages=free, partial_prefills=partial, outstanding_pages=outstanding,
                              admission_credit=credit, waiting_head_pages=need, waiting_head_hit=hit,
                              held=held, decoding_whole_interval="|".join(live)))
    write_csv(args.out / "request-lifetimes.csv", timelines)
    write_csv(args.out / "kv-pressure-steps.csv", intervals)
    print(json.dumps(dict(requests=len(timelines), steps=len(intervals), attributed_s=sum(counts.values()),
                          seconds_by_free_pages=counts), indent=2))


if __name__ == "__main__":
    main()
