# Bubble ranking - results/a100pod/20261210/w03-v122-l1

Engine span 286.9 s; prefill-carrying steps 202.0 s for 1409399 tokens (6977 tok/s); decode-only steps 4721 (84.8 s).

| Bubble ID | Bubble Type | Count | Total Time s | Critical Path Cost s | Root Cause | Removable Time |
|---|---|---:|---:|---:|---|---|
| B03 | Capacity (GPU busy: 1-3 summaries decode, admitted prefill waits for KV blocks) | 2863 | 54.1 | 54.1 | a decoding summary pins its whole book; pool = 330 pages | MODEL: x(1 - n0/n) with n concurrent summaries |
| B11 | Redundant work (prefill recomputed after preemption) | 2 | 31.4 | 31.4 | 219353 tokens recomputed x 0.143 ms/token (this run) | all (I-18) |
| B10 | End-of-workload tail (last summary decodes alone) | 1209 | 19.8 | 19.8 | last book's summary: out tokens x decode step | little (needs n>1 at the end) |
| B04/05/12 | Launch + sync + serving inside decode-only steps (upper bound) | 4721 | 19.2 | 19.2 | 4.06 ms/step above the weight-read floor | overlaps B03/B10/B02 rows (not additive) |
| B02 | Scheduling (runnable siblings held / policy while decode-only) | 649 | 10.9 | 10.9 | S3 hold behind an in-flight prefix, S6 budget | part (family-aware admission) |
| idle | GPU idle with work queued | 2 | 0.1 | 0.1 | empty engine steps | all |
| B01 | Arrival | 0 | 0.0 | 0.0 | burst: every request is queued at t0 | 0 (not a server cost) |

Useful work for reference: prefill-carrying steps minus recomputation = 170.6 s; B07-B09 (kernel-level) NOT MEASURED in this run.
