# Bubble ranking - results/a100pod/20261210/w03-v122-next-1

Engine span 236.3 s; prefill-carrying steps 157.6 s for 1240581 tokens (7870 tok/s); decode-only steps 4265 (78.6 s).

| Bubble ID | Bubble Type | Count | Total Time s | Critical Path Cost s | Root Cause | Removable Time |
|---|---|---:|---:|---:|---|---|
| B03 | Capacity (GPU busy: 1-3 summaries decode, admitted prefill waits for KV blocks) | 1882 | 37.1 | 37.1 | a decoding summary pins its whole book; pool = 330 pages | MODEL: x(1 - n0/n) with n concurrent summaries |
| B02 | Scheduling (runnable siblings held / policy while decode-only) | 1391 | 25.3 | 25.3 | S3 hold behind an in-flight prefix, S6 budget | part (family-aware admission) |
| B04/05/12 | Launch + sync + serving inside decode-only steps (upper bound) | 4265 | 20.3 | 20.3 | 4.76 ms/step above the weight-read floor | overlaps B03/B10/B02 rows (not additive) |
| B10 | End-of-workload tail (last summary decodes alone) | 992 | 16.2 | 16.2 | last book's summary: out tokens x decode step | little (needs n>1 at the end) |
| idle | GPU idle with work queued | 1 | 0.0 | 0.0 | empty engine steps | all |
| B01 | Arrival | 0 | 0.0 | 0.0 | burst: every request is queued at t0 | 0 (not a server cost) |
| B11 | Redundant work (prefill recomputed after preemption) | 0 | 0.0 | 0.0 | 0 tokens recomputed x 0.127 ms/token (this run) | all (I-18) |

Useful work for reference: prefill-carrying steps minus recomputation = 157.6 s; B07-B09 (kernel-level) NOT MEASURED in this run.
