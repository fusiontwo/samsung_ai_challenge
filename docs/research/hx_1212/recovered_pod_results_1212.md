# q65 / q66 of 2026-12-12 night: results recovered from the session transcript (raw files LOST)

Status: **RECOVERED, NOT RE-VERIFIABLE.** The two A100 sessions of 2026-12-12 02:02-03:35 KST pulled every raw file
into `/tmp/hermes-v136-val/results/a100pod/20261212-{noreuse-ab,core-ab}` and the host logs into a session scratch
directory. The dev host crashed and rebooted at ~12:00 KST; /tmp was wiped. The lines below are the ledger lines that
the session printed into its own transcript (`~/.claude/projects/.../7d169657-....jsonl`, tool results between
17:33Z and 18:00Z). Nothing else survived: no per-request CSV, no server log, no trace. Lesson recorded: pod queues
pull into the durable worktree (`/home/...`), never into /tmp.

Pods (RunPod billing API, 2026-12-12 12:20 KST): `73tk01kxpdvbfe` (q65, 02:02-03:12, 69.8 min billed, $2.45) and
`7vatiwqi4umkck` (q66, 02:05-03:35, 89.5 min billed, $3.14); A100 80GB PCIe secure, $2.09/h. Other pods billed on
the shared lab account that night (60 / 80 GB disks) belong to other members and are not ours.

## q65: T8 (no-reuse overload, 22 requests), same pod, same image base

| Run | Image | Raw QPS | Start-up | KV pool (tokens / blocks) | Own peak GiB | Gate vs same-pod cold reference |
|---|---|---:|---:|---|---:|---|
| base-nr | golden v1.3.5 (sha256:31a9730e) | **0.0509** | 163 s | 286,261 / 273 | 22.785 | official SLO PASS, accuracy PASS, memory PASS; internal 7x FAIL; 0.8x PASS |
| rc2-nr | v1.3.6-rc2 pool +0.5 GiB (sha256:37e49240) | 0.0491 | 307 s | 319,815 / 305 | 23.341 (23.722 incl. foreign) | official SLO PASS; internal 7x FAIL; 0.8x FAIL |
| mtpw-nr | v1.3.6-rc1 MTP-W (sha256:ac5a33bd) | 0.0532 | 199 s | 274,577 / 265 | n/r | official SLO PASS, accuracy_official PASS; **accuracy_internal FAIL**; internal 7x FAIL; 0.8x PASS |
| nr-ref | uncapped BF16 cold reference (sequential, concurrency 1) | 0.0435 | 58 s | - | - | - |

Promotion rule fixed before the run: PROMOTE=0 (the pool candidate is 3.5% slower than golden on T8; more KV pool
did not help on this workload, as the ceiling model predicted: +0.5 GiB = 0.3 s).

## q66: release core of the pool candidate (v1.3.6-rc2)

| Run | Raw QPS | Gate |
|---|---:|---|
| rc2-official (cold start + public sample) | 0.1082 | **slo_official FAIL** (internal 7x FAIL; 0.8x PASS); accuracy, memory, errors PASS |
| release-ref (cold uncapped reference, public sample) | 0.0499 (sequential) | - |
| rc2-burst-shuffled (T2, seed 4242) | 0.2639 | PASS (official and internal, 0.8x PASS) |
| rc2-burst (T2) | 0.2573 | not recorded |

Not reached before the pod ended: golden / MTP-W on T2, the mix, T2 repeat, golden T8 with trace, micro benchmarks.

## What this decides

- v1.3.6-rc2 (pool) is **rejected**: slower on T8 and one official-threshold SLO failure on the public sample.
- MTP-W: +4.5% raw QPS on T8 against golden on the same pod, but the internal accuracy gate failed; the user parked
  it (2026-12-12 12:30 KST: prefill GEMM + attention first, inquiry not posted).
- Golden T8 on this pod: 0.0509 (12-11 pod: 0.0531 from first send / 0.0499 client): pod-to-pod spread ~4%.
