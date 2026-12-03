# NEXT_ACTIONS (ordered)

## Needs the user (cannot be done by an agent)
1. **A100 access** (or any ≥24GB GPU) for all performance numbers. The dev host's GPU is an RTX 5080 16GB; the `gpu` ssh
   host (seralab-server) did not resolve on 2026-12-04 (Tailscale/WOL?). With access: `scripts/a100_campaign.sh`.
2. **Ask the organizers (Q&A page)**: (a) is the model's built-in MTP head allowed (self-speculative, no separate model)?
   (b) does zero-copy UVA access to pinned host weights count as allowed CPU offload? (c) how is the 24GiB cap measured
   (NVML device used / per-process / cgroup)? (d) container host-memory limit? (e) is the per-request 60% floor part
   of ranking eligibility?
3. **Approve a submission tag** only after `make release-check` passes on A100 results (1 submission/day; v1.0.0
   already used 2026-12-04). Candidate when ready: `v1.0.1` = `configs/production/submission.yaml`.
4. Optional: fix the throttled wired NIC (eno1 ~1 MB/s) or keep using the Wi-Fi proxy (`scripts/dev/netproxy.py`).

## Agent work, next
1. Finish the S3 prefix-deferral A/B on the dev GPU (`results/dev-rtx5080/ab-defer-book5-r0.2`), then a 2-book interleave.
2. Dev-GPU BF16/BF16 reference on book 5 (`configs/experiments/dev/dev_ref_bf16.yaml`) → FP8-KV accuracy ratio
   (functional proxy; the release gate needs the A100 reference).
3. SGLang B2 functional start on the dev GPU (image fetch in progress); record supported hybrid prefix caching.
4. Measure non-torch growth / allocator slack; try `--kv-cache-memory-bytes` and smaller `max_num_batched_tokens`.
5. Checkpoint retention policy (`--prefix-cache-retention-interval`) experiment for prefix-divergence workloads.
6. Host prefix tier: vLLM `--kv-offloading-size` + native connector (hybrid-capable) under memory pressure (2+ books).
7. Figures 2–8 once A100 data exists (scripts read `results/`).
