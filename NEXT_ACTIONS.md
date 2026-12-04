# NEXT_ACTIONS (ordered)

## Needs the user (cannot be done by an agent)
1. **A100 access** (or any ≥24GB GPU) for all performance numbers. The dev host's GPU is an RTX 5080 16GB; the `gpu` ssh
   host (seralab-server) did not resolve on 2026-12-04 (Tailscale/WOL?). With access: `scripts/a100_campaign.sh`.
2. **Ask the organizers (Q&A page)**: (a) is the model's built-in MTP head allowed (self-speculative, no separate model)?
   (b) does zero-copy UVA access to pinned host weights count as allowed CPU offload? (c) how is the 24GiB cap measured
   (NVML device used / per-process / cgroup)? (d) container host-memory limit? (e) is the per-request 60% floor part
   of ranking eligibility?
3. **Approve each submission tag** (1/day, KST midnight reset). v1.0.2 approved 2026-12-04 21:25 KST for the 12-05 slot
   (replaces v1.0.1, which was never pushed). The 12-06 slot is free for a follow-up the agent proposes and you approve.
4. Optional: fix the throttled wired NIC (eno1 ~1 MB/s) or keep using the Wi-Fi proxy (`scripts/dev/netproxy.py`).

## Agent work, next
1. DONE 2026-12-04: S6 metric-exact SLO controller (EXP-008/008b/008c/011), host KV tier (EXP-009/009b/011b), A100
   scheduling model (Fig. 4), SOTA survey (57 entries). **A100 first checks** when access exists: (a) S6 step-model
   calibration error and per-request TPOT/TTFT ratio on the official workload vs stock; (b) FP8+FlashInfer vs
   BF16+FA2 prefill speed (survey D: FP8 may be 0–25 % slower in attention); (c) peak GPU memory with the host tier.
2. Organizer single-run semantics: if the SLO turns out to be aggregated (mean), κ can be raised (more throughput at
   saturation); if per request, keep κ 4.5/6.5.
3. Mixed-precision KV (`--kv-cache-dtype-skip-layers`: most sensitive attention layers in BF16) if the A100 accuracy
   gate shows per-request flips; int8_per_token_head as the alternative 8-bit format.
4. Document-aware host-tier eviction and protecting the junction checkpoint (survey B idea 2).
5. Figures 5–8 once A100 data exists (scripts read `results/`).
