# Feature status matrix (updated 2026-12-09 20:41 KST; rows before 12-09 keep their 12-08 wording)

Levels: NI = not implemented, IMPL = implemented, UT = unit/correctness tests pass (CPU or dev GPU), A100-F = runs on
the A100 and is verified active (log/instrumentation, no silent fallback), A100-ACC = accuracy gate vs BF16 on the
A100, A100-PERF = measured gain on the A100, STRESS = burst/saturation on the A100 without errors or memory breach,
SUB = in a submitted image. "Last evidence" names the run that supports the highest level reached.

| feature (flag) | level | in v1.0.4 (submitted) | last evidence | open issue |
|---|---|---|---|---|
| FP8 e4m3 KV cache (vLLM) | SUB | yes | fix-official (EXP-057) | — |
| SEG-FA2 segmented prefill attention (`seg_fa2`) | A100-PERF | yes, but **off on SM80** (Triton e4m3) | online A/B on A100: 1.73x vs FlashInfer | SM80 fix (fp8util) after v1.0.4 -> next tag |
| SEG-FA2 KV packing (`HERMES_SEG_FA2_PACK_ROWS`) | A100-F | yes (inert on SM80, see above) | EXP-057 | A100 per-piece gain: bubble bench queued |
| LL-DCE last-layer dead rows (`lldce`) | A100-F | yes | server.log "dead rows skipped" | — |
| S6 metric-exact SLO controller + EDF (`slo_controller`) | A100-PERF | yes | v1.0.2 worst TPOT 143x vs v1.0.4+fix 9.0x (EXP-057/058) | short-answer TPOT (SSE burst), probe queued |
| S3 prefix defer (`prefix_defer`) | A100-F | yes | server.log holds/junctions | — |
| Host KV tier, private pinned (`host_kv_gib`) | A100-F | yes | external prefix hits 7-14% in burst | — |
| K3 pressure-triggered KV compression (`kv_compress`) | A100-ACC | yes | burst: compacts summaries; acc 0.8486 official | per-task sensitivity on held-out (sweep) |
| Memory accounting: no scratch double count (A#1) | A100-F | no | probe: 280K -> 330K KV tokens | burst peak with larger pool (v105_all burst) |
| `max_logprobs: 0` (A#1) | A100-F | no | probe (transient 1.79 -> 1.32 GiB) | — |
| expandable segments (A#2, `expandable_segments`) | A100-F | no | probe: 351K tokens, transient 0.98 GiB | burst peak (v105_all / v105_safe) |
| Device cap guard (`device_cap_guard`) | UT | no | — | v105_safe probe + burst queued (campaign 3) |
| GDN FlashInfer SM80 fused prefill (`gdn_flashinfer_sm80`) | A100-F | no | vLLM "Using FlashInfer GDN prefill kernel"; test vs FLA rel < 2e-2 | speed (bubble bench) + accuracy (v105all-official) queued |
| EASY backfill admission (`HERMES_SLO_BACKFILL`) | UT | no | 2 unit tests | A100 saturation run (next window) |
| SPA sparse prefill attention (`spa`, GRAY 13b) | IMPL (dev) | no (guarded out of production) | dev EXP-040..056; A100 compile failure fixed (d9d6e4a) | rare catastrophic summary drift (EXP-047); not a candidate |
| KVX exact KV tier (`kv_exact`) | UT | no | dev EXP-033..035 | model says net negative |
| Embedding on CPU (`embed_on_cpu: copy`) | SUB | yes | — | — |
| FE-TOK exact parallel tokenization (`HERMES_FE_TOK`, + renderer 4) | UT | no (v1.2.3 candidate) | fuzz 8,081 texts 0 mismatches, official sample 60/60; dev A/B 20261209-next-ab: outputs 4/4 identical | A100 NOT MEASURED (campaign 19 block R, arm 7b) |
| EMB-SO stream-ordered CPU embedding gather (`HERMES_EMB_SO`) | UT | no (v1.2.3 candidate) | dev GPU 23/23 incl. mid-call failure fence + plugin fallback to the sync gather; dev A/B 4/4 identical, 0 errors | A100 NOT MEASURED (block R, arm 7c); dev latency not comparable (prefetch weight offload) |
| GDN-BV8 SM80 decode tile 8 (`HERMES_GDN_BV8`, vLLM PR #68576) | UT | no (v1.2.3 candidate) | dev GPU 6/6 bitwise (SM80 branch forced); install path active in the dev A/B | A100 bitwise check = campaign 19 step T |
