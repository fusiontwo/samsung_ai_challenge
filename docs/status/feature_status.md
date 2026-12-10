# Feature status matrix (rows FE-TOK / EMB-SO / GDN-BV8 updated 2026-12-10 12:10 KST; other rows keep their 12-08 / 12-09 wording)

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
| FE-TOK exact parallel tokenization (`HERMES_FE_TOK`, + renderer 4) | SUB (v1.3.0), A100-F | no | fuzz 8,081 texts 0 mismatches; active in all 28 A100 80GB PCIe runs of 12-10 that requested it (`feature_check.py`); 3 x W03 VALID as part of the staged v1.3.0 | separate A100 gain not isolated (bundle arm only) |
| EMB-SO stream-ordered CPU embedding gather (`HERMES_EMB_SO`) | SUB (v1.3.0), **not A100-F** | no | dev GPU 23/23 incl. failure fence + fallback; active in the image: validate-image of hermes:v1.3.0 and dev stress EXP-063/064 (2 x 60 requests, 0 errors); A100: correctness tests only (`test_bundle_sm80.txt`, 29 passed) | **requested but NOT active in every A100 serving run of 12-10** (28 of 28: the pod's pip install had no `csrc/`, sync gather fallback; fixed in pyproject 12-10). The submitted image runs with it: end-to-end on an A100 NOT MEASURED |
| GDN-BV8 SM80 decode tile 8 (`HERMES_GDN_BV8`, vLLM PR #68576) | SUB (v1.3.0), A100-F | no | dev GPU 6/6 bitwise; A100 80GB PCIe: installed in all 28 runs of 12-10 that requested it, 3 x W03 VALID as part of the staged v1.3.0 | separate A100 gain not isolated (bundle arm only) |
