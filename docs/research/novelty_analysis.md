# Novelty analysis — what HERMES adds, honestly

Sources: `docs/research/literature_matrix.md`; vLLM v0.34.0 source (`~/src-cache/vllm-v0.34.0`, tag v0.34.0,
commit 62d4bc3). "Exists" means available in the framework or a published system; we must not claim it.

| HERMES piece | Closest prior work | What already exists | What is ours | Evidence status |
|---|---|---|---|---|
| Host-resident input embedding (explicit-copy lookup outside the CUDA graph) | FlexGen / vLLM weight offload | vLLM offloads **decoder layers** (UVA or prefetch); `embed_tokens`/`lm_head` are never offloaded | Observing that for a 248K-vocab model the embedding is 11% of weights but used only as a row gather, so moving it costs ~µs–ms per step while buying +35% KV capacity under a hard cap; explicit-copy implementation that avoids UVA (compliance) | memory effect measured (RTX 5080: −1.89 GiB weights, +1.89 GiB KV); decode cost on A100 open |
| In-flight prefix deferral with junction checkpoint for hybrid (GDN) models | **Strata** (OSDI'26) "delay hits"; Marconi (MLSys'25) junction checkpoints; vLLM align-mode `shared_prefix_boundary` | Strata delays requests whose prefix is being *loaded* (SGLang, Transformer KV). vLLM checkpoints a junction only once a *later* request detects it. | Applying the delay to a prefix still being **prefilled** in vLLM's hybrid align mode, and injecting the junction into the *running* owner so its chunking stops at the block-floored junction and caches the GDN state there — without it the deferred request could still miss (state only at the owner's prompt end). | mechanism validated on dev GPU (EXP-002/003: removes 358K tokens of duplicate prefill created by a prefill cap, no-op otherwise); no net QPS/TTFT win on dev GPU; A100 open |
| 24GiB memory plan + compliance guard | official example entrypoint | free-memory based utilisation | stricter: cap-aware, refuses forbidden options, dev-only gates | works |
| FP8 KV under the cap | vLLM `--kv-cache-dtype fp8` | everything | nothing new: chosen because 262K contexts do not fit in BF16 under 24GiB | functional; accuracy gate open |
| Planned: cost-based checkpoint retention (`prefix_cache_retention_interval` chosen from measured recompute vs state bytes) | Marconi (FLOP-aware eviction), vLLM retention interval | the knob | a policy that sets it from runtime measurements | not started |
| Planned: lossless host prefix tier for hybrid models | vLLM `OffloadingConnector` (supports HMA/Mamba in align mode), SGLang HiCache, LMCache (no hybrid in v0.34) | the connector | measuring when restore beats recompute at 24GiB and wiring it into deferral/admission | not started |

Not pursued (and why): InfiniGen (needs offline Q/K weight changes), ShadowKV / token dropping (lossy, per-request 60%
floor risk), UltraQuant 4-bit (no SM80 path in v0.34), MTP self-speculation (rules unclear → off).
