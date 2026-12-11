# Clean-up candidates in golden (v1.3.5): dead code and duplication

Status: LISTED, nothing removed. Golden = git tag `golden/v1.3.5` (35de7ca). Locations are those of branch
`hx/clean-1212` after the launcher / plugin split (behaviour-identical, see `scripts/dev/refactor_equiv.py`).
A removal needs its own commit with the proof named here re-run on that commit, and the characterisation suite
(`pytest tests/characterization`) identical.

How the evidence was produced (all CPU-only, reproducible):

- Module reachability: import graph of `src/hermes` including function-local imports, closure from the two entry
  points `hermes.server.launch` (image entrypoint, prewarm child) and `hermes.engine.vllm_plugin` (vLLM entry point
  `hermes`).
- Per-config activity: `tests/characterization/fixtures/launcher_snapshots.json` (exec environment of all 231 configs
  under `configs/`) and `tests/characterization/fixtures/plugin_inventory.json` (patches and log lines `register()`
  produces for the environment of each of the 220 configs the launcher accepts).
- Flag reads: `docs/architecture/feature_flags.json` (AST scan of every environment read in `src/hermes`).
- Shell use: grep over `scripts/**/*.sh`, `Makefile`, `docker/`.

## Dead-code candidates

| # | What | Evidence | Verdict |
|---|---|---|---|
| D1 | Empty packages `hermes.cache`, `hermes.controller`, `hermes.fallback`, `hermes.profiler` (0-byte `__init__.py`) | Created by the scaffold commit eb5daf8 (2026-12-04); no import of them anywhere in `src/`, `benchmarks/`, `tests/`, `scripts/`; not in the import closure of either entry point. Removing them changes the wheel's package list only | Safe to delete (own commit); kept |
| D2 | `logger = logging.getLogger("hermes")` in `src/hermes/engine/vllm_plugin.py` | Never read in the repository (grep `logger`, `.logger`); the plugin writes through `plugin_log._log` because vLLM reconfigures logging after plugins load | Safe to delete together with `import logging`; kept |
| D3 | `HERMES_METRICS` / config key `hermes.metrics` | Set by `engine_args.feature_env` (always "1": no config sets `metrics: false`), read by no Python file under `src/hermes`, `benchmarks`, `tests` (except the characterisation harness) and no script; feature_flags.json note "read by no Python file under src/hermes". It does appear in the `[hermes] features` stdout line, which `benchmarks/evaluation/feature_check.py` parses (it does not look at this key) | Dead flag. Removing it changes the exec environment and the features line: a launcher-snapshot change, so only as a deliberate, reviewed fixture update |
| D4 | S5 ready reserve: `src/hermes/scheduler/ready_reserve.py` install path | `register()` installs it only if `HERMES_READY_RESERVE=1` AND `HERMES_SLO != 1`. The two configs that set `ready_reserve: true` (`configs/candidates/fp8kv_cpuembed_s5.yaml`, `configs/experiments/dev/dev_submission_s5.yaml`) also enable the SLO controller, so no config under `configs/` installs it (plugin inventory: 0 of 220 configs). Reachable only by setting the variable by hand; `tests/unit/test_ready_reserve.py` covers `plan_cap` | Unreachable from configs; keep until the S5 tests and its configs are retired together |
| D5 | Branches of options that no config ever switches: `HERMES_SLO_VICTIM_MIN_DEBT=1` (slo_controller.py:118), `HERMES_SLO_PARITY_DUTY=0` (:207), `HERMES_SEG_FA2_AUTOTUNE=0` (seg_fa2_patch.py:24), `HERMES_KVC_PRESSURE_RUNNING=0` (kv_compress.py:53) | Launcher snapshot: every config yields the default; no script sets the other value | Diagnostic knobs, reachable by hand; keep, but they are the first candidates when the controller is decomposed (`SLO_CONTROLLER_DECOMPOSITION.md`) |
| D6 | Installed in golden but never exercised by golden: `last_layer_dce.install` wraps `FlashInferImpl.__init__/forward` (golden attends with `TRITON_ATTN`; the plugin's own comment says "an unused FlashInfer wrapper"); `host_embeddings._patch_mtp_embed_on_cpu` patches `Qwen3_5MultiTokenPredictor.embed_input_ids` and `TargetDependentARSpeculator.init_cudagraph_manager` (golden speculates with `ngram`, no MTP head); GDN-BV8's patched packed-decode kernel, which per the vLLM 0.34 source is reached only by non-speculative decode steps [inferred, ARCHITECTURE.md stage 10] | Plugin inventory, production trace: both patch sets are applied; argv: `--attention-backend TRITON_ATTN`, `--speculative-config {"method": "ngram", ...}` | Not dead (SEG-FA2 / MTP configs use them). Idle patches in golden; a refactor must keep them installed, or the plugin inventory changes |
| D7 | `hermes.memory.budget` (analytic memory model) and `hermes.engine.emb_so.gather_sync` | Not in the import closure of either entry point; used by `tests/unit/test_budget.py`, `benchmarks/analysis/*`, `figures/scripts/fig1_capacity_wall.py`, `Makefile` (`budget`), and by tests / micro benchmarks (`gather_sync`) | Tooling, not dead; keep |

No other unreferenced top-level definition was found (scan of every function, class and module constant of
`src/hermes` against all names used in `src`, `benchmarks`, `tests`, `scripts`: only `emb_so.gather_sync` and the
entry point `register` have no caller inside `src`). Every UPPERCASE option constant is read at least once.

## Duplication candidates

| # | What | Where | Note |
|---|---|---|---|
| U1 | Triton cache directory expression `Path(env.get("TRITON_CACHE_DIR") or Path(env.get("HOME", str(Path.home()))) / ".triton" / "cache")` | `server/prewarm.py`: `_jit_caches_empty`, `_jit_prewarm_marker` | A shared helper is behaviour-preserving but changes both ASTs (the 517a531 template introduced `_triton_cache_dir`) |
| U2 | NVML open / device handle (`HERMES_NVML_INDEX`) / shutdown | `server/resources.py`: `nvml_total_bytes`, `device_used_before_us` | Same structure, different reading; both swallow every exception |
| U3 | `1 << 30` constants | `server/resources.GiB`, `memory/budget.GiB`, local `GiB` in `engine/memory_patches._patch_device_cap_torch_limit.extend_kv_cache`, `G = float(1 << 30)` in `engine/trace._patch_mem_trace` | Cosmetic |
| U4 | EMB-SO runtime-failure fallback (drop the gatherer, keep it alive as `..._failed`, `drain()`, synchronize, log, continue with the synchronous gather) | `engine/host_embeddings.py`: `_patch_mtp_embed_on_cpu.embed_input_ids` and `_patch_embed_class.embed_input_ids` | Zero-error path; any factoring must keep the exact order (drain before synchronize) and the log texts |
| U5 | Per-module stderr loggers that differ only in their prefix | `engine/plugin_log._log`, `engine/fe_tok._log`, `scheduler/prefix_defer._log`, `scheduler/ready_reserve._log`, `scheduler/slo_controller._log`; other modules receive `log=_log` | The simulator (`benchmarks/sim/ctrl_sim.py controller_env`) replaces `slo_controller._log` and `prefix_defer._log` by name: they must stay module attributes |
| U6 | One environment variable parsed in several modules (defaults agree today) | `HERMES_LLDCE_ROWS` (pth_seg_patch.py, seg_fa2_patch.py), `HERMES_SEG_FA2_PACK_ROWS` (seg_fa2_patch.py, kernels/seg_fa2.py), `HERMES_SPA_GROUPS` / `_SAMPLE` / `_DELTA` (kernels/spa.py, kernels/spa_budget.py), `HERMES_MTP_W` / `_VOCAB`, `HERMES_LLDCE`, `HERMES_KVX`, `HERMES_SPA`, `HERMES_STEP_PROF` (vllm_plugin.register and the feature module), `HERMES_SCHED_PROF` (3 places), `HERMES_STEP_TRACE`, `HERMES_DEVICE_CAP_GIB`, `HERMES_GDN_TUNE_T`, `HERMES_MEM_TRACE_S` | Drift risk only; `feature_flags.json` lists every read site, so a diverging default would show there |
| U7 | Repeated work in `server/launch.main` | `feature_env(cfg)` is computed twice (exec env and the `features` line); `cfg.get("hermes", {}) or {}` three times (`h0`, `h`, inline) | Pure functions: merging is neutral, but it is a change of `main`'s AST; low value |
| U8 | Wrapper marker protocol on `Scheduler.update_from_output` (`_hermes_mem`, `_hermes_step` attributes copied from wrapper to wrapper) | `engine/trace.py`: `_patch_mem_trace`, `_patch_request_trace`, `_patch_step_trace` | Order-dependent; the step trace must wrap the request trace (comment in `_patch_step_trace`) |

## Stale documentation in the code (no behaviour)

- `src/hermes/engine/vllm_plugin.py` module docstring lists the features of early December (EMBED-CPU, GDN-BV8,
  EMB-SO, K3, LL-DCE, SPA, I-14, SEG-FA2) and none of FE-TOK, API-FLUSH, prefix_defer / I-16, the SLO controller,
  HOST-KV, expandable segments, the device cap guard or MTP-W.
- `src/hermes/server/launch.py` module docstring: "Compliance guard: refuse configs that set forbidden engine options
  (weight quantization, speculative decoding, ...)". Since the official Q&A of 2026-12-10 the guard allows the
  model's own MTP head and prompt lookup (`compliance.SPEC_METHODS_ALLOWED`); golden itself runs `ngram` with k = 1.

## Done on this branch (provably neutral)

- Launcher split (`config`, `compliance`, `engine_args`, `resources`, `prewarm`) and plugin split (`plugin_log`,
  `memory_patches`, `prewarm_exit`, `trace`, `kv_precision`, `gdn_patches`, `host_embeddings`), every old name
  re-exported. `refactor_equiv.py --import --ignore-annotations`: no output.
- Type hints on the launcher's function signatures (all `hermes.server` modules have
  `from __future__ import annotations`; `refactor_equiv.py` without `--ignore-annotations` lists exactly those ten
  signatures as CHANGED, plus two BINDING lines for their callers `check_compliance` and `host_kv_plan`, whose
  callee's AST now differs).
