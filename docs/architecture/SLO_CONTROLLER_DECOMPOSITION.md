# SLO controller decomposition (proposal)

Status: design proposal only; no code is changed by it. It describes **golden/v1.3.5** (commit 35de7ca, the release
that passed the official evaluation). On branch `hx/clean-1212` (checked 2026-12-12) `src/hermes/scheduler/`,
`benchmarks/sim/ctrl_sim.py` and `tests/unit/test_slo_controller.py` are byte-identical to golden (`git diff
golden/v1.3.5`). The vLLM plugin was split after golden (5286f22), so plugin line numbers are golden's unless noted.

Labels: plain statements were read in the code. **[INFERRED]** = a consequence derived from the code, not tested.
**[MODEL]** = counted in the decision-trace fixtures (ctrl_sim, simulated costs, 23 cases; not a measurement).

References: `slo:plan_step:1053` = `src/hermes/scheduler/slo_controller.py`, function, line of its `def` (golden);
`slo:plan_step:1076-1104` = a line range inside that function; a bare `slo:1360` or `test:1349` = one line, and a bare
number in a policy section refers to `slo_controller.py`. `pd:` = `src/hermes/scheduler/prefix_defer.py`; `sim:` =
`benchmarks/sim/ctrl_sim.py`; `test:` = `tests/unit/test_slo_controller.py`; `plugin:` = golden
`src/hermes/engine/vllm_plugin.py`; `dt:` = `tests/characterization/decision_trace.py`. Policy IDs follow the
header of `configs/production/submission.yaml`, `docs/compliance_matrix.md` rows 12, 12a-12f and
`docs/architecture/feature_flags.json`.

## 1 Overview

### 1.1 Installation and wrapper chains

`plugin:register:46` installs, in this order (a later install wraps the earlier one):

1. Diagnostics, off in production: step / request trace wrap `Scheduler.update_from_output` (plugin:61-62).
2. `pd:install:169` if `HERMES_PREFIX_DEFER=1` (plugin:97-101): wraps `Scheduler._handle_blocked_waiting_request`;
   if `PIN`, also `Scheduler.schedule` (pd:214-225: `unpin_due` after the stock schedule).
3. S5 `ready_reserve.install` only if `HERMES_READY_RESERVE=1` **and** `HERMES_SLO!=1` (plugin:102-104). Production
   runs S6, so S5 is never installed; its successor is `slo:plan_step` lines 1226-1230 (long-prefill cap) with a copy
   of `ready_remainders` (slo:497 vs `ready_reserve.py:41`).
4. `slo:install:1233` if `HERMES_SLO=1` (plugin:168-171): wraps `Scheduler.schedule` and
   `Scheduler.update_from_output` (guard `Scheduler._hermes_slo`), logs `slo: installed (...)` (slo:1422-1431).
5. Diagnostic `sched_prof` outermost (plugin:172-176).
6. Lazily, in the first `schedule()` with `OVERCOMMIT`: `slo:install_overcommit:919` replaces the instance
   attribute `kv_cache_manager.allocate_slots` (flag `self._hermes_oc`, slo:1327-1329).

| Method (production) | Outer to inner |
|---|---|
| `Scheduler.schedule` | slo `install.<locals>.schedule` -> pd `install.<locals>.schedule` (then `unpin_due`) -> stock |
| `Scheduler.update_from_output` | slo `install.<locals>.update_from_output` -> stock |
| `Scheduler._handle_blocked_waiting_request` | pd `install.<locals>._handle_blocked_waiting_request` -> stock |
| `kv_cache_manager.allocate_slots` (instance) | slo `install_overcommit.<locals>.allocate_slots` -> stock |

`sim:Sim.run:1251` installs in the same order on a fresh subclass of `StockScheduler`. The closure qualnames of the
first three rows are recorded by `tests/characterization/plugin_inventory.py`; the fourth is installed at run time and
is not.

### 1.2 One `schedule()` call (`slo:install.schedule:1247`)

| # | Lines | Phase | Runs when | Effect |
|---|---|---|---|---|
| 1 | 1248-1250 | setup | always | `st = state(self)` (`_State` on `self._hermes_slo_state`); `now = time.monotonic()`; `_DEC_TOK[0] = 1 + num_spec_tokens` |
| 2 | 1251-1263 | S14 settle | `SETTLE_QUIET_S > 0` | `settle_note`, `settle_hold` (may call `edf_reorder`), `settle_episode` |
| 3 | 1264-1293 | empty step | S14 hold, or `DEFER_S > 0` and `defer_next_step` | stock schedule with budget 0, pending entry, **return** (phases 4-10 skipped) |
| 4 | 1295-1299 | EDF (+S11) | `EDF` | `edf_reorder(st, self, now, time.time())` permutes `waiting` |
| 5 | 1300-1306 | EASY backfill | `BACKFILL` (off) | permutes `waiting` |
| 6 | 1307-1313 | `plan_step` | chunked prefill and `self.running` | budget or None, long cap; reorders `running`; sets `st.kappa`, `st.bank_run` |
| 7 | 1314-1324 | I-17 sibling step | `SIB_RESERVE`, waiting and running | `(sib_skip, budget)`; `sib_skip` -> long cap 0 |
| 8 | 1325-1354 | I-13/I-18 pacing | `OVERCOMMIT` | installs the allocate wrapper once; `oc_must_pace(...) and budget != dec_budget(decodes) and not sib_skip` -> `pace_prefill` lowers budget, long cap 0, I-18 idle timer |
| 9 | 1355-1371 | apply | always | `max_num_scheduled_tokens = budget`; `long_prefill_token_threshold = long_cap` if tighter; `next_decode_eligible_step = current_step + 2` for `sib_skip`; stock schedule; `finally` restores all three |
| 10 | 1372-1379 | bookkeeping | not failed | `step_shape(out)` -> `st.pending.append((out, now, shape, pred, emit))` |

Inside phase 9 the stock scheduler calls the pd hold hook for each waiting head and, on a whole-prompt admission, the
allocate wrapper (slo:925-951): if the stock call fails with `full_sequence_must_fit`, `overcommit_credit` is computed
and, if positive, the call is retried with `block_pool.get_num_free_blocks` returning `real() + credit` on its **first**
call only. After the stock schedule, pd's wrapper runs `unpin_due` (pin release, then unpin).

`update_from_output` (slo:1382-1417): stock first; the pending entry is found by identity (`p[0] is
scheduler_output`); if the step had tokens, `model.observe(*shape, now - max(t_sched, last_update))`; first-token
times for `emit` ids; `last_update = now`; `first` pruned at `4 * max(len(requests), 16)`; `STATS["updates"]`; every
`LOG_EVERY` updates the line `kappa=.. stats={dict(STATS)} model={summary}` (captured in the trace fixtures).

### 1.3 Error semantics (part of the behaviour to preserve)

| Where | On exception |
|---|---|
| settle (1257-1261), defer check (1267-1271) | ignored; `settle_errors` / `defer_errors`; first one logged |
| defer path bookkeeping (1290-1292), step bookkeeping (1377-1379), `plan_step` (1310-1313), `update_from_output` (1414-1416) | `st.failed = True`: controller off for this scheduler for good |
| `edf_reorder` (1298-1299) | logged **every** time, no counter, not disabled |
| `shed_order` inside EDF (617-620) | EDF order kept; `shed_errors` |
| backfill, sibling step, pacing, `kv_pressure` | ignored; `backfill_errors`, `sib_errors`, `oc_errors`, `kvp_errors` |
| `overcommit_credit` in the allocate wrapper (931-935) | admission unchanged; `oc_errors` |
| `sibling_reserve` in pacing / credit (887-892, 842-845) | reserve 0; `sib_errors` |
| stock `schedule` | propagates after the `finally` restore |

`st.failed` gates phases 2-8 and 10 and `update_from_output`, but **not** the allocate wrapper (see section 5, item 6).
ctrl_sim's strict mode (sim:Sim.run:1268-1271) fails a run on `st.failed` or any `STATS` key ending in `_errors`.

### 1.4 State

`_State` (slo:375, one per scheduler):

| Field | Written by | Read by |
|---|---|---|
| `model` (`StepModel`) | `update_from_output` (observe) | pacing, kappa, EDF/S11, sprint, step cap, backfill, wrapper (predict) |
| `first` {rid: t} | `update_from_output`, `decode_allowance` (first_fallback, 1036-1039) | `decode_allowance`, sprint (1126) |
| `pending` deque `(out, t_sched, shape, pred, emit)` | wrapper (1285-1289, 1376) | `update_from_output`; `inflight_end/_tokens/_remaining` (391-404) |
| `last_update` | `update_from_output` | `inflight_end`, `inflight_remaining`, observe dt |
| `kappa` | `plan_step` (1078-1113) | `decode_allowance`, S11 stretch (539); dt records `k` |
| `failed` | wrapper / update error paths | every phase; dt, sim |
| `oc_idle_t0` | `oc_must_pace`, wrapper (1345-1350) | `oc_must_pace` |
| `bank_run` | `plan_step` banking (1206-1213) | `plan_step` |
| `shed_shared` {(rid, leader rid): tokens} | `shed_order` (cleared at 4096) | `shed_order` |
| `seen`, `settle_t0`, `settle_why`, `settle_ep` | S14 functions | S14; `sim:Sim._loop:1329-1336` reads `seen`; dt records `settle_why` |
| `trace_bind` (not declared in `__init__`) | `plan_step` under `TRACE` | `plan_step` TRACE line |

Module-level state:

| Module | Name | Kind | Notes |
|---|---|---|---|
| slo | `STATS` (232) | `Counter`, 42 keys | insertion order is visible in the LOG_EVERY line text |
| slo | `_DEC_TOK` (176) | list `[1 + k]` | set every schedule; rebound by `test:1349` |
| slo | `_SIB_SEEN` (705) | dict rid -> t | per process, not per scheduler |
| slo | `_SIB_CACHE` (706) | list `[(id(sched), current_step), result]` | one `sibling_reserve` result per step key |
| slo | `_SIB_STEP` (708) | dict ids / fails / until | sibling-step livelock guard |
| pd | `_PINS` (38), `_HELD` (39), `_DIAG` (40), `STATS` (47, fixed keys) | dicts | |

On vLLM objects: scheduler `_hermes_slo_state`, `_hermes_oc`; request `_hermes_hold_t0`, `_hermes_hold_expired`
(pd; `_hermes_hold_t0` is also read by the step trace), owner `shared_prefix_boundary` (pd:204),
`next_decode_eligible_step` (slo:1365/1371); per call `max_num_scheduled_tokens`,
`scheduler_config.long_prefill_token_threshold`; per retry `block_pool.get_num_free_blocks` (instance attribute).

`ctrl_sim.controller_env` (sim:629-659) treats as resettable: every UPPERCASE bool/int/float/str attribute of `slo`
(`_scalar_options`, sim:493; exactly the 61 options below) and every dict/list/set/deque attribute of `slo` and `pd`
(`_mutable_state`, sim:497: `STATS`, `_DEC_TOK`, `_SIB_CACHE`, `_SIB_SEEN`, `_SIB_STEP`; pd `STATS`, `_DIAG`,
`_HELD`, `_PINS`), reset **in place** by `_reset_state` (sim:508). It also rebinds `slo.time`, `slo._log`,
`pd.time`, `pd._log`, `pd.PIN` for the duration of a run.

### 1.5 Options (read once at import)

All 61 `slo` options are `NAME = parser(os.environ.get("HERMES_SLO_<ENV>", "<default>"))` on one line;
`sim:env_option_map:563` parses exactly these lines of `slo_controller.py` with a regex to turn a config into a
policy. Prod = value set in `configs/production/submission.yaml` `hermes.env` ("-" = default). Log = printed in the
`slo: installed` line.

| Constant (line) | ENV suffix | Default | Prod | Log | Policy |
|---|---|---|---|---|---|
| KAPPA (44) | KAPPA | 4.5 | 3.0 | y | kappa |
| KAPPA_MAX (45) | KAPPA_MAX | 6.5 | 6.0 | y | kappa |
| TTFT_TARGET (46) | TTFT_TARGET | 6.0 | 4.0 (inert, 5.1) | y | kappa S7 law |
| KAPPA_EMERG (49) | KAPPA_EMERG | 0 | - | y | kappa S7 |
| SAFETY (50) | SAFETY | 0.85 | - | y | pacing, sprint guard |
| MARGIN_S (51) | MARGIN_S | 0.003 | - | n | pacing, sprint guard |
| MIN_PREFILL (52) | MIN_PREFILL | 64 | - | y | pacing, ready-first, sibling, long cap |
| READY_MAX_TOKENS (53) | READY_MAX_TOKENS | 4096 | - | y | ready set |
| WINDOW (54) | WINDOW | 64 | - | n | every queue scan |
| T_MAX_S (55) | TMAX_S | 0 | 1.5 | y | step cap |
| LOG_EVERY (56), TRACE (57) | LOG_EVERY, TRACE | 500, 0 | - | n | observation |
| EDF (58) | EDF | 1 | - | n | EDF |
| EDF_FACTOR (59) | EDF_FACTOR | 10 | 10 | y | EDF |
| EDF_SHED (68) | EDF_SHED | 0 | 1 | y | S11 |
| SHED_FACTOR (69), SHED_MAX_WAIT_S (70) | SHED_FACTOR, SHED_MAX_WAIT_S | 10, 900 | - | y | S11 |
| SHED_SLACK (76) | SHED_SLACK | 0 | 0.03 | y | S13 |
| BACKFILL (77) / BACKFILL_MAX (78) | BACKFILL / BACKFILL_MAX | 0 / 8 | - | y / n | backfill |
| UNIFORM (81) | UNIFORM | 0 | - | y | pacing |
| SPRINT_N (89), SPRINT_T (90) | SPRINT, SPRINT_T | 0, 0.4 | 128, 2.5 | y | I-12 |
| SPRINT_GUARD (94), SPRINT_GUARD_NEXT (97) | same | 0, 0 | 1, 1 | y | S7, S10 |
| SHORT_MAX (98) | SHORT_MAX | 128 | - | y | sprint; long-decode test |
| DEC_CAP_S (109) | DEC_CAP_S | 0.04 | - | n | pacing |
| DEC_REF_Q (113) / DEC_REF_MIN (114) | same | 0 / 16 | 0.25 / - | y / n | S10 |
| OVERCOMMIT (115) / OC_RESERVE (116) | same | 0 / 2 | 1 / - | y / n | I-13 |
| VICTIM_MIN_DEBT (118) | same | 0 | - | n | I-13 victim |
| BANK (127), BANK_FRAC (128), BANK_MAX (129) | BANK, BANK_FRAC, BANK_MAX_STEPS | 0, 0.9, 32 | 1, -, - | y | I-19 |
| OC_PACE_IDLE (131) / OC_IDLE_WAIT_S (132) | same | 0 / 2.0 | 1 / - | y / n | I-18 |
| KAPPA_KV (139) | KAPPA_KV | 0 | - | n | I-15 |
| REF_STEP_RATIO (147) | same | 1.0 | 0.85 (inert, 5.1) | y | S7 |
| REF_DEC0 (161), REF_DEC_CTX (162) | same | 0, 0 | 0.01186, 0.01986 | y | S12 |
| OWN_CAL0 (163), OWN_CAL_CTX (164) | same | 0.01344, 0.0126 | same as default | y | S12 |
| REF_PF_RATIO (165) / REF_ABS (170) | same | 1.0 / 0 | 1.08 / - | y | S12 |
| READY_FIRST (192) | same | 0 | 1 | y | S7-A2 |
| T_MAX_FLOOR (196) | TMAX_FLOOR | 1088 | - | n | step cap |
| KAPPA_PARITY (205), PARITY_GAIN (206), PARITY_DUTY (207) | same | 0, 1.0, 1 | 1, -, - | y | S8 |
| DEFER_S (216) | DEFER_S | 0 | - | y | S9 |
| SETTLE_QUIET_S (227), SETTLE_MAX_S (228), SETTLE_MIN_TOKENS (230) | same | 0, 2.5, 32768 | 0.3, 2.5, 32768 | y | S14 |
| SIB_RESERVE (699) | same | 0 | 1 | y | I-17 |
| SIB_RESERVE_MAX, SIB_REST_MAX, SIB_EXTRA, SIB_NEAR, SIB_MAX_S, SIB_BACKOFF_S (700-707) | same | 32, 4096, 2, 16384, 8, 2.0 | - | n | I-17 |

prefix_defer (`HERMES_PREFIX_*`): `MIN_SHARED_BLOCKS` (pd:23, `DEFER_MIN_BLOCKS`, 2), `MAX_HOLD_S` (pd:24,
`DEFER_MAX_S`, 600), `PIN` (pd:35, `PIN`, 0, prod 1), `PIN_MAX_S` (pd:36, 30), `PIN_MAX_FRAC` (pd:37, 0.15); the first
two are printed by plugin:100-101, the last two by the pin line pd:226. Switches outside the modules: `HERMES_SLO=1`,
`HERMES_PREFIX_DEFER=1` (launcher `feature_env`).

19 options are **not** printed in the installed line (Log = n). A change of any option still shows up in
`plugin_inventory.py`, whose `constants` section lists every UPPERCASE scalar of every hermes module that differs from
its default, keyed by module (`hermes.scheduler.slo_controller.KAPPA`).

### 1.6 Users of the module surface outside the module

| Consumer | Names |
|---|---|
| step trace, `HERMES_STEP_TRACE=2` (plugin:`_step_trace_ext`:579-610; since 5286f22 `src/hermes/engine/trace.py:152`) | `_outstanding_blocks`, `overcommit_credit`, `expected_hit`, `_need_blocks` |
| `src/hermes/engine/kv_compress.py:459,476` (K3, off) | `expected_hit`, `_outstanding_blocks` |
| `benchmarks/analysis/step_model_error.py:128` | `StepModel` |
| `sim` | `install`, `STATS`, `SETTLE_QUIET_S`, `SETTLE_MAX_S`, `time`, `_log`, all options, `_State.seen`, `_State.failed` |
| `dt` | `STATS`, `_State.kappa/settle_why/model/failed/bank_run/oc_idle_t0`, pd `STATS` |
| `benchmarks/evaluation/feature_check.py:79-171` | text of the installed line (`SLO_ECHO`, `SLO_NUM`, `bank=`) |
| `test:` | 39 names incl. `_State`, `_SIB_*`, `dec_budget`, `install_overcommit`; monkeypatches options, `_DEC_TOK`, `shed_order`, `expected_hit`, `_log` |
| `tests/unit/test_prefix_defer.py` | `find_inflight_owner`, `shared_hash_blocks`, `pin_hit`, `unpin_due`, `_PINS`, `_HELD`, `STATS`; monkeypatches `PIN_MAX_S` |

## 2 Policies

Common to all: pure scheduling. No policy reads or changes prompt, `max_tokens`, sampling or outputs, and none
rejects a request; the outputs are limited to the per-call token budget, the long-prefill cap, the order of
`running` / `waiting`, a per-request step gate, held admissions, block references and empty steps. Every budget set
is between 0 and the configured `max_num_scheduled_tokens` (`plan_step` returns `min(budget, budget0)`;
`sibling_step` and `pace_prefill` never exceed their input). "Trace" lines give `STATS` totals summed over the 23
fixtures [MODEL].

### 2.1 Step bookkeeping and step-time model (S6 base)

- Purpose: predict step times online (decode-only and mixed) and keep what is in flight, for every other policy.
- Code: `slo:StepModel:242` (`predict_decode:267`, `decode_ref:271`, `predict:285`, `prefill_time:292`,
  `max_prefill:300`, `observe:313`, `_refit:327`, `summary:364`); `slo:_State:375` (`inflight_end:391`,
  `inflight_tokens:396`, `inflight_remaining:399`); `slo:step_shape:472`; wrapper 1372-1379; `update_from_output`.
- Options: `DEC_REF_Q`, `DEC_REF_MIN` (S10, see 2.6), `LOG_EVERY`. Hard-coded: window 400, refit every 8, prior weight
  0.3, trim at 2x fit + 0.01 s, observations with dt <= 0 or > 120 s dropped.
- Inputs: scheduler output shapes, wall time between updates. Outputs: predictions; `first` times.
- Invariants: refit by `numpy.linalg.lstsq` over the deques in insertion order (bits depend on BLAS: `dt` records the
  environment); coefficients clipped at 0, intercept falls back to the previous one.
- Coupling: read by nearly every policy; fed back by all (any change of step shapes changes later predictions).
- Tests: test:10, 21, 451, 1063, 1091. Trace: `updates` 174,826; `prefill_tail1` 24 [MODEL].

### 2.2 Running order: decodes first, prefills SRPT, victim order (S6, I-13)

- Purpose: decodes before prefills; running prefills shortest-remaining first (cached follow-ups finish first).
- Code: `slo:plan_step:1055-1069`; `running[:] = decodes + prefilling` only when a prefill runs.
- Options: `VICTIM_MIN_DEBT` (off): the prefill with the fewest computed tokens is moved last (vLLM preempts
  `running[-1]`).
- Outputs: order of `sched.running`, consumed by the stock scheduler, `sibling_step`, `pace_prefill` (serves prefills
  in running order) and the sprint (keeps this order behind the sprinters).
- Tests: test:664 (victim). Trace: dt field `run` records the order after every plan; `victim_reordered` 0.

### 2.3 EDF deadline order (S6) and overload order (S11, S13)

- Purpose: start cold waiting documents in deadline order; under overload, serve first the largest set that can still
  meet its bound (Moore-Hodgson), the rest after in deadline order.
- Code: `slo:edf_reorder:594`, `slo:shed_order:528`; called by the wrapper (1295-1299) and by `settle_hold` (435-437).
- Options: `EDF` (on), `EDF_FACTOR` 10, `REF_PF_RATIO` 1.0 -> 1.08 (S12), `EDF_SHED` 0 -> 1, `SHED_FACTOR` 10,
  `SHED_MAX_WAIT_S` 900, `SHED_SLACK` 0 -> 0.03 (S13), `PARITY_DUTY` (stretch in S11), `SHORT_MAX`, `WINDOW`.
- State: `st.shed_shared`; reads `st.kappa` (previous step's value), `st.pending` via `inflight_remaining`.
- Inputs: arrival time (wall clock), prompt length, `block_hashes`, expected hits (`expected_hit` -> pd owner
  junction), running prefills' remaining work, model `prefill_time`.
- Outputs: permutation of the plain-WAITING, not-started slots among the first `WINDOW` waiting requests
  (`remove_requests` + `prepend_request` in reverse).
- Invariants: only fresh plain-WAITING slots move; key `(deadline, slot index)`; S11 returns the EDF order itself when
  nothing is late; a job that waited `SHED_MAX_WAIT_S` is never moved back; a document and the waiting requests
  sharing its first block hash are one job.
- Coupling: runs before `plan_step`, so the kappa projection, ready set, sibling reserve and vLLM's whole-prompt
  admission all see the EDF order; S11's duty stretch duplicates the S8 formula (5.4b).
- Tests: EDF test:187, 198, 222, 245, 1318; S11/S13 test:1178-1275 (10 tests incl. error path 1255).
  Trace: `edf_reorders` 2,654 (23 cases); `shed_reorders` 29,197 (5 cases); dt field `wait`.

### 2.4 EASY backfill (off in production)

- Purpose: move short waiting jobs ahead of a head whose prompt does not fit, if they finish before the head's
  predicted reservation.
- Code: `slo:easy_backfill:956`; wrapper 1300-1306. Options: `BACKFILL` 0, `BACKFILL_MAX` 8, `TRACE`.
- Inputs: free blocks, `_need_blocks`, `_freeable_blocks`, `r.max_tokens` (not `sampling_params`), model.
- Outputs: permutation of plain waiting slots. Tests: test:304, 310. Trace: never runs.

### 2.5 Kappa law: TTFT pressure (S6/S7), margin parity (S8), overload stage (S7), KV-pressure kappa (I-15)

- Purpose: choose this step's kappa (TPOT allowance multiplier) from the projected worst TTFT ratio of the queue.
- Code: `slo:plan_step:1076-1104` (projection 1080-1094, S8 1095-1098, S7 law 1099-1101, emergency 1102-1104),
  `slo:plan_step:1106-1114` + `slo:kv_pressure:673` (I-15).
- Options: `KAPPA` 4.5 -> 3.0, `KAPPA_MAX` 6.5 -> 6.0, `KAPPA_PARITY` 0 -> 1, `PARITY_GAIN` 1.0, `PARITY_DUTY` 1,
  `TTFT_TARGET` 6.0 -> 4.0 (only in the S7 law branch: inert in production), `KAPPA_EMERG` 0, `KAPPA_KV` 0,
  `REF_PF_RATIO`, `SHORT_MAX`, `WINDOW`.
- State: writes `st.kappa` (reset to `KAPPA` at every plan); reads the previous kappa for the duty stretch.
- Inputs: running prefills, first `WINDOW` waiting requests with `expected_hit`, `t_start - now`, wall clock minus
  arrival, model `prefill_time`, `ref_ratio(0.1)` (fixed 0.1 Mtok context).
- Outputs: `st.kappa`, which only scales the TPOT target (2.6). Invariant: `KAPPA <= kappa <= KAPPA_MAX` unless
  `KAPPA_EMERG > KAPPA_MAX`; I-15 only lowers kappa.
- Coupling: EDF order (projection walks the waiting queue in its order); S11 reads the kappa of the previous step;
  sprint guard and allowance read it; not updated on empty steps or when nothing runs (plan_step skipped).
- Tests: test:877 (emergency), 946, 979, 1010 (parity), 474 (`kv_pressure` only). Trace: `parity_steps` 106,744;
  dt field `k`; `kappa_emerg_steps`, `kv_pressure_steps` 0.

### 2.6 TPOT pacing: per-request allowance (S6), reference anchor (S12, S7), robust decode step (S10)

- Purpose: bound each step by `min_i a_i`, `a_i = tau_i * max(n_i - 1, 1) - (t_start - f_i)`, so the client's mean
  TPOT of every decode stays <= `tau_i` at every stopping point; the prefill allowance is the largest chunk whose
  predicted step fits.
- Code: `slo:decode_allowance:1024`, `slo:ref_ratio:184`, `slo:StepModel.decode_ref:271`, `slo:dec_budget:179`,
  `slo:plan_step:1154-1187` (allowance 1155-1168, start 1169-1172, no-decode exit 1180-1183, safety and
  `MIN_PREFILL` 1184-1187), result 1214-1225.
- Options: `SAFETY` 0.85, `MARGIN_S` 0.003, `MIN_PREFILL` 64, `DEC_CAP_S` 0.04, `UNIFORM` 0, `REF_DEC0` /
  `REF_DEC_CTX` (S12: 0.01186 / 0.01986), `OWN_CAL0` / `OWN_CAL_CTX`, `REF_ABS` 0, `REF_STEP_RATIO` 0.85 (used by
  `ref_ratio` only while `REF_DEC0 <= 0`: inert in production), `DEC_REF_Q` 0 -> 0.25, `DEC_REF_MIN` 16.
- State: `st.first` (and its first-sighting fallback write), `st.pending`, `st.kappa`, `_DEC_TOK`.
- Inputs: output-token counts incl. in-flight steps, first-token times, context per request, model.
- Outputs: token budget `dec_budget(decodes) + p_allow`; `p_allow = 0` = decode-only step; `None` = unchanged.
- Invariants: `tau = kappa * ref_ratio(c) * min(decode_ref(c), DEC_CAP_S)` (`REF_ABS`: `kappa * min(ref line,
  DEC_CAP_S)`); `ref_ratio` clamped to [0.5, 1.5]; `decode_ref <= fit`; a decode row costs `1 + k` budget tokens.
- Coupling: kappa (2.5) before it; step cap (2.8) bounds `cap`; banking and long cap consume `p_allow`; the sprint
  guard reuses `decode_allowance`.
- Tests: test:118, 132, 139, 175, 318, 438, 772, 1291, 1328, 1344. Trace: `steps_controlled` 140,139,
  `decode_only_steps` 39,605, `prefill_limited_steps` 3,307; `first_fallback` 0.

### 2.7 Whole-answer sprint (I-12) with guard (S7) and next-step guard (S10)

- Purpose: short answers (`max_tokens <= SHORT_MAX`) decode alone at single-run speed while others pause, if the
  others' allowance covers the pause.
- Code: `slo:plan_step:1116-1152` (selection 1117-1129, guard 1130-1145, exclusive 1146-1152).
- Options: `SPRINT_N` 0 -> 128, `SPRINT_T` 0.4 -> 2.5, `SHORT_MAX` 128, `SPRINT_GUARD` 0 -> 1, `SPRINT_GUARD_NEXT`
  0 -> 1, `SAFETY`, `MARGIN_S`.
- Outputs: early return from `plan_step`: exclusive `(dec_budget(sprint), 0)` with `running = sprint + rest`, or
  shared `(dec_budget(decodes), 0)` with `running = decodes + prefilling`; no prefill either way.
- Invariants: with the guard, an exclusive step happens only if every other decode's allowance (times `SAFETY`, minus
  `MARGIN_S`) covers the sprint step (plus, with S10, the next full decode step). An exclusive sprint is the one case
  where the budget is below `dec_budget(decodes)`.
- Coupling: pre-empts step cap, banking (`bank_run` unchanged), long cap; sibling step then sees no room; pacing is
  skipped for the shared variant (`budget == dec_budget(decodes)`).
- Tests: test:336, 906, 1110; test_ctrl_sim.py:228-270. Trace: `sprint_steps` 15,934, `sprint_shared_steps` 2,073.

### 2.8 Step cap (S7-A3, S13)

- Purpose: no step longer than `T_MAX_S`, also when no decode runs.
- Code: `slo:plan_step:1173-1179`, no-decode exit 1180-1182. Options: `T_MAX_S` 0 -> 1.5, `T_MAX_FLOOR` 1088.
- Outputs: lowers `cap` (the largest chunk; also the banking target); with no decode the budget is
  `dec_budget + cap`. Invariant: never below `min(T_MAX_FLOOR, cap)`.
- Coupling: only applies when `plan_step` runs, i.e. something is running (5.17). Tests: test:788, 810.
  Trace: `tmax_capped_steps` 7,428 (18 cases).

### 2.9 Full-chunk banking (I-19) and ready-first (S7-A2)

- Purpose: run decode-only steps until the allowance covers a whole chunk (fewer fixed prefill costs); serve waiting
  requests whose prefix is on the GPU as soon as the allowance covers their remainders.
- Code: `slo:plan_step:1188-1213`; `slo:ready_first_need:813`; `slo:ready_remainders:497`.
- Options: `BANK` 0 -> 1, `BANK_FRAC` 0.9, `BANK_MAX` 32, `READY_FIRST` 0 -> 1, `READY_MAX_TOKENS` 4096,
  `MIN_PREFILL`; `ready_first_need` returns 0 unless `SIB_RESERVE`.
- State: `st.bank_run`; reads `_SIB_STEP["until"]`.
- Outputs: `p_allow` set to 0 (bank), kept (spend), or `max(ready_need, MIN_PREFILL)` (ready-first).
- Invariants: same mean-TPOT formula (banking only shortens steps); a banking run is at most `BANK_MAX` steps.
- Coupling: `ready_first_need` mirrors `sibling_step`'s fit test so the small budget goes to the ready requests, not
  to the long prefill (relies on phase 7 taking the step); target `want = min(cap, pending)` from the step cap.
- Tests: test:688, 713, 748, 840. Trace: `bank_steps` 31,698, `bank_spend_steps` 3,241, `ready_first_steps` 66.

### 2.10 Ready reservation inside S6 (successor of S5)

- Purpose: when ready requests wait next to a running prefill, cap long prefills so the budget leaves their
  remainders.
- Code: `slo:plan_step:1226-1230` (`long_cap = max(p_allow - sum(rem + 1), MIN_PREFILL)`); applied at 1360-1361 only if
  tighter than the configured threshold; cleared by sibling step (1318-1319) and pacing (1337).
- Differences to S5 (`ready_reserve.py:plan_cap:56`): no `MAX_FRAC` bound, floor `MIN_PREFILL` 64 instead of
  `MIN_CHUNK` 1024, separate env names. Tests: none direct. Trace: dt field `lc`.

### 2.11 Late binding (S9, off in production)

- Purpose: do not plan the next step while the step in flight still has more than `DEFER_S` to run.
- Code: `slo:defer_next_step:467`; empty-step path 1264-1293 (shared with S14). Options: `DEFER_S` 0.
- Outputs: empty step (budget 0) with a zero-shape pending entry. Tests: test:1029, 1049; test_ctrl_sim.py:159.
  Trace: `defer_steps` 705 = `settle_steps` 705, so every empty step in the fixtures is an S14 hold.

### 2.12 Burst settle (S14)

- Purpose: an idle engine does not start a long cold prefill while a burst is still becoming visible, so EDF sees it.
- Code: `slo:settle_note:407`, `slo:settle_hold:419`, `slo:settle_episode:448`; wrapper 1251-1266.
- Options: `SETTLE_QUIET_S` 0 -> 0.3, `SETTLE_MAX_S` 2.5, `SETTLE_MIN_TOKENS` 32768, `EDF`, `WINDOW`.
- State: `st.seen`, `settle_t0`, `settle_why` (busy / empty / max / quiet / short_head / hold), `settle_ep`.
- Inputs: first-seen time of each waiting request, running set, head's uncached tokens (`expected_hit`).
- Outputs: empty steps; a waiting order already EDF-sorted by `settle_hold`; one log line per episode.
- Invariants: never holds a busy engine or a short head; bounded by `SETTLE_MAX_S` from the start of the idle period
  with waiting work.
- Tests: test:1367, 1381, 1402, 1414. Trace: 705 hold steps, 74 episodes (23 cases); dt field `why`; ctrl_sim
  computes its idle wake-up from `st.seen` and the two options (sim:1329-1336).

### 2.13 Sibling reserve and sibling step (I-17)

- Purpose: keep blocks free for waiting requests that will hit a GPU prefix (or a junction a running leader is about
  to leave), and occasionally give a step to ready requests instead of a long running prefill.
- Code: `slo:sibling_reserve:711`, `slo:sibling_step:761`, `slo:ready_first_need:813`; wrapper 1314-1324; used by
  `slo:pace_prefill:879` and `slo:overcommit_credit:838`.
- Options: `SIB_RESERVE` 0 -> 1, `SIB_RESERVE_MAX` 32, `SIB_REST_MAX` 4096, `SIB_EXTRA` 2, `SIB_NEAR` 16384,
  `SIB_MAX_S` 8, `SIB_BACKOFF_S` 2.0, `READY_MAX_TOKENS`, `MIN_PREFILL`, `OC_RESERVE`, `WINDOW`.
- State: `_SIB_SEEN`, `_SIB_CACHE` (key `(id(sched), current_step)` when called without `now`), `_SIB_STEP`.
- Inputs: waiting + `skipped_waiting`, GPU hits, `pd:find_inflight_owner` junctions, free blocks, block size.
- Outputs: reserve `(total, by_owner)` subtracted from pacing and credit (a leader is not charged for its own
  siblings); sibling step = long prefills gated for one step (`next_decode_eligible_step`), budget
  `dec_budget + min(tok, room)`.
- Invariants: reserve <= `SIB_RESERVE_MAX`; owner-less entries expire after `SIB_MAX_S`; two sibling steps with the
  same ready set -> back-off `SIB_BACKOFF_S`; never preempts.
- Tests: test:528, 542, 559, 572, 631, 645. Trace: `sib_steps` 126, `sib_reserved_steps` 1,159, `sib_expired`
  9,660 (counted per evaluation), `sib_backoff` 0; dt field `gate`.

### 2.14 Overcommit admission (I-13) and KV pacing (I-13, I-18)

- Purpose: admit a document against blocks that finishing decodes will return, and pace running prefills to the
  blocks free now so that vLLM does not preempt; I-18 also paces when no decode runs, waiting at most
  `OC_IDLE_WAIT_S`.
- Code: `slo:install_overcommit:919`, `slo:overcommit_credit:838`, `slo:oc_must_pace:855`, `slo:pace_prefill:879`,
  helpers `slo:_need_blocks:633`, `_freeable_blocks:643`, `_outstanding_blocks:651`, `_chunk_blocks:662`; wrapper
  1325-1354.
- Options: `OVERCOMMIT` 0 -> 1, `OC_RESERVE` 2, `OC_PACE_IDLE` 0 -> 1, `OC_IDLE_WAIT_S` 2.0, `SIB_RESERVE`.
- State: `st.oc_idle_t0`, `self._hermes_oc`; credit and pacing read `_SIB_CACHE` through `sibling_reserve`.
- Inputs: free blocks, freeable blocks of decodes (`ref_cnt <= 1`), outstanding blocks of running prefills.
- Outputs: a retried whole-prompt admission; a lower budget (binary search on `_chunk_blocks`); an empty step
  (`paced <= 0`, no decode) for at most `OC_IDLE_WAIT_S`, then the step is left to stock vLLM.
- Invariants: credit only for the whole-prompt check (first `get_num_free_blocks` call), chunk allocation exact;
  `credit <= 0` -> stock behaviour; the wrapper calls `oc_must_pace` first (it writes `st.oc_idle_t0` and
  `STATS`) and only then tests the budget and `sib_skip`.
- Tests: test:413, 600. Trace: `oc_admits` 259, `oc_paced` 58,278, `oc_paced_nodecode` 65, `oc_idle_wait_steps` 2,
  `oc_idle_fallback` 0.

### 2.15 Prefix hold (S3, `prefix_defer`)

- Purpose: a fresh waiting request whose shared prefix is still being prefilled by a running owner waits until the
  owner passes the block-floored junction; the owner is told to stop a chunk there.
- Code: `pd:find_inflight_owner:60`, `pd:shared_hash_blocks:52`, `pd:install._handle_blocked_waiting_request:176`.
- Options: `MIN_SHARED_BLOCKS` 2, `MAX_HOLD_S` 600 (aging: never held again after it).
- State: request `_hermes_hold_t0`, `_hermes_hold_expired`; owner `shared_prefix_boundary`; pd `STATS`.
- Outputs: the hook returns False (request skipped this step); junction on the owner (only if the owner reached its
  previous boundary or has none).
- Coupling: `slo:expected_hit:510` counts the owner's junction as a hit for S11, kappa, settle, I-15 and backfill;
  `sibling_reserve` uses the same owner and junction; the junction shortens the owner's chunks below the budget the
  controller planned.
- Tests: `tests/unit/test_prefix_defer.py:15-34` (owner search only); the hook itself only through ctrl_sim.
  Trace: `holds` 530, `held_steps` 148,011, `junctions_set` 109, `released_timeout` 0.

### 2.16 Junction pin (I-16, `prefix_defer`)

- Purpose: when a held request is released, keep one reference on every page of its GPU hit until it is scheduled.
- Code: `pd:pin_hit:86`, `pd:pin_released:111`, `pd:unpin_due:127`, pd schedule wrapper 217-223; `_HELD` filled by
  the hold hook (pd:209-210).
- Options: `PIN` 0 -> 1, `PIN_MAX_S` 30, `PIN_MAX_FRAC` 0.15.
- Outputs: `block_pool.touch` / `free_blocks`; diagnostic line every 5 s while pins exist.
- Coupling: pinned pages are neither free nor freeable for I-13 credit / pacing and I-17.
- Tests: `test_prefix_defer.py:78, 95, 112, 121`. Trace: `pins` 530, `unpin_scheduled` 529, `unpin_timeout` 1,
  `pin_skipped_cap` / `unpin_gone` / `sched_hit_short` 0.

### 2.17 Observation (not a policy)

`TRACE` (plan / backfill / step lines; `st.trace_bind`), `LOG_EVERY` (stats line), `prefill_tail1` log (first 20).
They change no decision; the LOG_EVERY line text (incl. `STATS` insertion order and `StepModel.summary()` rounding) is
part of every trace fixture (337 lines over 23 cases).

## 3 Coupling matrix

Codes (row = earlier phase): `v` reads a value the other computes; `s` shares a mutable object; `c` calls its
function; `o` order inside the step matters; `x` the row pre-empts the column (empty step or early return);
`k` coupled only through vLLM / KV-pool state; `.` none found. All policies also feed `SM` back through observed step
times.

SM step model + `_State` bookkeeping, ST S14, DF S9, ED EDF+S11, BF backfill, RO running order, KP kappa law,
SP sprint, PA pacing, TC step cap, BK banking + ready-first, LC long cap, SB I-17, OC I-13/I-18, S3 hold, PN pin.

|    | ST | DF | ED | BF | RO | KP | SP | PA | TC | BK | LC | SB | OC | S3 | PN |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| SM | .  | v  | v  | v  | .  | v  | vs | vs | v  | .  | .  | .  | s  | .  | .  |
| ST |    | xs | co | x  | x  | x  | x  | x  | x  | x  | x  | x  | x  | cx | .  |
| DF |    |    | x  | x  | x  | x  | x  | x  | x  | x  | x  | x  | x  | x  | .  |
| ED |    |    |    | o  | .  | vo | .  | .  | .  | o  | o  | o  | ok | c  | .  |
| BF |    |    |    |    | .  | .  | .  | .  | .  | .  | .  | .  | c  | c  | .  |
| RO |    |    |    |    |    | .  | o  | .  | .  | .  | .  | o  | o  | .  | .  |
| KP |    |    |    |    |    |    | v  | v  | .  | .  | .  | .  | c  | c  | .  |
| SP |    |    |    |    |    |    |    | c  | x  | x  | x  | o  | o  | .  | .  |
| PA |    |    |    |    |    |    |    |    | v  | v  | v  | v  | v  | .  | .  |
| TC |    |    |    |    |    |    |    |    |    | v  | .  | .  | .  | .  | .  |
| BK |    |    |    |    |    |    |    |    |    |    | v  | cs | .  | .  | .  |
| LC |    |    |    |    |    |    |    |    |    |    |    | o  | o  | .  | .  |
| SB |    |    |    |    |    |    |    |    |    |    |    |    | cso| ck | k  |
| OC |    |    |    |    |    |    |    |    |    |    |    |    |    | k  | k  |
| S3 |    |    |    |    |    |    |    |    |    |    |    |    |    |    | s  |

Edges that constrain an extraction:

- ST-DF: one empty-step code path (1264-1293); `STATS["defer_steps"]` counts both.
- ST-ED: `settle_hold` calls `edf_reorder`, the wrapper calls it again when not held.
- ED-KP: S11's duty stretch reads the previous step's `st.kappa`; the same stretch formula is in `plan_step`.
- ED-{BK, LC, SB, OC}: ready set, reserve accumulation (cut at `SIB_RESERVE_MAX`) and vLLM's head-of-line admission
  all follow the order EDF left.
- SM-{SP, PA}: `decode_allowance` writes `st.first` (first-sighting fallback) and is called by the sprint guard
  before the allowance loop.
- SP-{TC, BK, LC}: early return; banking state untouched on sprint steps.
- PA-{SB, OC}: `dec_budget` / `_DEC_TOK` define "decode-only"; pacing is skipped when `budget == dec_budget(decodes)`.
- BK-SB: `ready_first_need` duplicates `sibling_step`'s fit loop and reads `_SIB_STEP["until"]` before
  `sibling_step` updates it in the same call.
- SB-OC: `pace_prefill` and `overcommit_credit` share one `sibling_reserve` result per `_SIB_CACHE` key; pacing is
  skipped when a sibling step was taken.
- {LC}-{SB, OC}: both later phases zero the long cap.
- S3-PN: `_HELD` is written by the hold hook and drained by `pin_released`.
- KP, BF, OC, SB, ED, ST -> S3: `expected_hit` / `find_inflight_owner` (lazy `from hermes.scheduler import
  prefix_defer` at slo:519, 531, 715).

## 4 Staged extraction plan

### 4.1 Rules for every stage

- **G1 Composition root.** `slo_controller.py` keeps: the 61 option lines verbatim (regex of
  `sim:env_option_map:563`; `plugin_inventory` keys constants by module; `dt:option_parity` inspects only
  `slo_controller` and `prefix_defer`; `feature_check` parses the installed line), `STATS`, `_DEC_TOK`, `_log`, the
  `time` import, `install()` with its closures (recorded qualnames) and the installed line text.
- **G2 Late binding.** Moved code reads every name bound in `slo_controller` through the module object
  (`_c.KAPPA`, `_c.time.monotonic()`, `_c._log(...)`, `_c.STATS`, `_c.expected_hit(...)`). Reason: these names are
  rebound from outside at run time: all options plus `time` and `_log` by `controller_env` (sim:637-647); options,
  `_DEC_TOK` (test:1349), `shed_order` (test:1258), `expected_hit` (test:1359) and `_log` (test:1416) by
  `monkeypatch`. A moved function that does `from ..slo_controller import KAPPA` reads the import-time value under
  ctrl_sim and the tests. `scripts/dev/refactor_equiv.py` (present on the branch, not in golden) would accept such an
  import: its BINDING check resolves `KAPPA` to the same definition, and its REBIND check only sees `global`
  statements, not external `setattr`.
- **G3 State containers.** `_SIB_*` may move if `slo_controller` re-exports the same objects (ctrl_sim and tests
  clear them in place); nothing may rebind them. `_DEC_TOK` stays (a test rebinds it).
- **G4 Re-export.** Every moved name, underscored ones included, stays importable from `slo_controller` (users in
  1.6; refactor_equiv EXPORT).
- **G5 Import cycle.** New modules (proposal: package `src/hermes/scheduler/slo_policy/`) bind `_c` with
  `from hermes.scheduler import slo_controller as _c` as their **last** statement, and `slo_controller` imports them
  at its end. Importing a part first then works: its functions exist before the cycle closes. A part must define no
  UPPERCASE scalar (it would appear in the plugin inventory under a new key and escape `controller_env`).
- **G6 Verbatim.** Code moves unchanged except `NAME` -> `_c.NAME`. No deduplication, renaming, reordering of
  statements, `STATS` increments, dict iterations or float expressions in the same stage.
- **G7 Field names.** `_State` field names and the pending tuple layout are an interface of `dt`, `sim` and the tests.
- **G8 Lazy imports stay lazy.** `numpy` in `_refit`, `vllm.v1.request` in `ready_remainders`, `prefix_defer` inside
  functions (ctrl_sim installs the vllm stubs only during a run).

### 4.2 Verification of every stage

1. `python tests/characterization/decision_trace.py --check`: 23 of 23 identical (about 20 s; golden today: 23/23).
   `--coverage` lists the controller lines the cases never execute (golden: slo_controller 711 of 931 function
   lines, prefix_defer 124 of 144; largest gaps `easy_backfill` 55, `schedule` 41, `plan_step` 27, `kv_pressure`
   14): a change on those lines is guarded only by items 2 and 4.
2. `pytest tests/unit/test_slo_controller.py tests/unit/test_prefix_defer.py tests/unit/test_ctrl_sim.py` and the full
   unit suite: same results (golden today: 110 passed, 1 xfailed for the three files).
3. `python tests/characterization/plugin_inventory.py --check`: patches, logged lines incl. the installed line,
   constants per module identical.
4. AST equivalence: `python scripts/dev/refactor_equiv.py --import -v src/hermes/scheduler`, extended in stage 0 with
   (a) alias normalisation `_c.X` == `X` when `_c` is bound to `hermes.scheduler.slo_controller` and `X` is bound
   there, (b) a LATEBOUND report: a moved definition reads a name of the externally rebound set (61 options, `time`,
   `_log`, `_DEC_TOK`, `shed_order`, `expected_hit`; pd: options, `time`, `_log`) as a bare imported global.
   Expected output: only `moved` / `NEW`.
5. `python tests/characterization/feature_flags.py --check`: option lines move up when code above them leaves (the
   options at 192-230 sit below `dec_budget` / `ref_ratio`, the I-17 options at 699-708 below most functions);
   regenerate, and the diff of `docs/architecture/feature_flags.json` may contain location fields only.
6. `pytest tests/characterization/test_characterization.py` (runs 1, 3, 5 and the launcher snapshot).

### 4.3 Stages

| Stage | Moves | New module | Trace covers it |
|---|---|---|---|
| 0 | tooling only (4.2 item 4 extension, part-module test of G5) | - | n/a |
| 0b (optional) | option definitions with their comments and `_SIB_*` to the top of `slo_controller.py` | - | yes (no behaviour) |
| 1 | `StepModel` | `step_model.py` | yes |
| 2 | `_State` | `state.py` | yes |
| 3 | probes: `step_shape`, `ready_remainders`, `expected_hit`, `_need_blocks`, `_freeable_blocks`, `_outstanding_blocks`, `_chunk_blocks` | `probes.py` | partly |
| 4 | S14: `settle_note`, `settle_hold`, `settle_episode` | `settle.py` | yes |
| 5 | EDF + S11: `edf_reorder`, `shed_order` | `order.py` | yes |
| 6 | I-13/I-18: `overcommit_credit`, `oc_must_pace`, `pace_prefill`, `install_overcommit` | `overcommit.py` | yes |
| 7 | I-17: `sibling_reserve`, `sibling_step`, `ready_first_need` (+ `_SIB_*` objects, re-exported) | `sibling.py` | partly |
| 8 | pacing primitives: `ref_ratio`, `decode_allowance` | `pacing.py` | yes |
| 9 | production-off code: `easy_backfill`, `kv_pressure`, `defer_next_step` | `backfill.py`, `kappa.py`, `late_binding.py` | **no** |
| 10 | `plan_step` 1076-1114 -> `kappa.update_kappa(...)` | `kappa.py` | yes (S8 path) |
| 11 | `plan_step` 1116-1152 -> `sprint.plan_sprint(...)` (returns None or the early result) | `sprint.py` | yes |
| 12 | `plan_step` 1173-1179 and 1188-1213 -> `banking.py` (step cap, banking, ready-first) | `banking.py` | yes |
| 13 (optional) | the remaining `plan_step` | `plan.py` | yes |
| 14 (not recommended) | splitting `install()`'s wrapper or `prefix_defer` | - | - |

Stages 1-9 move whole definitions (AST check applies). Stages 10-13 extract blocks from `plan_step`, whose own AST then
changes: refactor_equiv reports it as CHANGED, so these stages need a block check instead (the new function's body
equals golden's statements in the given line range, modulo the variables passed in and the returned tuple; add it to
the stage-0 tool or review the diff by hand) and rest on the decision trace and unit tests.

Blind spots of the decision trace common to all stages: no n-gram draft is ever proposed (the `1 + k` budget path
runs, every row takes 1 token); decode-only steps are not padded; the page size is assumed (1,088 tokens); KV is
`FakeKVM` (whole-book hits, `watermark_blocks` 0, allocation keywords ignored, `skipped_waiting` empty); step times
come from `TrueCost` (3% noise, no stalls); `time.time()` equals `time.monotonic()`; arrivals pass a tokenisation
model; the step trace is off; strict mode turns every error path into a failed run, so no fallback path is traced;
options that are off in production are never exercised.

Per stage:

**Stage 1, `StepModel`.** Keep: `PRIOR_*` class attributes, deque order into `lstsq`, the two-pass trim, the
`max(float(v), 0.0)` clip and intercept fallback, `summary()` rounding (LOG_EVERY line). Risks: `DEC_REF_Q` /
`DEC_REF_MIN` must be read late-bound (test:1063 and test:1091 monkeypatch `DEC_REF_Q`; G2);
`step_model_error.py` import. Not covered by the trace: `TrueCost` is not the StepModel form, stalls are off
(`stall_p` 0) so the trim path sees only noise (3%), decode-only steps are not padded to `1 + k` rows; bits depend on
numpy/BLAS (fixtures record the environment).

**Stage 2, `_State`.** Keep: field names and defaults (`kappa = _c.KAPPA` at construction), `inflight_*` arithmetic
(`max(now, last_update + sum(pred))`), pending tuple layout. Risks: 35 constructions in the tests; `trace_bind`
dynamic attribute. Not covered: nothing specific.

**Stage 3, probes.** Keep: `min(hit, prompt - 1)` in `expected_hit`, swallowed exceptions in it, `prefill_tail1`
logging (first 20), the three `get_num_blocks_to_allocate` keyword sets as they are (`_chunk_blocks` has no
`apply_admission_cap`). Risks: external importers (1.6); `expected_hit` is monkeypatched (test:1359), so callers in
later stages must call `_c.expected_hit`. Not covered: FakeKVM ignores the allocation keywords and `watermark_blocks`
is 0, cached hits are whole-book junctions only, the page is assumed to be 1,088 tokens, `skipped_waiting` is always
empty in the simulator.

**Stage 4, S14.** Keep: the `seen` pruning threshold `4 * WINDOW + 256`, `settle_why` strings, the order of the
release checks (busy/empty, max, quiet, short_head), the episode log text (74 lines in the fixtures). Risks: calls
`_c.edf_reorder` (still in the root until stage 5), `_c.time.time()`; `sim` reads `st.seen`. Not covered: wall clock
equals monotonic in the simulator; arrival visibility comes from its tokenisation model.

**Stage 5, EDF + S11.** Keep: sort key `(deadline, slot)`, stable `sorted(jobs, key=due)`, tie rule
`max(cand, key=(p / len(slots), due))`, the 4096 clear of `shed_shared`, the permutation via
`remove_requests` + reversed `prepend_request`, `STATS` keys and their increment order. Risks: `edf_reorder` must call
`_c.shed_order` (test:1258); `settle_hold` reaches it through `_c`. Not covered: synthetic block hashes, the S11 error
path, `time.time()` skew between the settle and main calls (identical in the simulator).

**Stage 6, I-13/I-18.** Keep: the allocate wrapper's first-call protocol and `del pool.get_num_free_blocks`, the
binary search, `res_owner.get(id(r), 0)`, the wrapper's conjunction order (stays in `install`). Risks: closure
qualname `install_overcommit.<locals>.allocate_slots` is not in the plugin inventory (installed lazily); calls
`_c.sibling_reserve`. Not covered: the real order of `get_num_free_blocks` calls inside vLLM's `allocate_slots`
(FakeKVM implements the protocol its own way), deferred frees as modelled, the I-18 fallback (never fired).

**Stage 7, I-17.** Keep: the `_SIB_CACHE` key semantics (5.7), deletion order of `_SIB_SEEN`, livelock accounting
order, `itertools.chain(waiting, skipped_waiting)`. Risks: `_SIB_*` must remain the same objects through `slo`
(test:492-660 and `sim:_reset_state` clear them in place); `ready_first_need` and `sibling_step` move together but
stay duplicated. Not covered: `skipped_waiting`, back-off (never fired), the step trace's own `overcommit_credit`
evaluation.

**Stage 8, pacing primitives.** Keep: `tau * max(n - 1, 1) - (t_start - f)`, the clamp in `ref_ratio`, the
`REF_ABS` branch, the first-sighting write. Not covered: speculative drafts (5.11), `REF_ABS`, the S7 branch of
`ref_ratio`, `DEC_CAP_S` against real (padded, stalled) decode steps.

**Stage 9, production-off code.** Moves `easy_backfill`, `kv_pressure`, `defer_next_step` unchanged. Risk: the
decision trace cannot see any change here (options off in production); only unit tests (test:304, 310, 474, 1029,
1049) and the AST check guard it.

**Stages 10-12, `plan_step` blocks.** Keep: the write sequence of `st.kappa` (`kappa_prev`, reset to `KAPPA`,
law, emergency, I-15), float expression order, the early returns and their `running[:]` assignments, `STATS`
increment order inside a plan, the generator in the sprint guard (all others' allowances are evaluated), `bank_run`
transitions (the ready-first branch leaves it unchanged). Risks: an exception now raised in a helper still has to
disable the controller (the wrapper catches it); TRACE fields (`st.trace_bind`) cross the blocks. Not covered: the S7
kappa law (parity is on), `KAPPA_EMERG`, `KAPPA_KV`, `UNIFORM`, `VICTIM_MIN_DEBT`.

**Stage 14 (not recommended).** The wrapper's value is its fixed order and per-phase exception handling (1.3); its
closures' qualnames are recorded. `prefix_defer` is 227 lines with hold and pin sharing `_HELD` and `install()`;
ctrl_sim rebinds `pd.time`, `pd._log`, `pd.PIN`, and test_prefix_defer monkeypatches `PIN_MAX_S`, so a split would
need the same G2 rules for little gain.

## 5 Open questions and smells (listed, nothing removed)

1. Inert in production: `TTFT_TARGET` 4.0 is read only in the S7-law branch (slo:1100) and production sets
   `KAPPA_PARITY=1`; `REF_STEP_RATIO` 0.85 is returned by `ref_ratio` only if `REF_DEC0 <= 0` (slo:188), production
   sets `REF_DEC0=0.01186`. Both are echoed and checked by `feature_check`.
2. Off in production, covered only by unit tests: `easy_backfill` (66 lines), `UNIFORM`, `VICTIM_MIN_DEBT`,
   `KAPPA_KV` / `kv_pressure` (I-15, "discarded 2026-12-09" per feature_flags.json), `KAPPA_EMERG`, `DEFER_S`,
   `REF_ABS`, `TRACE`. Never fired in the 23 fixtures [MODEL], although on in production: `sib_backoff`,
   `oc_idle_fallback`, `first_fallback`, every `*_errors`, pd `released_timeout`, `pin_skipped_cap`, `unpin_gone`,
   `sched_hit_short`. No option is read-but-unused: an AST scan finds a reader for all 61.
3. The installed line omits 19 options: `MARGIN_S`, `WINDOW`, `LOG_EVERY`, `TRACE`, `EDF`, `BACKFILL_MAX`,
   `DEC_CAP_S`, `DEC_REF_MIN`, `OC_RESERVE`, `VICTIM_MIN_DEBT`, `OC_IDLE_WAIT_S`, `KAPPA_KV`, `T_MAX_FLOOR` and the six
   `SIB_*` besides `SIB_RESERVE`. The plugin inventory's `constants` section covers them; the log line does not.
4. Duplicated logic: (a) long-decode test `max_tokens is None or > SHORT_MAX` at slo:536-538, 1084-1086, 678-679 and
   the sprint's inverse at 1120-1121; (b) duty stretch at slo:539 (gated by `PARITY_DUTY` only) and slo:1089 (gated by
   `KAPPA_PARITY and PARITY_DUTY`): S11 stretches even with parity off; both use `ref_ratio(0.1)`, a fixed 0.1 Mtok;
   (c) block-fit loop in `sibling_step` (794-806) and `ready_first_need` (823-835); (d) slot permutation in
   `edf_reorder` (623-628) and `easy_backfill` (1011-1016); (e) three `get_num_blocks_to_allocate` wrappers (633-670);
   (f) `ready_remainders` here and in `ready_reserve.py:41`, with separate env names (`HERMES_SLO_READY_MAX_TOKENS`,
   `HERMES_READY_MAX_TOKENS`); (g) two WAITING tests: name compare (606-607, 970-971) and enum compare with a vllm
   import inside the function (498-502).
5. Counter meaning: `defer_steps` counts S14 holds and S9 defers together (1280; fixtures: 705 = 705);
   `shed_reorders` counts calls with at least one late job, not reorders (588; 29,197 against 2,654 `edf_reorders`);
   on a non-held S14 evaluation that reaches the head check, EDF and S11 run twice in one call (436 and 1297).
   `edf_reorder` errors are logged on every call and have no counter (1298-1299), so ctrl_sim's strict mode cannot see
   them.
6. [INFERRED] Fail-safe is incomplete for I-13: after `st.failed`, the allocate wrapper keeps adding credit
   (`overcommit_credit` has no `failed` check) while pacing, which makes the credit safe, is off.
7. [INFERRED] `_SIB_CACHE` reuse across calls: vLLM's schedule increments `current_step` first (comment slo:1363), so
   `pace_prefill` in call N+1 (before the increment) uses key N. If a whole-prompt admission failed in call N,
   `overcommit_credit` already cached a result under key N during that admission, and pacing reuses it: a reserve
   computed one call earlier (the simulator reproduces this, so the fixtures contain it as is). With
   `HERMES_STEP_TRACE=2` the trace's `overcommit_credit` in `update_from_output` (plugin:596) can fill that key
   instead, so a diagnostic run can pace differently from production, whereas compliance row 21 says observation tools
   do not change decisions.
8. `next_decode_eligible_step` is restored to 0, not to its previous value (slo:1371). vLLM 0.34 source (read, not
   run; vLLM v0.34.0 source tree): `Request.__init__` sets 0 (`v1/request.py:184`), and only
   `AsyncScheduler._update_after_schedule` writes it, `current_step + decode_stagger` (= +1 with pipeline parallel 1,
   `v1/core/sched/async_scheduler.py:45`) for a request it has just scheduled. Golden runs the AsyncScheduler (the
   launcher passes no `--async-scheduling` flag; `VllmConfig` turns it on when the executor supports it, and the
   uniproc executor does: `config/vllm.py:1610-1637`, `v1/executor/uniproc_executor.py:157`). A request in `sib_skip`
   is not scheduled in that call, and the value it had (at most the incremented `current_step`) and 0 both let it
   decode in the next call, so the restore to 0 is equivalent [INFERRED]. ctrl_sim models the gate (sim:1069) but not
   the async write.
9. [INFERRED] Unreachable: `if budget <= 0: return None, 0` (slo:1224): with a finite allowance at least one decode
   exists, so `budget >= dec_budget >= 1`.
10. `st.trace_bind` is not declared in `_State.__init__` (written at 1165 and 1223, read with `getattr` at 1222).
11. [MODEL] Budget slack with speculative decoding: `dec_budget` counts `1 + k` tokens per row, a row without a draft
    uses 1, and the stock scheduler gives the rest to the next running requests. In the fixtures (k = 1, never a
    draft), calls whose budget was exactly 2 x decode rows still scheduled a prefill piece in 90 of 5,780 calls of
    `burst_reuse_s0` and 666 of 2,408 of `short_answers_s0`; none in the `_k0` variants. [INFERRED] The same slack lets
    an "exclusive" sprint step decode other rows. In production it depends on n-gram hits.
12. Per-process versus per-scheduler state: `STATS`, `_DEC_TOK`, `_SIB_SEEN`, `_SIB_STEP` are module globals,
    `_State` is per scheduler, `_SIB_CACHE` is keyed by `id(sched)`.
13. `_chunk_blocks` (662) omits `apply_admission_cap=True`, which `_need_blocks` and `_outstanding_blocks` pass.
    Intended?
14. `easy_backfill` reads `r.max_tokens`; every other policy reads `sampling_params.max_tokens`.
15. The ready-first branch of banking (1200-1204) leaves `st.bank_run` unchanged. Intended?
16. [INFERRED] `plan_step` is skipped when nothing runs (1307): the step cap does not bound a step that only admits
    (relevant for an admission that starts deep after a prefix hit), and `st.kappa` keeps its last value through
    idle periods (read there only by S11's stretch, which requires a running long decode).
17. Hard-coded numbers that are not options: prune at `4 * WINDOW + 256` (413), `shed_shared` cap 4096 (564), observe
    window 0-120 s (314), trim 2.0x + 0.01 (351), prior weight 0.3 (339), duty floor 0.25 (539, 1089), `ref_ratio`
    clamp 0.5-1.5 (187), first-token prune factor 4 (1409).
18. `test:151` (`test_host_kv_plan_respects_container_memory`) tests `launch.host_kv_plan`, not the controller.
19. No unit test drives `install()`'s wrapper or pd's hold hook; both are covered only through ctrl_sim
    (`test_ctrl_sim.py`, decision traces). The hold's aging path (`MAX_HOLD_S`) never fires in the fixtures.
20. S3 state lives on vLLM request objects (`_hermes_hold_t0`, `_hermes_hold_expired`), and the step trace reads
    `_hermes_hold_t0`: the attribute names are an interface.
