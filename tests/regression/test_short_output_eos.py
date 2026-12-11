"""Failure 1: the forward that confirms the stop token delays the completion of 2-8-token answers (official TPOT =
(done - first text) / (n - 1), 0.1 ms resolution, against a reference whose tiny answers often coalesce).

Records: docs/research/hx_1211/short_response_forensics.md (A100 80GB PCIe, 2026-12-11, evidence
results/a100pod/20261211-tpot-clock/): rc5 public sample en_sum_blank/114/1, 4 tokens, 3.5 ms/token against 0.3 ms/token
in the historical reference (the only violation of the run, 59/60); the stop token needs one more target forward
(12.78-12.84 ms + ~1.16 ms sampling) after the first text. The one-token same-request n-gram arm removed one target
forward before the stop (first text -> completion 1.90-2.15 ms in four cases, all ten short outputs identical).
final_validation_1211.md 7.5 / 7.6: the short-answer TPOT is a coalescing lottery (rc7 and rc9: same-pod worst 7.0x;
against the fastest reference ever observed 11-20x on 1-2 of 60).

Protection (golden 35de7ca): configs/production/submission.yaml `speculative_config {method: ngram,
num_speculative_tokens: 1, prompt_lookup_min: 2, prompt_lookup_max: 4}` (compliance rows 4 / 4b: prompt lookup of the
request's own text), passed to vLLM by `launch.build_argv`; the SLO controller budgets 1 + k tokens per decode row
(`slo_controller.dec_budget`, `_DEC_TOK` set by the schedule wrapper from the scheduler's num_spec_tokens; 12-10 EXP-075:
a one-token-per-row budget cut the draft token) so sprint steps carry the drafts.

Open on golden (strict xfail): a tiny answer whose tail is NOT coalesced still needs >= 1 forward after its first
text, so it cannot meet 10x of a 0.3 ms/token reference; only coalescing (a first text delayed until the tail is
there) passes it. The model here is the API harness + one target forward per engine step (13.5 ms, MODEL).
"""
import copy
import json

import pytest

import api_harness as ah
import regress_lib as rl
from api_harness import out
from hermes.server import launch

CFG = launch.load_config(rl.PROD_CONFIG)
SPEC = (CFG.get("vllm_args") or {}).get("speculative_config") or {}
K = int(SPEC.get("num_speculative_tokens", 0))


def test_production_serves_with_one_token_prompt_lookup_and_the_launcher_passes_it():
    assert SPEC.get("method") == "ngram" and K >= 1, SPEC
    assert launch.check_speculative(SPEC) == [] and launch.check_compliance(CFG) == []
    argv = launch.build_argv(CFG, None)
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == SPEC


@pytest.mark.parametrize("bad", [{"method": "draft_model", "model": "/other"}, {"method": "ngram", "model": "/x"}])
def test_a_separate_draft_model_is_refused(bad):
    cfg = copy.deepcopy(CFG)
    cfg["vllm_args"]["speculative_config"] = {**SPEC, **bad}
    assert launch.check_compliance(cfg)


@pytest.fixture
def spec_recorder(monkeypatch):
    """The simulator's stock scheduler with num_spec_tokens = k: records the token budget the controller sets for
    every step its sprint planned (sprint_steps / sprint_shared_steps went up in that schedule call)."""
    cs, slo = rl.cs, rl.cs.slo
    orig = cs.StockScheduler.schedule
    seen, last = [], [0]

    def schedule(self):
        n = slo.STATS["sprint_steps"] + slo.STATS["sprint_shared_steps"]
        budget = self.max_num_scheduled_tokens
        res = orig(self)
        if n != last[0]:
            seen.append(budget)
        last[0] = n
        return res

    monkeypatch.setattr(cs.StockScheduler, "schedule", schedule)

    def run(k, specs):
        monkeypatch.setattr(cs.StockScheduler, "num_spec_tokens", k, raising=False)
        seen.clear()
        last[0] = 0
        rl.run(specs)
        return list(seen)
    return run


@pytest.mark.parametrize("k", sorted({K, 3}))
@pytest.mark.parametrize("seed", [101, 102])
def test_sprint_steps_budget_every_draft_token(spec_recorder, k, seed):
    budgets = spec_recorder(k, rl.burst(seed, n_docs=5, lo=40_000, hi=150_000))
    assert len(budgets) > 50
    assert all(b >= 1 + k and b % (1 + k) == 0 for b in budgets), sorted(set(budgets))[:10]


def _alone(n, k, prime_s, step=0.0135):
    """A tiny answer alone: first token from the prefill at t = 0, then one target forward per step giving 1 + k
    tokens (every draft accepted: the best case for speculation), the stop with the last one."""
    eng, have, t = [(0.0, [out("B", fin=n == 1)])], 1, 0
    while have < n:
        t += 1
        m = min(1 + k, n - have)
        have += m
        eng.append((t * step, [out("B", n=m, fin=have == n)]))
    res, _ = ah.run(eng, {"B": prime_s}, flush=True)
    return ah.official_tpot_ms(res["B"], n)


def test_speculation_shortens_the_tail_of_a_tiny_answer():
    """Fewer forwards after the first text (the measured n-gram arm's mechanism), same harness."""
    for n in (4, 5, 8):
        assert _alone(n, K, 0.004) < 0.7 * _alone(n, 0, 0.004)


@pytest.mark.xfail(strict=True, reason=(
    "Short-answer TPOT coalescing lottery: a tiny answer whose first text is written before its tail exists needs >= "
    "1 target forward (~13.5 ms) after the first text, > 10 x 0.3 ms/token (fastest recorded reference). Golden passes "
    "only when the tail coalesces with the first text (final_validation 7.5: 11-20x on 1-2 of 60 against that "
    "reference). Unprotected on golden 35de7ca."))
@pytest.mark.parametrize("n, prime_ms", [(3, 2), (4, 4), (5, 8), (6, 2), (8, 6)])
def test_a_tiny_answer_meets_ten_times_the_fastest_reference(n, prime_ms):
    assert _alone(n, K, prime_ms / 1e3) <= 10 * 0.3
