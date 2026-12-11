"""Failure 11: CPU/GPU synchronisation on the token path. CPU part: configuration guards and the release-gate detector.

Records:
  - docs/research/hx_1211/short_response_forensics.md (A100 80GB PCIe, 2026-12-11, rc5 and rc11, evidence
    results/a100pod/20261211-tpot-clock/): on a 4-token answer the stop token needs one more target forward (CUDA events
    12.78-12.84 ms + ~1.16 ms sampling), and 7.09-8.06 ms of vLLM's CUDA copy-event wait fall AFTER the first client
    text: official TPOT 3.5 ms/token against 0.3 ms/token in the historical reference. The one-token same-request
    n-gram arm removed one target forward before the stop (first text -> completion 1.90-2.15 ms in four cases).
  - AGENTS.md 2026-12-10 12:30: EMB-SO (stream-ordered embedding gather instead of a synchronous host gather) was
    requested but NOT active in all 28 A100 runs of 12-10 (no csrc/ in the pod's install).

Protection (golden 35de7ca): configs/production/submission.yaml `speculative_config {method: ngram,
num_speculative_tokens: 1}` (the stop token rides a verification forward; test_short_output_eos.py), `hermes.embed_on_cpu:
copy` + `HERMES_EMB_SO=1` (vllm_plugin EMB-SO; launcher guard: copy mode needs enable_prompt_embeds and
language_model_only), and the release gate: final_run_gate `features` (feature_check) fails a run whose EMB-SO fell back.

NOT testable on CPU: the copy-event wait itself and EMB-SO's ordering on a CUDA stream (tests/correctness/test_emb_so.py
exists: GPU part NOT RUN here). This module is detector / configuration only.
"""
import copy

import pytest

import detector_lib as dl
from hermes.server import launch


def test_production_config_asks_for_the_stream_ordered_gather_and_passes_its_guards():
    cfg = dl.prod_cfg()
    feats = dl.prod_features()
    assert feats["HERMES_EMB_SO"] == "1" and feats["HERMES_EMBED_ON_CPU"] == "copy"
    assert launch.check_compliance(cfg) == []


@pytest.mark.parametrize("drop", ["enable_prompt_embeds", "language_model_only"])
def test_copy_mode_without_prompt_embeds_is_refused(drop):
    """Copy mode (the path EMB-SO orders on a stream) computes the embeddings outside the graph and needs prompt
    embeds + language-model-only (the launcher's own message); a config without them is refused, not served."""
    cfg = copy.deepcopy(dl.prod_cfg())
    cfg["vllm_args"].pop(drop, None)
    assert any("embed_on_cpu=copy" in e for e in launch.check_compliance(cfg))


@pytest.mark.parametrize("line, keep", [
    ("plugin: EMB-SO NOT active, synchronous gather kept (CalledProcessError: g++ exited 1)", False),
    ("plugin: EMB-SO disabled after a runtime error, synchronous gather from now on (RuntimeError: stream)", True)])
def test_a_release_run_with_the_synchronous_gather_fails_the_release_gate(tmp_path, line, keep):
    log = dl.production_log(drop=() if keep else {"HERMES_EMB_SO"}, extra=[line])
    g = dl.final_gate(*dl.release_pair(tmp_path, server_log=log))
    assert g["verdict"] == "FAIL" and [k for k, v in g["checks"].items() if v == "FAIL"] == ["features"], g["checks"]
