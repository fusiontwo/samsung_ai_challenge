"""OPEN-CHUNK: the first SSE chunk of a streamed completion carries the first few generated tokens.

Official Q&A, 2026-12-12 (discussion comment 20336450): buffering the first N (e.g. 4-8) generated tokens and sending
them as ONE SSE chunk is allowed; every token is a real model token and TTFT grows by the time it takes to generate
them. This patch does exactly that in the API process and nothing else:

* the engine, the scheduler, the sampled tokens and the stop / max_tokens handling are untouched (all of them run
  before ``RequestState.make_request_output``);
* while fewer than ``THRESHOLD`` output tokens exist and the request is not finished, no RequestOutput is built, so
  the detokenizer's delta offset does not move; the first output that is built carries the text of every token
  generated so far (``get_next_output_text(delta=True)`` returns all text since the last call);
* a finished request (stop, length, abort, error) is always flushed at once, whatever its length;
* after the opening chunk the stock per-token path runs unchanged.

With n-gram speculation (k = 1) one engine step adds at most two tokens, so THRESHOLD = 7 sends 7 or 8 tokens in the
opening chunk (or the whole answer when it is shorter). Only the default streaming path is touched: DELTA output,
stream_interval 1, text completions with a detokenizer, no pooling, no streaming input, no KV/EC transfer metadata.
"""
from functools import wraps
import os

THRESHOLD = int(os.environ.get("HERMES_INITIAL_CHUNK_TOKENS", "7"))


def install(log):
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.output_processor import RequestState

    original = RequestState.make_request_output
    if getattr(original, "_hermes_initial_chunk", False):
        return
    if not 1 <= THRESHOLD <= 8:
        log("initial_chunk: NOT installed (threshold %d outside 1..8)", THRESHOLD)
        return

    @wraps(original)
    def make_request_output(state, new_token_ids, pooling_output, finish_reason, stop_reason,
                            kv_transfer_params=None, ec_transfer_params=None, error=None):
        if (not getattr(state, "_hermes_opening_sent", False)
                and state.output_kind == RequestOutputKind.DELTA and state.stream_interval == 1
                and not getattr(state, "streaming_input", False) and pooling_output is None
                and state.detokenizer is not None and getattr(state, "parent_req", None) is None):
            metadata = kv_transfer_params is not None or ec_transfer_params is not None
            if (finish_reason is None and error is None and not metadata
                    and state.detokenizer.num_output_tokens() < THRESHOLD):
                return None  # hold: nothing is built, the detokenizer's delta offset stays where it was
            # opening chunk: every token generated so far, with the text of all of them
            new_token_ids = list(state.detokenizer.output_token_ids)
            state._hermes_opening_sent = True
        return original(state, new_token_ids, pooling_output, finish_reason, stop_reason,
                        kv_transfer_params, ec_transfer_params, error=error)

    make_request_output._hermes_initial_chunk = True
    RequestState.make_request_output = make_request_output
    log("initial_chunk: installed (opening SSE chunk at %d generated tokens or at finish)", THRESHOLD)
