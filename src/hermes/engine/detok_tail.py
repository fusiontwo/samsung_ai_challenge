"""DETOK-TAIL: prime each request's incremental detokenizer with the last K prompt tokens instead of the whole prompt
(flag HERMES_DETOK_TAIL=K, 0 = off). API server process only; nothing reaches the engine, no token changes, and the
text of every streamed piece is the one stock vLLM produces (condition below).

Problem (root cause of the rc6 T2-shuffled TPOT failure of 2026-12-11, 51x / 44x on 5- and 4-token answers; see
api_flush.py): vLLM 0.34's FastIncrementalDetokenizer builds `tokenizers.decoders.DecodeStream(ids=prompt_token_ids)`,
and the request's FIRST `step` decodes the whole prompt (17.5 ms at 120K tokens on the dev CPU, 46-52 ms on the pod)
on the API event loop with the GIL held. Every stream that has tokens queued behind it waits. API-FLUSH only lets
queued tokens out before such a step; this removes the step's O(prompt) cost.

Why the text is unchanged: the model's decoder is byte-level (`tokenizer.json` decoder ByteLevel), so the text a
DecodeStream emits for a new token depends on the bytes of the few tokens before it, not on the start of the prompt.
Measured on the model's tokenizer (tokenizers 0.23.3, as in the image; scratch script detok_tail_equiv.py, test
tests/unit/test_detok_tail.py): 0 differences in 15,828 stream pairs (3,957 prompts x K in 4/8/16/32; multilingual
text, chat-template specials, real continuations, random vocabulary ids, single-byte tokens). Differences exist only
when the prompt ends INSIDE a multi-byte UTF-8 character; for such a prompt the stock stream itself misbehaves (it can
emit prompt text as output). Rule here: the tail is used only when the decoded last K tokens do not end with U+FFFD
(a prompt that ends on a complete character); otherwise the stock whole-prompt priming is kept. Chat-templated prompts
end with the template's assistant header, so in practice the tail is always used.

Method: vLLM looks up `tokenizers.decoders.DecodeStream` on its detokenizer module at construction ("so backend
patches ... are honored"). The detokenizer module's `tokenizers` name is pointed at a namespace whose
`decoders.DecodeStream` is a factory: called with `ids` longer than K while a FastIncrementalDetokenizer is being
built, it passes `ids[-K:]` when the rule allows, else the ids unchanged; every other call (the reset path without
ids, other attributes) goes to the real library. Any error disables the factory's tail (stock priming) for the rest
of the process and is logged once."""
from __future__ import annotations

import os
import threading
import types

REPLACEMENT_CHAR = "�"
STATE = {"installed": False, "tail": 0, "full": 0, "disabled": False, "k": 0}
_CTX = threading.local()


def tail_ids(ids, k: int, decode) -> list | None:
    """The ids to prime with, or None to keep the stock whole-prompt priming.

    `decode(ids)` -> str decodes token ids with the stream's skip_special_tokens setting."""
    if ids is None or k <= 0 or len(ids) <= k:
        return None
    tail = list(ids[-k:])
    if decode(tail).endswith(REPLACEMENT_CHAR):
        return None
    return tail


def _factory(real_cls, k: int, log):
    def DecodeStream(ids=None, skip_special_tokens=False, **kw):  # noqa: N802 - mirrors the library name
        tok = getattr(_CTX, "tokenizer", None)
        if ids is not None and tok is not None and not STATE["disabled"]:
            try:
                tail = tail_ids(ids, k, lambda t: tok.decode(t, skip_special_tokens=skip_special_tokens))
            except Exception as e:  # noqa: BLE001
                STATE["disabled"] = True
                if log:
                    log("detok_tail: disabled after %s: %s (stock priming from now on)", type(e).__name__, e)
                tail = None
            if tail is not None:
                STATE["tail"] += 1
                return real_cls(ids=tail, skip_special_tokens=skip_special_tokens, **kw)
            STATE["full"] += 1
        return real_cls(ids=ids, skip_special_tokens=skip_special_tokens, **kw)
    return DecodeStream


def install(log=None, module=None, k: int | None = None) -> bool:
    """Patch vLLM's detokenizer module (or `module`, for tests). Returns True when installed."""
    if STATE["installed"]:
        return True
    k = int(os.environ.get("HERMES_DETOK_TAIL", "0") or 0) if k is None else k
    if k <= 0:
        return False
    if module is None:
        from vllm.v1.engine import detokenizer as module  # noqa: PLC0415 - API process only
    real_tokenizers = module.tokenizers
    real_cls = real_tokenizers.decoders.DecodeStream
    fast_cls = module.FastIncrementalDetokenizer
    orig_init = fast_cls.__init__

    decoders = types.SimpleNamespace(**{n: getattr(real_tokenizers.decoders, n)
                                        for n in dir(real_tokenizers.decoders) if not n.startswith("__")})
    decoders.DecodeStream = _factory(real_cls, k, log)
    shim = types.SimpleNamespace(**{n: getattr(real_tokenizers, n)
                                    for n in dir(real_tokenizers) if not n.startswith("__")})
    shim.decoders = decoders

    def __init__(self, tokenizer, request, *a, **kw):  # noqa: N807
        _CTX.tokenizer = getattr(tokenizer, "_tokenizer", None)
        try:
            orig_init(self, tokenizer, request, *a, **kw)
        finally:
            _CTX.tokenizer = None

    fast_cls.__init__ = __init__
    module.tokenizers = shim
    STATE.update(installed=True, k=k)
    if log:
        log("detok_tail: installed (prime the decode stream with the last %d prompt tokens when the prompt ends on "
            "a complete character)", k)
    return True
