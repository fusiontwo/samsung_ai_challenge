"""FE-TOK: exact parallel tokenization of one long prompt in the API server (flag HERMES_FE_TOK=1, dev/candidate).

Problem (A100 logs 2026-12-09, profiling/reports/bottleneck_root_causes.md RCR-8): vLLM v0.34 tokenizes each prompt with
one `tokenizer(prompt)` call on a single renderer worker thread. For the 70K-210K token book prompts this costs
~0.95 us/token on the dev CPU (MEASURED: 0.113 s for the 120,730-token last request of the official sample) and an
estimated ~2.1 us/token on the pod's EPYC 7742 (dev x 2.2, NOT MEASURED there). In the arrival-bound official sample
the last request's latency (0.65 s: send -> last token) is part of the measured duration, and in a burst the engine
sees one new request every ~0.28 s (MEASURED in w03-v122oc: the waiting queue grows to 54 over ~15 s).

Method: split the prompt text into K pieces at positions where the tokenizer's pre-tokenizer is forced to start a new
pre-token *whatever the context*, encode the pieces with one `encode_batch` call (Rust, parallel, GIL released) and
concatenate the ids. Exactness argument for the Qwen3.5 tokenizer (checked at install; anything else -> disabled):
  * normalizer NFC: a newline never composes with the following character;
  * added (special) tokens: none contains a newline, none strips whitespace, every one starts with '<', and the
    first non-blank character after a split is never '<', so the added-token extraction sees the same segments;
  * pre-tokenizer = Split(regex, Isolated) + ByteLevel(use_regex=False): a '\\n' is consumed either by
    \\s*[\\r\\n]+ (tried before the plain-whitespace alternatives) or by the trailing [\\r\\n]* of a punctuation
    run; both end at the last newline of the whitespace run, so when no further newline follows before the next
    non-blank character the pre-token ends right after this '\\n'. No alternative that consumes a non-blank
    character starts with '\\n', and the regex has no look-behind, so matching from the split position on is the same
    in the piece as in the whole text;
  * BPE merges never cross pre-token boundaries; the post-processor (ByteLevel) adds no tokens.
Split points: after a '\\n' followed by optional spaces / tabs and a plainly non-whitespace character (see _SAFE).
Added tokens must not strip whitespace (lstrip / rstrip / single_word all false, as in Qwen3.5). Same ids as
`tokenizer(prompt)` by construction;
the unit tests check it on synthetic texts and (when the dataset is cached) on all official sample prompts.

Scope: only `BaseRenderer._tokenize_prompt` for a str prompt of >= MIN_CHARS characters, without offsets and with
truncation that does not trigger (otherwise the original path runs). No caching across requests, no change of the
prompt, of max_tokens or of anything sent to the engine except the time at which the ids are ready.
"""
from __future__ import annotations

import json
import os
import re

MIN_CHARS = int(os.environ.get("HERMES_FE_TOK_MIN_CHARS", "65536"))
PIECES = int(os.environ.get("HERMES_FE_TOK_PIECES", "8"))
# A '\n' after which the whitespace run contains no further '\r'/'\n' (only ' ' or '\t') and ends at a plainly
# non-whitespace character (word character, quote, bracket, dash, '*'; never '<', so never right before an added
# token). Indented paragraphs ('\n    The') and dialogue ('\n"Yes') are common in books; a split after the first of
# several newlines ('\n\nThe') or inside '\n  \n' would NOT be exact (the regex keeps such runs in one pre-token).
_SAFE = re.compile(r"\n(?=[ \t]*[\w\"'\u201c\u2018(\[\-\u2014*])")
# The tokenizer regex the exactness argument was made for (Qwen2 / Qwen3 / Qwen3.5 family).
_QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
STATS = {"fast": 0, "fallback": 0, "pieces": 0, "chars": 0, "state_fallback": 0}
_CHECKED: dict = {}


def _log(msg):
    import sys
    print(f"[hermes] (pid {os.getpid()}) fe_tok: {msg}", file=sys.stderr, flush=True)


def supported(backend) -> tuple[bool, str]:
    """Whether the exactness argument applies to this `tokenizers.Tokenizer` (static part cached per object; the padding
    state is read on every call: encode_batch would pad the pieces. A truncation state is allowed: HF leaves vLLM's
    max_length on the backend after each call; encode_ids falls back if it cut any piece)."""
    try:
        if backend.padding is not None:
            return False, "padding configured on the tokenizer"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    key = id(backend)
    if key in _CHECKED:
        return _CHECKED[key]
    try:
        tj = json.loads(backend.to_str())
        norm = tj.get("normalizer") or {}
        pre = tj.get("pre_tokenizer") or {}
        post = tj.get("post_processor") or {}
        ok, why = True, "ok"
        if norm.get("type") != "NFC":
            ok, why = False, f"normalizer {norm.get('type')}"
        elif pre.get("type") != "Sequence" or len(pre.get("pretokenizers", [])) != 2:
            ok, why = False, "pre_tokenizer layout"
        else:
            sp, bl = pre["pretokenizers"]
            if sp.get("type") != "Split" or sp.get("behavior") != "Isolated" or sp.get("invert") \
                    or (sp.get("pattern") or {}).get("Regex") != _QWEN_SPLIT:
                ok, why = False, "split regex"
            elif bl.get("type") != "ByteLevel" or bl.get("use_regex") or bl.get("add_prefix_space"):
                ok, why = False, "byte level"
        if ok and post and post.get("type") != "ByteLevel":
            ok, why = False, f"post_processor {post.get('type')}"
        if ok:
            for a in tj.get("added_tokens", []):
                c = a.get("content", "")
                # lstrip / rstrip would let an added token absorb the whitespace around a split point
                if not c.startswith("<") or "\n" in c or a.get("lstrip") or a.get("rstrip") or a.get("single_word"):
                    ok, why = False, f"added token {c!r}"
                    break
        if ok and backend.encode("Ab\ncd", add_special_tokens=True).ids != backend.encode(
                "Ab\ncd", add_special_tokens=False).ids:
            ok, why = False, "post-processor adds tokens"
    except Exception as e:  # noqa: BLE001
        ok, why = False, f"{type(e).__name__}: {e}"
    _CHECKED[key] = (ok, why)
    return ok, why


def split_points(text: str, pieces: int) -> list[int]:
    n, pts = len(text), []
    for i in range(1, pieces):
        m = _SAFE.search(text, max(i * n // pieces, pts[-1] if pts else 0))
        if m is None:
            break
        p = m.end()
        if p >= n:
            break
        if not pts or p > pts[-1]:
            pts.append(p)
    return pts


def encode_ids(backend, text: str, pieces: int = PIECES) -> list[int] | None:
    """Token ids of `text` (no special tokens are added by the supported post-processor), or None when the text
    cannot be split (caller falls back)."""
    pts = split_points(text, pieces)
    if not pts:
        return None
    parts = [text[a:b] for a, b in zip([0] + pts, pts + [len(text)])]
    ids: list[int] = []
    for e in backend.encode_batch(parts, add_special_tokens=False):
        if e.overflowing:            # a (stale) truncation state on the backend cut this piece: fall back
            STATS["state_fallback"] += 1
            return None
        ids.extend(e.ids)
    STATS["pieces"] += len(parts)
    return ids


def fast_tokenize(tokenizer, text: str, kwargs: dict) -> list[int] | None:
    """Ids for vLLM's `tokenizer(text, **kwargs)` or None (fall back to it)."""
    if not isinstance(text, str) or len(text) < MIN_CHARS:
        return None
    if set(kwargs) - {"truncation", "max_length", "add_special_tokens"}:
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch"):
        return None
    if getattr(backend, "encode_special_tokens", False):
        return None
    ok, why = supported(backend)
    if not ok:
        if STATS["fallback"] == 0:
            _log(f"disabled for this tokenizer ({why})")
        STATS["fallback"] += 1
        return None
    ids = encode_ids(backend, text)
    if ids is None:
        STATS["fallback"] += 1
        return None
    max_length = kwargs.get("max_length")
    if kwargs.get("truncation") and max_length is not None and len(ids) > max_length:
        STATS["fallback"] += 1                  # truncation would apply: let the tokenizer do it
        return None
    STATS["fast"] += 1
    STATS["chars"] += len(text)
    return ids


def install(log=_log) -> bool:
    """Patch vLLM's renderer (API server process; harmless elsewhere)."""
    try:
        import inspect
        from vllm.renderers.base import BaseRenderer
    except Exception as e:  # noqa: BLE001
        log(f"fe_tok: not installed ({type(e).__name__}: {e})")
        return False
    if getattr(BaseRenderer, "_hermes_fe_tok", False):
        return True
    orig = BaseRenderer._tokenize_prompt
    src = inspect.getsource(orig)
    if 'tokenizer(prompt["prompt"], **kwargs)' not in src or "_build_tokens_prompt" not in src:
        log("fe_tok: not installed (BaseRenderer._tokenize_prompt differs from the analysed v0.34 source)")
        return False

    def _tokenize_prompt(self, prompt, params):
        try:
            text = prompt.get("prompt") if isinstance(prompt, dict) else None
            if isinstance(text, str) and len(text) >= MIN_CHARS and not self._wants_offsets(prompt, params):
                ids = fast_tokenize(self.get_tokenizer(), text, params.get_encode_kwargs())
                if ids is not None:
                    return self._build_tokens_prompt(ids, prompt)
        except Exception as e:  # noqa: BLE001
            STATS["fallback"] += 1
            log(f"fe_tok: fallback after {type(e).__name__}: {e}")
        return orig(self, prompt, params)

    BaseRenderer._tokenize_prompt = _tokenize_prompt
    BaseRenderer._hermes_fe_tok = True
    log(f"fe_tok: installed (min {MIN_CHARS} chars, {PIECES} pieces)")
    return True
