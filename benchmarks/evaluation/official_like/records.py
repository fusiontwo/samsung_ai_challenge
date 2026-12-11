"""Raw per-request records: what one client observed of one request, before any metric is derived.

All times are seconds on ONE monotonic clock (the official client uses `time.perf_counter()`); only differences of
them are ever used.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Union

from . import rouge

Number = Union[int, float]


class Tokenizer(Protocol):
    """The part of a Hugging Face tokenizer the official client uses for the output token count."""

    def encode(self, text: str, add_special_tokens: bool = ...) -> Sequence[int]: ...


Scorer = Callable[[str, str, Any], Number]


@dataclass(frozen=True)
class RequestRecord:
    """One request as the client saw it.

    sent          just before the HTTP request left the client
    first_text    arrival of the first stream line whose `choices[0].text` was a non-empty string; None if there
                  was none (empty answer, error before any text)
    done          after the response ended or failed (set for failed requests too)
    output        concatenation of every received text piece, also for a request that failed half way
    error         None for a clean request, else the client's error string
    output_tokens number of tokens of `output` under the model's tokenizer (re-tokenization by the client; never the
                  server's usage, never the number of stream chunks); None = not counted yet
    score         ROUGE-Lsum F1 of `output` against `gold`; None = not scored yet, or a failed request
    ref           the official client's `ref` field: the id of the book the request is about (NOT a latency
                  reference)
    """
    id: str
    seq: int
    sent: float
    first_text: Optional[float]
    done: float
    output: str = ""
    error: Optional[str] = None
    output_tokens: Optional[int] = None
    score: Optional[Number] = None
    scored: bool = False
    kind: str = ""
    ref: Any = None
    stage: str = "sample"
    gold: Any = None
    input_tokens: Optional[int] = None


def from_official_request(req: Mapping[str, Any], keep_derived: bool = False) -> RequestRecord:
    """A record from the official client's in-memory request dict (the keys `bench.build_requests` creates and
    `bench.send_request` fills in). Only the raw observations are taken; `keep_derived=True` also takes over the
    token count and the score that `bench.main` computed (then nothing is recomputed for that request)."""
    derived = keep_derived and "output_tokens" in req and "score" in req
    return RequestRecord(
        id=req["id"], seq=req["seq"], sent=req["sent"], first_text=req["first_token"], done=req["done"],
        output=req["output"], error=req["error"], output_tokens=req["output_tokens"] if derived else None,
        score=req["score"] if derived else None, scored=bool(derived), kind=req.get("kind", ""), ref=req.get("ref"),
        stage=req.get("stage", "sample"), gold=req.get("gold"), input_tokens=req.get("input_tokens"))


def count_output_tokens(output: str, tokenizer: Tokenizer) -> int:
    """The official count (bench.py:168): tokens of the whole output text, without special tokens."""
    return len(tokenizer.encode(output, add_special_tokens=False))


def finalize(records: Sequence[RequestRecord], tokenizer: Optional[Tokenizer] = None,
             scorer: Scorer = rouge.score) -> list[RequestRecord]:
    """What the official client does to every request after the run (bench.py:167-169): count the output tokens of
    EVERY request (failed ones too) and score the ones without error. Records that already carry a token count or a
    score keep them. The score of a request with a truthy `error` is None, exactly as in the client."""
    out = []
    for r in records:
        tokens = r.output_tokens
        if tokens is None:
            if tokenizer is None:
                raise ValueError(f"request {r.id}: no output_tokens and no tokenizer to count them")
            tokens = count_output_tokens(r.output, tokenizer)
        score = r.score
        if not r.scored:
            score = None if r.error else scorer(r.kind, r.output, r.gold)
        out.append(replace(r, output_tokens=tokens, score=score, scored=True))
    return out
