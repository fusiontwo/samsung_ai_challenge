"""Scripted responses for the live differential tests, with what each one is expected to show.

Timing: G is the scripted gap around every event whose identification is asserted; TOL is the stated tolerance
between the moment the server hands an event to the kernel and the moment the client stamps it (same process, same
`time.perf_counter()` clock, loopback). TOL < G, so "within TOL of event k" also means "not event k - 1 or k + 1".
Observed skew on the dev host is below 5 ms; TOL only has to absorb scheduling hiccups of a busy machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from benchmarks.evaluation.official_like.fake_server import (SSE_DONE, Drop, Script, Send, Wait, sse_json, sse_text,
                                                             sse_usage)

G = 0.30
TOL = 0.20
GOLD = "The answer is Emma"
FINAL = sse_text("", finish_reason="stop")          # vLLM's last content chunk: empty text + finish_reason


@dataclass(frozen=True)
class Scenario:
    name: str
    script: Script
    output: str                        # text the client must end up with
    tokens: int                        # its token count under official_driver.WordTokenizer
    first_text_send: Optional[int]     # index of the Send that completes the first non-empty text; None = none
    tpot: bool                         # does the client define a TPOT
    error: Optional[str] = None        # prefix of the client's error string; None = no error
    done_at: Optional[str] = "ended"   # server-side moment the client's `done` follows: ended | dropped | None
    parse_error: bool = False          # the error comes from reading the stream (sse.read_lines predicts it)
    wire_readable: bool = True         # False: the HTTP library fails before the client's code sees the line
    gold: Any = GOLD
    kind: str = "en_sum_blank"
    max_tokens: int = 128
    what: str = ""


def _seq(*texts: str, gap: float = 0.03) -> list[Any]:
    steps: list[Any] = []
    for t in texts:
        steps += [Send(sse_text(t)), Wait(gap)]
    return steps[:-1]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("normal", Script((*_seq("The", " answer", " is", " Emma", "."), Send(FINAL), Send(SSE_DONE))),
             "The answer is Emma.", 5, 0, True, what="one token per event"),
    Scenario("one_token", Script((Send(sse_text("Emma")), Wait(G), Send(FINAL), Send(SSE_DONE))),
             "Emma", 1, 0, False, what="1 output token: no TPOT, however long the stream stays open"),
    Scenario("two_tokens", Script((Send(sse_text("Emma")), Wait(G), Send(sse_text(" Woodhouse")), Send(FINAL),
                                   Send(SSE_DONE))),
             "Emma Woodhouse", 2, 0, True, what="2 output tokens: TPOT = (done - first text) / 1"),
    Scenario("empty", Script((Send(FINAL), Wait(0.05), Send(SSE_DONE))),
             "", 0, None, False, what="no text at all: no TTFT, no TPOT, score 0, and NOT an error"),
    Scenario("role_first", Script((Send(sse_json({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})),
                                   Send(sse_text("")), Send(sse_text(None)), Wait(G), Send(sse_text("The")), Wait(G),
                                   Send(sse_text(" answer is Emma")), Send(SSE_DONE))),
               "The answer is Emma", 4, 3, True, what="role-only, empty and null text first: none is the first text"),
    Scenario("coalesced_event", Script((Send(sse_text("The answer is Emma")), Wait(G), Send(SSE_DONE))),
             "The answer is Emma", 4, 0, True, what="4 tokens in ONE event: TPOT = time to the stream end / 3"),
    Scenario("coalesced_write", Script((Send(sse_text("The") + sse_text(" answer") + sse_text(" is Emma")), Wait(G),
                                        Send(SSE_DONE))),
             "The answer is Emma", 4, 0, True, what="3 events in one write"),
    Scenario("split_event", Script((Send(b'data: {"choices":[{"text":"Em'), Wait(G),
                                    Send(b'ma Woodhouse"}]}\n\n'), Wait(G), Send(SSE_DONE))),
             "Emma Woodhouse", 2, 1, True, what="an event split over two writes: read when its newline arrives"),
    Scenario("usage_last", Script((*_seq("The", " answer is Emma"), Wait(G), Send(sse_usage(7, 999)),
                                   Send(SSE_DONE))),
             "The answer is Emma", 4, 0, True,
             what="usage-only last event: ignored for the count, but the wait for it is in TPOT and E2E"),
    Scenario("linger_after_done", Script((*_seq("The", " answer"), Send(SSE_DONE), Wait(G))),
             "The answer", 2, 0, True, what="the stream stays open after [DONE]: done = end of the body"),
    Scenario("http_500", Script(status=500, error_body=b'{"error": {"message": "boom", "code": 500}}'),
             "", 0, None, False, error='RuntimeError: HTTP 500: {"error": {"message": "boom", "code": 500}}',
             what="HTTP status other than 200"),
    Scenario("disconnect", Script((*_seq("The", " answer"), Wait(0.9), Drop())),
             "The answer", 2, 0, False, error="ClientPayloadError: Response payload is not completed",
             done_at="dropped", what="connection closed mid-stream (chunked body): error, partial text kept; "
                                     "finishes LAST, so a failed request sets the run's duration"),
    Scenario("disconnect_reset", Script((*_seq("The", " answer"), Wait(0.1), Drop(reset=True))),
             "The answer", 2, 0, False, error="", done_at="dropped",
             what="connection reset mid-stream (chunked body): some error (its class is aiohttp's business)"),
    Scenario("disconnect_unframed", Script((*_seq("The", " answer"), Wait(0.1), Drop()), framing="close"),
             "The answer", 2, 0, True, done_at="dropped",
             what="same cut on a body without length framing: indistinguishable from a normal end, NO error"),
    Scenario("inband_error", Script((Send(sse_text("The")), Wait(0.03),
                                     Send(sse_json({"error": {"message": "CUDA out of memory", "code": 500}})),
                                     Send(SSE_DONE))),
             "The", 1, 0, False, what="error object inside the stream: not an error for the client"),
    Scenario("event_field", Script((Send(sse_text("The")), Wait(0.03), Send(b"event: token\n" + sse_text(" answer")),
                                    Wait(0.1), Send(SSE_DONE))),
             "The", 1, 0, False, error="JSONDecodeError", done_at=None, parse_error=True,
             what="an SSE field other than data: fails JSON parsing"),
    Scenario("not_an_object", Script((Send(sse_text("The")), Send(b"data: null\n\n"), Send(sse_text(" lost")),
                                      Send(SSE_DONE))),
             "The", 1, 0, False, error="AttributeError", done_at=None, parse_error=True,
             what="JSON that is not an object: error, later text is never read"),
    Scenario("comments_crlf", Script((Send(b": ping\r\n\r\n"), Wait(G),
                                      Send(b'data:{"choices":[{"text":"The"}]}\r\n\r\n'), Send(b": keep-alive\n\n"),
                                      Send(b'data:   {"choices":[{"text":" answer"}]}  \r\n\r\n'),
                                      Send(b"data: [DONE]\r\n\r\n"))),
             "The answer", 2, 1, True, what="comments, CRLF, data: without blank"),
    Scenario("blank_first", Script((Send(sse_text("\n")), Wait(G), Send(sse_text("Emma")), Wait(0.03),
                                    Send(SSE_DONE))),
             "\nEmma", 1, 0, False, what="a newline is a first text; two text events, one token: no TPOT"),
    Scenario("unicode", Script((*_seq("É", " 책", "!"), Send(SSE_DONE))),
             "É 책!", 3, 0, True, gold="É 책", what="UTF-8 text; ROUGE has no token for it"),
    Scenario("after_done", Script((Send(sse_text("The")), Send(SSE_DONE), Send(sse_text(" answer")))),
             "The answer", 2, 0, True, what="text after [DONE] is still read"),
    Scenario("second_choice", Script((Send(sse_json({"choices": [{"index": 0, "text": "The"},
                                                                 {"index": 1, "text": " no"}]})),
                                      Send(sse_json({"choices": [{"index": 1, "text": " answer"},
                                                                 {"index": 0, "text": " no"}]})),
                                      Send(SSE_DONE))),
             "The answer", 2, 0, True, what="only the FIRST element of choices is read, whatever its index"),
    Scenario("tail_without_newline", Script((Send(sse_text("The")), Send(b'data: {"choices":[{"text":" answer"}]}'))),
             "The answer", 2, 0, True, what="last line without newline is read at the end of the body"),
    Scenario("long_line", Script((Send(sse_text("x" * 600_000)), Send(SSE_DONE))),
             "", 0, None, False, error="LineTooLong", done_at=None, wire_readable=False,
             what="one line over 524,288 bytes (aiohttp 3.14.5 line limit)"),
)

TIMEOUT_TOTAL = 0.5
TIMEOUT_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("stall_after_text", Script((*_seq("The", " answer"), Wait(30), Send(SSE_DONE))),
             "The answer", 2, 0, False, error="TimeoutError: ", done_at=None,
             what="total timeout while streaming: error, partial text kept"),
    Scenario("stall_before_text", Script((Wait(30), Send(SSE_DONE))),
             "", 0, None, False, error="TimeoutError: ", done_at=None, what="total timeout before any byte"),
    Scenario("quick", Script((*_seq("The", " answer is Emma"), Send(SSE_DONE))),
             "The answer is Emma", 4, 0, True, what="a clean request next to the timeouts"),
)
