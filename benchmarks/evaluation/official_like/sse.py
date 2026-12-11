"""What the official client makes of a response body: the stream-reading rule of bench.py:55-66, restated.

The client iterates the body LINE by line (`async for line in resp.content`: bytes up to and including each "\\n",
and whatever is left at the end of the body) and, for each line:

1. decodes it as UTF-8 and strips surrounding whitespace;
2. skips it when it starts with ":" (SSE comment / keep-alive);
3. removes ONE leading "data:" and strips again; skips it when nothing is left or it is "[DONE]"
   (reading goes on after "[DONE]": the stream ends when the body ends);
4. parses the rest as JSON and takes `choices[0].text`; a missing / empty `choices` or a missing / empty / null
   `text` gives the empty string;
5. stamps the first-text time at the first line whose text is non-empty (any non-empty string: one blank counts);
6. appends the text (also the empty ones) to the output.

Any exception in 1-4 ends the reading and becomes the request's error, as `"<ExceptionName>: <message>"` cut to 200
characters; the text collected before it stays in the output. Consequences that follow from the code and are
confirmed against the client in tests/evaluation/test_official_parity.py:

- an SSE field other than `data:` (`event:`, `id:`, `retry:`) is not skipped: it fails JSON parsing = an error;
- an in-band error event (`data: {"error": ...}`, no `choices`) is NOT an error: it reads as an empty text;
- a chat-style chunk (`choices[0].delta`) has no `text`: it never counts as text;
- `usage` is never read; only `choices[0]` is read.

Not modelled: a non-string truthy `text` (the client then fails outside its try block and the whole run aborts).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class StreamReading:
    """Result of reading a body the way the official client does."""
    output: str                       # "".join of every text piece read before the end or the first exception
    first_text_line: Optional[int]    # index of the line that carried the first non-empty text
    error: Optional[str]              # the client's error string for a parsing failure, else None
    lines_read: int                   # lines consumed, including the failing one


def http_status_error(status: int, body: str) -> str:
    """The client's error string for a response whose status is not 200 (bench.py:53-54, 68): the body is cut to
    200 characters, then the whole string to 200. Such a request has no first text and an empty output."""
    return f"RuntimeError: HTTP {status}: {body[:200]}"[:200]


def split_lines(body: bytes) -> list[bytes]:
    """The lines the client's iteration yields: each ends with b"\\n" except a non-empty remainder at the end."""
    out = body.split(b"\n")
    tail = out.pop()
    lines = [x + b"\n" for x in out]
    if tail:
        lines.append(tail)
    return lines


def text_of_line(line: bytes) -> Optional[str]:
    """The text piece of one line, None for a skipped line. Raises what the client's expressions raise."""
    data = line.decode().strip()
    if data.startswith(":"):
        return None
    data = data.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    choices = json.loads(data).get("choices") or []
    return (choices[0].get("text") or "") if choices else ""


def read_lines(lines: Iterable[bytes]) -> StreamReading:
    """Read body lines as the official client does."""
    pieces: list[str] = []
    first: Optional[int] = None
    count = 0
    for i, line in enumerate(lines):
        count = i + 1
        try:
            text = text_of_line(line)
        except Exception as e:  # the client catches Exception around the whole request
            return StreamReading("".join(pieces), first, f"{type(e).__name__}: {e}"[:200], count)
        if text is None:
            continue
        if text and first is None:
            first = i
        pieces.append(text)
    return StreamReading("".join(pieces), first, None, count)


@dataclass(frozen=True)
class TimedReading:
    """A body that arrived in timed pieces, read as the official client does."""
    output: str
    first_text: Optional[float]       # arrival time of the piece that completed the first line with text
    error: Optional[str]
    first_text_piece: Optional[int]   # index of that piece


def read_timed(pieces: Sequence[tuple[float, bytes]]) -> TimedReading:
    """Read a body given as (arrival time, bytes) pieces. A line exists for the client once its "\\n" has arrived,
    so a line split over several pieces carries the time of the piece that ends it, and several lines in one piece
    share that piece's time. A remainder without "\\n" is read when the body ends (time of the last piece)."""
    lines: list[bytes] = []
    owner: list[int] = []
    pending = b""
    for k, (_, data) in enumerate(pieces):
        pending += data
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            lines.append(line + b"\n")
            owner.append(k)
    if pending:
        lines.append(pending)
        owner.append(len(pieces) - 1)
    reading = read_lines(lines)
    if reading.first_text_line is None:
        return TimedReading(reading.output, None, reading.error, None)
    k = owner[reading.first_text_line]
    return TimedReading(reading.output, pieces[k][0], reading.error, k)
