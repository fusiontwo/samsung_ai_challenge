"""A scripted OpenAI-compatible SSE server (CPU, loopback) that records when it sent what.

Test harness for the metric-parity layer: the organizers' unmodified client is pointed at it, each request gets the
byte-exact response its script describes, and the server's own send times are the ground truth the client's
timestamps are compared with. Plain asyncio streams, so that the HTTP framing, the bytes of every write and the way
a connection ends are all under the script's control.

    server = ScriptedServer({"hello": Script((Send(sse_text(" there")), Wait(0.05), Send(SSE_DONE)))})
    base_url = server.start()          # background thread with its own event loop
    ...                                # a client POSTs /v1/completions with "prompt": "hello"
    server.stop()
    server.exchanges["hello"][0].sends # [(time before the write, bytes), ...]

The script of a request is chosen by its `prompt` string. Times are `time.perf_counter()` seconds: the clock of
the official client, so in one process the two sides are directly comparable.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Union

SSE_DONE = b"data: [DONE]\n\n"


@dataclass(frozen=True)
class Wait:
    """Do nothing for `seconds`."""
    seconds: float


@dataclass(frozen=True)
class Send:
    """Write `data` to the response body in ONE write (one HTTP chunk under chunked framing)."""
    data: bytes


@dataclass(frozen=True)
class Drop:
    """End the connection now WITHOUT ending the body properly. reset=True aborts it (TCP RST), else it is closed
    (FIN). Under chunked framing the client can tell that the body is incomplete; under close framing it cannot."""
    reset: bool = False


Step = Union[Wait, Send, Drop]


@dataclass(frozen=True)
class Script:
    """The response to one completion request.

    status   HTTP status; anything but 200 sends `error_body` with a Content-Length and no stream
    framing  "chunked": Transfer-Encoding: chunked, ended by the terminating chunk (what uvicorn-based servers such
             as vLLM send for a stream); "close": no length at all, the body ends when the connection closes
    """
    steps: tuple[Step, ...] = ()
    status: int = 200
    error_body: bytes = b""
    framing: str = "chunked"


@dataclass
class Exchange:
    """What the server saw and did for one completion request (perf_counter seconds)."""
    prompt: str
    payload: dict[str, Any]
    request_headers: dict[str, str]
    received: float                                   # the whole request body had been read
    sends: list[tuple[float, bytes]] = field(default_factory=list)   # (just before the write, body bytes)
    ended: Optional[float] = None                     # just before the body was ended properly
    dropped: Optional[float] = None                   # just before a Drop
    client_gone: Optional[float] = None               # a write failed: the client had closed the connection


def sse_text(text: Optional[str], **extra: Any) -> bytes:
    """One completions stream event `data: {...}\\n\\n` with `choices[0].text` = text (None = JSON null)."""
    choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": None, **extra}
    return sse_json({"id": "cmpl-fake", "object": "text_completion", "model": "submission", "choices": [choice]})


def sse_json(obj: Any) -> bytes:
    """One event `data: <json>\\n\\n` (non-ASCII characters are sent as UTF-8, as vLLM does)."""
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def sse_usage(prompt_tokens: int, completion_tokens: int) -> bytes:
    """A usage-only event: empty `choices`, as with stream_options.include_usage."""
    return sse_json({"id": "cmpl-fake", "object": "text_completion", "model": "submission", "choices": [],
                     "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                               "total_tokens": prompt_tokens + completion_tokens}})


class ScriptedServer:
    """Serves GET /v1/models and POST /v1/completions on 127.0.0.1 from a background thread."""

    def __init__(self, scripts: Mapping[str, Script], model: str = "submission", models_status: int = 200):
        self.scripts = dict(scripts)
        self.model = model
        self.models_status = models_status
        self.exchanges: dict[str, list[Exchange]] = {}
        self.models_requests = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._server: Optional[asyncio.AbstractServer] = None
        self._handlers: set[asyncio.Task[None]] = set()
        self.base_url = ""

    # ---- lifecycle -------------------------------------------------------------------------------------------
    def start(self) -> str:
        loop = asyncio.new_event_loop()
        self._loop = loop
        self._thread = threading.Thread(target=loop.run_forever, name="scripted-sse-server", daemon=True)
        self._thread.start()
        self._server = asyncio.run_coroutine_threadsafe(self._listen(), loop).result(timeout=10)
        port = self._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def _listen(self) -> asyncio.AbstractServer:
        return await asyncio.start_server(self._connection, "127.0.0.1", 0)

    def stop(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        asyncio.run_coroutine_threadsafe(self._shutdown(), loop).result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()
        self._loop = self._thread = None

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._handlers):
            task.cancel()
        await asyncio.gather(*self._handlers, return_exceptions=True)

    def __enter__(self) -> "ScriptedServer":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ---- HTTP ------------------------------------------------------------------------------------------------
    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._handlers.add(task)
        try:
            while True:                                   # keep-alive: several requests per connection
                request_line = await reader.readline()
                if not request_line.strip():
                    break
                method, path, _ = request_line.decode().split(maxsplit=2)
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    name, _, value = line.decode().partition(":")
                    headers[name.strip().lower()] = value.strip()
                body = await reader.readexactly(int(headers.get("content-length", "0")))
                if method == "GET" and path == "/v1/models":
                    self.models_requests += 1
                    doc = {"object": "list", "data": [{"id": self.model, "object": "model"}]}
                    await self._plain(writer, self.models_status, json.dumps(doc).encode())
                elif method == "POST" and path == "/v1/completions":
                    if not await self._completion(headers, body, writer):
                        break
                else:
                    await self._plain(writer, 404, b'{"error": "not found"}')
        except (asyncio.CancelledError, ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self._handlers.discard(task)
            writer.close()

    @staticmethod
    async def _plain(writer: asyncio.StreamWriter, status: int, body: bytes) -> None:
        writer.write(f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()

    async def _completion(self, headers: dict[str, str], body: bytes, writer: asyncio.StreamWriter) -> bool:
        """Play the script of the request. Returns whether the connection can serve another request."""
        received = time.perf_counter()
        payload = json.loads(body)
        prompt = payload.get("prompt")
        ex = Exchange(prompt=prompt, payload=payload, request_headers=headers, received=received)
        self.exchanges.setdefault(prompt, []).append(ex)
        script = self.scripts.get(prompt)
        if script is None:
            await self._plain(writer, 404, json.dumps({"error": f"no script for prompt {prompt!r}"}).encode())
            return True
        if script.status != 200:
            for step in script.steps:                     # only waits make sense before an error status
                if isinstance(step, Wait):
                    await asyncio.sleep(step.seconds)
            ex.ended = time.perf_counter()
            await self._plain(writer, script.status, script.error_body)
            return True
        chunked = script.framing == "chunked"
        head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
        head += "Transfer-Encoding: chunked\r\n\r\n" if chunked else "Connection: close\r\n\r\n"
        try:
            writer.write(head.encode())
            await writer.drain()
            for step in script.steps:
                if isinstance(step, Wait):
                    await asyncio.sleep(step.seconds)
                elif isinstance(step, Send):
                    data = step.data
                    if chunked and not data:              # an empty chunk would END a chunked body: nothing to send
                        continue
                    wire = (f"{len(data):x}\r\n".encode() + data + b"\r\n") if chunked else data
                    ex.sends.append((time.perf_counter(), data))
                    writer.write(wire)
                    await writer.drain()
                else:
                    ex.dropped = time.perf_counter()
                    if step.reset:
                        writer.transport.abort()
                    return False
            ex.ended = time.perf_counter()
            if chunked:
                writer.write(b"0\r\n\r\n")
                await writer.drain()
                return True
            return False                                  # close framing: closing the connection ends the body
        except ConnectionError:
            ex.client_gone = time.perf_counter()
            return False
