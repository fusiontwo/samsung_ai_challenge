"""Drive the organizers' UNMODIFIED client (third_party/official_challenge/2627/client/bench.py) from a test.

`bench.main()` runs as shipped. Two of its inputs are substituted, because the originals need the model's tokenizer
files and a dataset download, and because the sample's arrival schedule takes 554 s:

- `bench.build_requests`   returns the request list of the test (the dict shape `build_requests` itself creates);
- `bench.AutoTokenizer`    returns a small deterministic tokenizer.

Everything the parity tests are about is the client's own code: `send_request`, `run`, the token count and scoring
lines of `main`, `summarize`, `task_records` and the four writers. `bench.run` is wrapped only to read its return
value (`start`); `replay=` replaces it by a coroutine that fills in recorded observations instead of doing HTTP.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import zlib
from pathlib import Path
from typing import Any, Optional

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIENT_DIR = ROOT / "third_party/official_challenge/2627/client"
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

import bench  # noqa: E402  official, unmodified
import sample_workloads  # noqa: E402  official, unmodified

OUTPUT_FILES = ("summary.json", "requests.jsonl", "tasks.log", "tasks.json")


class WordTokenizer:
    """Deterministic stand-in for the model's tokenizer: words and single punctuation marks, blanks dropped.
    Unlike the real tokenizer it gives 0 tokens for a text of blanks only (used on purpose in one test)."""

    _piece = re.compile(r"\w+|[^\w\s]")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False, "the official client counts without special tokens"
        return [zlib.crc32(p.encode()) & 0xFFFF for p in self._piece.findall(text)]


class _AutoTokenizerStub:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.loaded_from: list[str] = []

    def from_pretrained(self, path: str) -> Any:
        self.loaded_from.append(path)
        return self.tokenizer


def make_request(seq: int, rid: str, prompt: str, *, kind: str = "en_sum_blank", ref: int = 0, gold: Any = "",
                 max_tokens: int = 128, input_tokens: int = 1, offset: float = 0.0) -> dict[str, Any]:
    """A request dict exactly as `bench.build_requests` builds it (bench.py:40-41)."""
    return {"kind": kind, "prompt": prompt, "gold": gold, "ref": ref, "max_tokens": max_tokens,
            "input_tokens": input_tokens, "id": rid, "stage": bench.STAGE, "seq": seq, "offset": offset,
            "sent": None, "first_token": None, "done": None, "output": "", "error": None}


class OfficialRun:
    """Result of one `bench.main()` call."""

    def __init__(self, out: Path, reqs: list[dict[str, Any]], start: float, stdout: str, seed: int, base_url: str):
        self.out, self.reqs, self.start, self.stdout, self.seed, self.base_url = out, reqs, start, stdout, seed, base_url
        self.files = {name: (out / name).read_text() for name in OUTPUT_FILES}

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {r["id"]: r for r in self.reqs}


def run_official_main(out: Path, reqs: list[dict[str, Any]], base_url: str, *, tokenizer: Any = None,
                      seed: Optional[int] = None, replay: Optional[dict[str, Any]] = None,
                      total_timeout: Optional[float] = None) -> OfficialRun:
    """Call the unmodified `bench.main()`.

    replay         {"start": float, "observations": {id: {"sent", "first_token", "done", "output", "error"}}}:
                   instead of HTTP, `bench.run` is replaced by a coroutine that writes these observations into the
                   request dicts (what `send_request` would have written) and returns `start`. Everything after the
                   run is the client's own code.
    total_timeout  the client's `aiohttp.ClientTimeout(total=3600)` is built with this total instead (the timeout
                   PATH is the client's own; only the hour is shortened)."""
    tokenizer = tokenizer or WordTokenizer()
    captured: dict[str, float] = {}
    stdout = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bench, "build_requests", lambda tok, s: reqs)
        mp.setattr(bench, "AutoTokenizer", _AutoTokenizerStub(tokenizer))
        if replay is None:
            original_run = bench.run

            async def spy(url, model, rs):
                captured["start"] = await original_run(url, model, rs)
                return captured["start"]
            mp.setattr(bench, "run", spy)
        else:
            async def replayed(url, model, rs):
                for r in rs:
                    r.update(replay["observations"][r["id"]])
                captured["start"] = replay["start"]
                return captured["start"]
            mp.setattr(bench, "run", replayed)
        if total_timeout is not None:
            real_timeout = bench.aiohttp.ClientTimeout

            def shortened(total):
                assert total == 3600, "the official client asks for a total timeout of one hour"
                return real_timeout(total=total_timeout)
            mp.setattr(bench.aiohttp, "ClientTimeout", shortened)
        argv = ["bench.py", "--base-url", base_url, "--tokenizer", "unused-by-the-stub", "--out", str(out)]
        if seed is not None:
            argv += ["--seed", str(seed)]
        mp.setattr(sys, "argv", argv)
        with contextlib.redirect_stdout(stdout):
            bench.main()
    return OfficialRun(out, reqs, captured["start"], stdout.getvalue(), bench.SEED if seed is None else seed, base_url)
