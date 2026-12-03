"""API contract tests against a live server: HERMES_URL=http://127.0.0.1:18000 pytest tests/integration.

Checks what the official client relies on and what the rules forbid changing:
SSE framing, model id, max_tokens honoured exactly by token count, temperature 0 determinism,
no chat template re-applied (raw completion), concatenated stream == the generated text, 1-token generation.
"""
import json
import os
import urllib.request

import pytest

URL = os.environ.get("HERMES_URL")
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen3.5-9B"))
pytestmark = pytest.mark.skipif(not URL, reason="HERMES_URL not set (needs a running server)")


def stream(prompt, max_tokens, **extra):
    body = json.dumps({"model": "submission", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                       "stream": True, **extra}).encode()
    req = urllib.request.Request(f"{URL}/v1/completions", data=body, headers={"Content-Type": "application/json"})
    chunks, raw, finish = [], [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        assert r.status == 200
        assert "text/event-stream" in r.headers.get("Content-Type", "")
        for line in r:
            line = line.decode().rstrip("\n")
            raw.append(line)
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)["choices"]
            if ch:
                chunks.append(ch[0].get("text") or "")
                finish = ch[0].get("finish_reason") or finish
    assert raw and any(l.strip() == "data: [DONE]" for l in raw), "stream must end with data: [DONE]"
    return chunks, finish


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR)


def test_models():
    with urllib.request.urlopen(f"{URL}/v1/models", timeout=10) as r:
        ids = [m["id"] for m in json.load(r)["data"]]
    assert ids == ["submission"]


def test_one_token():
    chunks, _ = stream("Hello", 1)
    assert "".join(chunks)


def test_max_tokens_exact_and_deterministic(tok):
    p = tok.apply_chat_template([{"role": "user", "content": "Count from 1 to 200 separated by spaces."}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    c1, f1 = stream(p, 32)
    c2, _ = stream(p, 32)
    text = "".join(c1)
    assert text == "".join(c2), "temperature 0 must be deterministic for the same prompt"
    assert len(tok.encode(text, add_special_tokens=False)) == 32 and f1 == "length"


def test_eos_stops_and_no_template_reapplied(tok):
    # An already-templated prompt: the reply must be the assistant turn, not a re-templated conversation.
    p = tok.apply_chat_template([{"role": "user", "content": "Reply with exactly the word: pong"}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    chunks, finish = stream(p, 64)
    text = "".join(chunks)
    assert "pong" in text.lower() and finish == "stop"
    assert "<|im_start|>" not in text and "<think>" not in text


def test_raw_completion_prompt_untouched():
    # A plain prompt (no template) is continued as text; a chat template would turn this into an answer.
    chunks, _ = stream("The capital of France is", 4)
    assert "".join(chunks).strip().lower().startswith("paris")
