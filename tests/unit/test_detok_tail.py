"""DETOK-TAIL (src/hermes/engine/detok_tail.py): the decode stream is primed with the last K prompt tokens; every
streamed piece of text equals the stock whole-prompt priming whenever the prompt ends on a complete character."""
import os
import random
import sys
import types

import pytest

from hermes.engine import detok_tail

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen3.5-9B"))

# The two lines of vLLM 0.34's vllm/v1/engine/detokenizer.py that build a DecodeStream (FastIncrementalDetokenizer
# __init__ and the invalid-prefix reset of _protected_step), with the module-level `tokenizers` lookup they use.
VLLM_LIKE = '''
import tokenizers.decoders
INVALID_PREFIX_ERR_MSG = "Invalid prefix encountered"

class FastIncrementalDetokenizer:
    def __init__(self, tokenizer, request):
        self.tokenizer = tokenizer._tokenizer
        self.skip_special_tokens = request.sampling_params.skip_special_tokens
        self.stream = tokenizers.decoders.DecodeStream(
            ids=request.prompt_token_ids,
            skip_special_tokens=self.skip_special_tokens,
        )

    def decode_next(self, next_token_id):
        try:
            token = self.stream.step(self.tokenizer, next_token_id)
        except Exception as e:
            if not str(e).startswith(INVALID_PREFIX_ERR_MSG):
                raise e
            self.stream = tokenizers.decoders.DecodeStream(skip_special_tokens=self.skip_special_tokens)
            token = self.stream.step(self.tokenizer, next_token_id)
        return token or ""
'''


def _vllm_like_module():
    mod = types.ModuleType("vllm_like_detokenizer")
    exec(compile(VLLM_LIKE, "vllm_like_detokenizer", "exec"), mod.__dict__)
    return mod


@pytest.fixture
def fresh_state(monkeypatch):
    monkeypatch.setattr(detok_tail, "STATE", {"installed": False, "tail": 0, "full": 0, "disabled": False, "k": 0})


@pytest.fixture(scope="module")
def tok():
    tokenizers = pytest.importorskip("tokenizers")
    path = os.path.join(MODEL_DIR, "tokenizer.json")
    if not os.path.exists(path):
        pytest.skip(f"no tokenizer at {path}")
    return tokenizers.Tokenizer.from_file(path)


def _req(ids, skip=True):
    return types.SimpleNamespace(prompt_token_ids=ids, sampling_params=types.SimpleNamespace(skip_special_tokens=skip))


def _stream_text(mod, tok, prompt, out, skip=True):
    det = mod.FastIncrementalDetokenizer(types.SimpleNamespace(_tokenizer=tok), _req(prompt, skip))
    return [det.decode_next(t) for t in out]


def test_rule_keeps_stock_priming_for_short_prompts_and_unfinished_characters():
    dec = lambda ids: "".join(map(str, ids))  # noqa: E731
    assert detok_tail.tail_ids(None, 8, dec) is None
    assert detok_tail.tail_ids([1, 2, 3], 8, dec) is None            # not longer than K: nothing to save
    assert detok_tail.tail_ids(list(range(20)), 0, dec) is None       # off
    assert detok_tail.tail_ids(list(range(20)), 4, dec) == [16, 17, 18, 19]
    assert detok_tail.tail_ids(list(range(20)), 4, lambda ids: "ab�") is None   # ends inside a character


def test_off_by_default(fresh_state, monkeypatch):
    monkeypatch.delenv("HERMES_DETOK_TAIL", raising=False)
    mod = _vllm_like_module()
    assert detok_tail.install(module=mod) is False
    assert mod.tokenizers.decoders.DecodeStream.__module__ != detok_tail.__name__


def test_identical_text_on_real_tokenizer(fresh_state, tok):
    stock, patched = _vllm_like_module(), _vllm_like_module()
    logs = []
    assert detok_tail.install(log=lambda m, *a: logs.append(m % a), module=patched, k=32)
    assert "detok_tail: installed" in logs[0]
    text = open(os.path.join(os.path.dirname(__file__), "..", "..", "AGENTS.md"), encoding="utf-8").read()
    text += ("한국어 문장과 中文句子 そして日本語 🙂🚀 naïve café — “quotes” ½ ∑ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 "
             "<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text * 3, add_special_tokens=False).ids
    vocab = tok.get_vocab_size()
    rng = random.Random(7)
    used_tail = 0
    for case in range(300):
        n = rng.choice([40, 300, 3000, 20000])
        start = rng.randrange(0, len(ids) - n - 400)
        prompt = ids[start:start + n]
        if tok.decode(prompt[-32:], skip_special_tokens=True).endswith("�"):
            continue
        out = ids[start + n:start + n + rng.choice([1, 2, 5, 60])] if case % 2 else \
            [rng.randrange(vocab) for _ in range(rng.choice([1, 3, 20]))]
        skip = bool(case % 3)
        before = detok_tail.STATE["tail"]
        assert _stream_text(patched, tok, prompt, out, skip) == _stream_text(stock, tok, prompt, out, skip), case
        used_tail += detok_tail.STATE["tail"] - before
    assert used_tail > 200


def test_prompt_ending_inside_a_character_keeps_stock_priming(fresh_state, tok):
    patched = _vllm_like_module()
    detok_tail.install(module=patched, k=16)
    pieces = [tok.encode(c, add_special_tokens=False).ids for c in "𝔘𝔫𝔦𝔠𝔬𝔡𝔢𓀀𓁐🜁🝖ꙮ"]
    char = next(p for p in pieces if len(p) > 1 and tok.decode(p[:-1]).endswith("\ufffd"))
    prompt = tok.encode("plain ascii text " * 20, add_special_tokens=False).ids + char[:-1]
    _stream_text(patched, tok, prompt, char[-1:] + [11], True)
    assert detok_tail.STATE["full"] == 1 and detok_tail.STATE["tail"] == 0


def test_reset_path_without_ids_goes_to_the_library(fresh_state, tok):
    patched = _vllm_like_module()
    detok_tail.install(module=patched, k=8)
    stream = patched.tokenizers.decoders.DecodeStream(skip_special_tokens=True)
    assert type(stream).__name__ == "DecodeStream" and detok_tail.STATE["tail"] == detok_tail.STATE["full"] == 0


def test_error_in_the_rule_falls_back_to_stock_for_good(fresh_state):
    tokenizers = pytest.importorskip("tokenizers")
    patched = _vllm_like_module()
    logs = []
    detok_tail.install(log=lambda m, *a: logs.append(m % a), module=patched, k=4)

    class Broken:
        def decode(self, *a, **k):
            raise RuntimeError("boom")

    patched.FastIncrementalDetokenizer(types.SimpleNamespace(_tokenizer=Broken()), _req(list(range(50))))
    assert detok_tail.STATE["disabled"] and any("detok_tail: disabled after RuntimeError" in m for m in logs)
    assert isinstance(patched.tokenizers.decoders.DecodeStream(ids=[1, 2, 3]), tokenizers.decoders.DecodeStream)


def test_identical_text_on_official_sample_prompts(fresh_state, tok):
    """The 60 public sample prompts, chat-templated by the official client (skipped when the dataset is not cached)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    client = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "official_challenge", "2627", "client")
    sys.path.insert(0, os.path.abspath(client))
    try:
        transformers = pytest.importorskip("transformers")
        import bench
        hf = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
        reqs = bench.build_requests(hf, 20261201)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"official sample not available offline: {type(e).__name__}: {e}")
    finally:
        sys.path.remove(os.path.abspath(client))
    stock, patched = _vllm_like_module(), _vllm_like_module()
    detok_tail.install(module=patched, k=32)
    gold = [tok.encode(str(r.get("gold") or "answer"), add_special_tokens=False).ids[:40] + [248046] for r in reqs]
    for r, out in zip(reqs, gold):
        prompt = tok.encode(r["prompt"], add_special_tokens=True).ids
        assert _stream_text(patched, tok, prompt, out) == _stream_text(stock, tok, prompt, out), r["id"]
    assert detok_tail.STATE["tail"] == len(reqs) and detok_tail.STATE["full"] == 0
