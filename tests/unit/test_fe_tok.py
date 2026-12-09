"""FE-TOK (src/hermes/engine/fe_tok.py): split-and-batch tokenization must give exactly the ids of one tokenizer call."""
import os
import random
import sys

import pytest

from hermes.engine import fe_tok

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen3.5-9B"))


def test_split_points_end_a_whitespace_run_with_its_last_newline():
    text = "abc\n1x\n\nDef ghi\n Jk\nlmn\r\nOp\n<|x|>\né\n    Indented\n\t\"Quote\n  \n\nX" * 50
    pts = fe_tok.split_points(text, 16)
    assert pts == sorted(set(pts)) and pts
    for p in pts:
        assert text[p - 1] == "\n"
        rest = text[p:].lstrip(" \t")
        assert rest and not rest[0].isspace() and rest[0] != "<"


def test_no_split_point_means_fallback():
    assert fe_tok.split_points("no newline here " * 100, 8) == []
    assert fe_tok.split_points("x\n\n<|a|>\n  \n\n\t<b>" * 100, 8) == []


@pytest.fixture(scope="module")
def backend():
    tokenizers = pytest.importorskip("tokenizers")
    path = os.path.join(MODEL_DIR, "tokenizer.json")
    if not os.path.exists(path):
        pytest.skip(f"no tokenizer at {path}")
    return tokenizers.Tokenizer.from_file(path)


def test_qwen_tokenizer_is_supported(backend):
    ok, why = fe_tok.supported(backend)
    assert ok, why


def test_tokenizer_padding_or_truncation_state(backend):
    tokenizers = pytest.importorskip("tokenizers")
    b = tokenizers.Tokenizer.from_str(backend.to_str())
    text = "Chapter One\nIt was a dark night.\n" * 4000
    ref = b.encode(text, add_special_tokens=False).ids
    b.enable_padding(length=64)              # encode_batch would pad every piece: not supported
    assert not fe_tok.supported(b)[0]
    b.no_padding()
    assert fe_tok.supported(b)[0]
    b.enable_truncation(128)                 # a stale small truncation would cut the pieces: fall back
    assert fe_tok.encode_ids(b, text, 8) is None
    b.enable_truncation(262145)              # what HF leaves after vLLM's calls: pieces stay whole, exact
    assert fe_tok.encode_ids(b, text, 8) == ref
    b.no_truncation()
    assert fe_tok.encode_ids(b, text, 8) == ref


def _adversarial_texts(seed=0, n=40):
    rng = random.Random(seed)
    atoms = ["\n", "\n\n", "\r\n", " \n", "\t\n", "\n ", "  ", " ", ".", ",", "'s", "'ll", "  \n\n", "...\n", "—",
             "The", "word", "Élan", "é", "é", "́", "ß", "日本語", "한국어", "Ⅻ", "²", "42", "3.14", "_x",
             "<|im_start|>", "<|im_end|>", "<think>", "</think>", "user\n", "assistant\n", "?!", "\"", "(", " ",
             " ", "x\ńy", "\nA", "\na", "\nÉ", "\n日", "\n1", "\n_", "\n<", "\ń", "emoji 🙂", "\n🙂"]
    atoms += ["\n    ", "\n\t", "\n  \n", "\n\"", "\n“", "\n'", "\n(", "\n-", "\n—", "\n*", " ",
              "\x0b", "\x0c", "\x85", "\x1c", "　", " \n ", "\n \t ", "'S", "'T", "\n  ", "\n\x1c"]
    out = []
    for _ in range(n):
        out.append("".join(rng.choice(atoms) for _ in range(rng.randint(2000, 6000))))
    return out


def test_exact_on_adversarial_texts(backend):
    for text in _adversarial_texts():
        ref = backend.encode(text, add_special_tokens=True).ids
        for k in (2, 3, 8, 32):
            got = fe_tok.encode_ids(backend, text, k)
            if got is not None:
                assert got == ref, k


def test_fast_tokenize_contract(backend):
    class Tok:                       # minimal stand-in for vLLM's HF tokenizer wrapper
        backend_tokenizer = backend
    text = "Chapter One\nIt was a dark night.\n" * 4000
    ref = backend.encode(text, add_special_tokens=True).ids
    assert fe_tok.fast_tokenize(Tok(), text, {"truncation": True, "max_length": 262145,
                                              "add_special_tokens": True}) == ref
    # truncation that would apply, unknown kwargs and short texts fall back
    assert fe_tok.fast_tokenize(Tok(), text, {"truncation": True, "max_length": 100, "add_special_tokens": True}) is None
    assert fe_tok.fast_tokenize(Tok(), text, {"return_offsets_mapping": True}) is None
    assert fe_tok.fast_tokenize(Tok(), "short\ntext", {}) is None


def test_exact_on_official_sample_prompts(backend):
    """All 60 official sample prompts (needs the cached InfiniteBench file; skipped otherwise)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    client = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "official_challenge", "2627", "client")
    sys.path.insert(0, os.path.abspath(client))
    try:
        transformers = pytest.importorskip("transformers")
        import bench
        tok = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
        reqs = bench.build_requests(tok, 20261201)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"official sample not available offline: {type(e).__name__}: {e}")
    finally:
        sys.path.remove(os.path.abspath(client))
    for r in reqs:
        ref = tok(r["prompt"], truncation=True, max_length=262145, add_special_tokens=True)["input_ids"]
        assert fe_tok.fast_tokenize(tok, r["prompt"], {"truncation": True, "max_length": 262145,
                                                       "add_special_tokens": True}) == ref, r["id"]
