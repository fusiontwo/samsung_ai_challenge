"""Fuzz FE-TOK exactness (src/hermes/engine/fe_tok.py): random texts over many Unicode categories (combining marks,
Hangul jamo, numerals, special tokens, every whitespace kind), split+batch ids vs one encode. Not collected by pytest.
Usage: python tests/fuzz/fe_tok_fuzz.py SEED SECONDS   (2026-12-09: seeds 1, 2 x 240 s: 8,081 texts, 24,243 checks, 0 mismatches)"""
import os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import tokenizers
from hermes.engine import fe_tok
import os
bt = tokenizers.Tokenizer.from_file(os.path.join(os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen3.5-9B")), "tokenizer.json"))
assert fe_tok.supported(bt)[0]
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
pools = [
    [chr(c) for c in range(0x20, 0x7f)],                       # ASCII
    ["\n", "\r", "\t", "\x0b", "\x0c", "\x85", " ", " ", " ", "　", "​", "\x1c", " "],
    [chr(c) for c in range(0x300, 0x370)],                     # combining marks
    [chr(c) for c in range(0xc0, 0x250)],                      # Latin ext
    [chr(c) for c in range(0x391, 0x3ff)] + [chr(c) for c in range(0x400, 0x4ff)],
    [chr(c) for c in range(0x4e00, 0x4e80)] + [chr(c) for c in range(0xac00, 0xac80)] + [chr(c) for c in range(0x3040, 0x30ff)],
    [chr(c) for c in range(0x1100, 0x1200)],                   # Hangul jamo (NFC composition!)
    [chr(c) for c in range(0x2160, 0x2189)] + ["²", "³", "¼", "٣", "５"],   # numerals
    ["🙂", "👍🏽", "🇰🇷", "‍", "️", "\U0001F600"],
    ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<tool_call>", "<", "|", ">"],
    ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL", "’s"],
    ["\n    ", "\n\t", "\n\n", "\n \n", "\r\n", "\n\"", "\n“", "\n(", "\n-", "\n—", "\n*", "\n'", "\nA", "\n1"],
]
t0 = time.time(); n = bad = fast = 0
while time.time() - t0 < float(sys.argv[2]) if len(sys.argv) > 2 else 120:
    w = [rng.random() for _ in pools]
    text = "".join(rng.choice(rng.choices(pools, weights=w)[0]) for _ in range(rng.randint(5000, 40000)))
    ref = bt.encode(text, add_special_tokens=True).ids
    for k in (2, 7, 16):
        got = fe_tok.encode_ids(bt, text, k)
        if got is None:
            continue
        fast += 1
        if got != ref:
            bad += 1
            # locate the first differing split
            print("MISMATCH k", k, "len", len(text), repr(text[:80]))
            break
    n += 1
print(f"fuzz texts {n}, fast-path checks {fast}, mismatches {bad}")
