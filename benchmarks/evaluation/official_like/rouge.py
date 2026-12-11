"""ROUGE-Lsum F1 as the official client scores an answer, in pure Python.

The official client scores with (third_party/official_challenge/2627/client/sample_workloads.py:145-152)

    scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=False)
    scorer.score(gold, output)["rougeLsum"].fmeasure        # max over the golds when gold is a list

with `rouge-score==0.1.2` (client/requirements.txt). This module does not import that library; the rule it
implements, read from the library's source:

tokenizer   text.lower(); every run of characters outside [a-z0-9] is a separator; tokens are the remaining runs of
            [a-z0-9]. No stemming (use_stemmer=False), no stop words. Text in any other script has NO tokens.
sentences   split_summaries is False, so a "sentence" is a LINE: text.split("\n") without the empty strings. A
            line of blanks stays, as a sentence without tokens.
hits        summary-level LCS (ROUGE paper 3.2, as in ROUGE-1.5.5): for every gold line, the union over the
            output lines of ONE longest common subsequence each (the one the library's backtracking picks), each
            gold token of that union counted at most as often as the token occurs on both sides.
score       precision = hits / output tokens, recall = hits / gold tokens, F1 = 2PR / (P + R), 0.0 when P + R = 0.
degenerate  no line or no token on either side: precision = recall = F1 = the INTEGER 0 (the library returns
            Score(0, 0, 0) there). The type is kept: the client writes it to JSON as `0`, not `0.0`.

Equality with the library (value and type) is tested in tests/evaluation/test_official_parity.py.
"""
from __future__ import annotations

import collections
import re
from typing import NamedTuple, Sequence, Union

Number = Union[int, float]
Gold = Union[str, Sequence[str]]

_TOKEN = re.compile(r"[a-z0-9]+")


class RougeScore(NamedTuple):
    precision: Number
    recall: Number
    fmeasure: Number


def tokenize(text: str) -> list[str]:
    """Lower-case runs of [a-z0-9]. `str.lower()` runs first, so a character whose lower-case form contains ASCII
    letters (the Kelvin sign, a dotted capital I) contributes them."""
    return _TOKEN.findall(text.lower())


def lines(text: str) -> list[str]:
    """The library's "sentences" without split_summaries: the non-empty lines."""
    return [x for x in text.split("\n") if len(x)]


def _lcs_table(ref: Sequence[str], can: Sequence[str]) -> list[list[int]]:
    table = [[0] * (len(can) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        row, above = table[i], table[i - 1]
        for j in range(1, len(can) + 1):
            row[j] = above[j - 1] + 1 if ref[i - 1] == can[j - 1] else max(above[j], row[j - 1])
    return table


def _lcs_ref_indices(ref: Sequence[str], can: Sequence[str]) -> list[int]:
    """Indices into `ref` of one longest common subsequence: on a tie the walk moves up (drops a ref token) unless
    the cell to the left is strictly larger. The choice matters: the union over the output lines depends on it."""
    table = _lcs_table(ref, can)
    i, j, picked = len(ref), len(can), []
    while i > 0 and j > 0:
        if ref[i - 1] == can[j - 1]:
            picked.append(i - 1)
            i, j = i - 1, j - 1
        elif table[i][j - 1] > table[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return picked


def summary_level_lcs(gold_lines: Sequence[Sequence[str]], output_lines: Sequence[Sequence[str]]) -> RougeScore:
    """ROUGE-Lsum of tokenized lines."""
    if not gold_lines or not output_lines:
        return RougeScore(0, 0, 0)
    m = sum(len(s) for s in gold_lines)
    n = sum(len(s) for s in output_lines)
    if not n or not m:
        return RougeScore(0, 0, 0)
    left_gold: collections.Counter[str] = collections.Counter()
    left_out: collections.Counter[str] = collections.Counter()
    for s in gold_lines:
        left_gold.update(s)
    for s in output_lines:
        left_out.update(s)
    hits = 0
    for g in gold_lines:
        union: set[int] = set()
        for o in output_lines:
            union.update(_lcs_ref_indices(g, o))
        for idx in sorted(union):
            tok = g[idx]
            if left_out[tok] > 0 and left_gold[tok] > 0:
                hits += 1
                left_out[tok] -= 1
                left_gold[tok] -= 1
    recall = hits / m
    precision = hits / n
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return RougeScore(precision, recall, f1)


def rouge_lsum(gold: str, output: str) -> RougeScore:
    """ROUGE-Lsum between one gold text and the output (gold = the library's `target`)."""
    return summary_level_lcs([tokenize(s) for s in lines(gold)], [tokenize(s) for s in lines(output)])


def score(kind: str, output: str, gold: Gold) -> Number:
    """The official `score(kind, output, gold)`: ROUGE-Lsum F1; a list of golds gives the maximum (an empty list
    raises ValueError, as the official function does). `kind` is not used by the official function either."""
    del kind
    if isinstance(gold, list):
        return max(rouge_lsum(g, output).fmeasure for g in gold)
    return rouge_lsum(gold, output).fmeasure  # type: ignore[arg-type]
