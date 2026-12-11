# Official metric semantics: what the organizers' public client measures

Source: `third_party/official_challenge/2627/client/bench.py` and `client/sample_workloads.py`, vendored unmodified
from https://github.com/AISystemChallenge/2627 @ `ef2c45b` (sha256 in `third_party/official_challenge/2627.SHA256SUMS`,
re-checked against upstream 2026-12-12: unchanged). Libraries pinned by `client/requirements.txt`: `aiohttp==3.14.5`
(line 1), `transformers==5.20.2` (line 2), `rouge-score==0.1.2` (line 5). Line numbers below are of those files.

Scope and caveat. The README calls `bench.py` a **클라이언트 예제 (example client)**. Everything here is what that
public example does; that the organizers' evaluator runs the same code (same constants, same library versions) is
**not published**. The independent reimplementation is `benchmarks/evaluation/official_like/`; the "Evidence" lines
name the test in `tests/evaluation/test_official_parity.py` (unless another file is named) that runs the unmodified
client against it. `VERIFIED` = shown by running the unmodified client; `READ` = from the source only.

Notation: `sent`, `first_token`, `done` are `time.perf_counter()` values of the client process (one monotonic clock);
only differences are used.

## 1. Request shape and parameters

```
bench.py:47  payload = {"model": model, "prompt": req["prompt"], "max_tokens": req["max_tokens"],
bench.py:48             "temperature": 0.0, "stream": True}
bench.py:52  async with session.post(f"{base_url}/v1/completions", json=payload) as resp:
bench.py:154 ap.add_argument("--model", default="submission")
```

- Exactly five JSON fields; `temperature` is the float `0.0`; `stream` is `true`. No `stream_options`, no
  `ignore_eos`, no `n`, no `top_p`, no `logprobs`, no auth header. Body sent by aiohttp `json=` (`Content-Type:
  application/json`). VERIFIED: `test_live_request_shape`.
- The prompt is already chat-templated by the client (`sample_workloads.py:52`, `enable_thinking=False`).
- `max_tokens`: 1200 for `en_sum`, 128 for the short kinds (`bench.py:23-24`, passed by `sample_workloads.py:127, 136, 140`).
- Before any completion, one `GET /v1/models` with `raise_for_status()` (`bench.py:76-78`). Its failure aborts the
  whole run before any file is written. VERIFIED: `test_a_models_endpoint_failure_aborts_the_run`.
- Session: `aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=aiohttp.TCPConnector(limit=0))`
  (`bench.py:74-75`): no connection limit, connections pooled and reused.
- No retry: one POST per request, also after an error. VERIFIED: `test_live_request_shape`.
- Arrivals (`bench.py:35-39, 81-85`): `offset` = cumulative `expovariate(RATE_RPS)` from a seeded RNG
  (`RATE_RPS = 0.1`, `SEED = 20261201`, `bench.py:19-21`); the sender sleeps until `start + offset` and starts one
  task per request; all tasks share one event loop. Ids: `kind/ref/n`, `ref` = book id (`bench.py:40`).

## 2. SSE parsing

```
bench.py:55  async for line in resp.content:
bench.py:56      data = line.decode().strip()
bench.py:57      if data.startswith(":"):
bench.py:58          continue
bench.py:59      data = data.removeprefix("data:").strip()
bench.py:60      if not data or data == "[DONE]":
bench.py:61          continue
bench.py:62      choices = json.loads(data).get("choices") or []
bench.py:63      text = (choices[0].get("text") or "") if choices else ""
```

Rule (restated in `official_like/sse.py`):
- The body is read LINE by line (aiohttp `StreamReader.readline`): a line exists for the client only when its `\n`
  has arrived; a final remainder without `\n` is read at the end of the body. CRLF is stripped. A line longer than
  524,288 bytes (`2 * read_bufsize`, aiohttp 3.14.5 default 2**18) raises `LineTooLong` = request error.
- `:`-comments are skipped; ONE `data:` prefix is removed (with or without a blank after it); empty lines and
  `[DONE]` are skipped. Reading does NOT stop at `[DONE]`: the stream ends when the HTTP body ends; text after
  `[DONE]` is still read.
- Any other SSE field (`event:`, `id:`, `retry:`) is not skipped: it fails `json.loads` = request error.
- Only `choices[0]` is read, whatever its `index`; `usage` is never read; a chat-style `delta` has no `text`.
- JSON that is not an object (`null`, a list) raises `AttributeError` = request error; later text is lost.
- A text that is not a string but truthy (e.g. a number) is appended and makes `"".join` at `bench.py:70` fail
  OUTSIDE the try block: the whole run aborts (READ; not exercised).

VERIFIED: `test_live_stream_reading` (cases `comments_crlf`, `event_field`, `not_an_object`, `after_done`,
`second_choice`, `tail_without_newline`, `split_event`, `long_line`), `test_sse_lines_and_timed_pieces`.

## 3. First-text detection and the TTFT timestamp

```
bench.py:50  req["sent"] = time.perf_counter()
bench.py:64  if text and req["first_token"] is None:
bench.py:65      req["first_token"] = time.perf_counter()
bench.py:113 "ttft_ms": None if r["first_token"] is None else round(1000 * (r["first_token"] - r["sent"]), 1),
bench.py:185 "ttft_s": None if r["first_token"] is None else round(r["first_token"] - r["sent"], 4),
```

- `sent` is stamped when the request's task starts running, just before the POST: connection setup, upload and
  server queueing are inside TTFT; the wait for the arrival offset and the event-loop delay before the task starts
  are not.
- The first text is the first line whose `choices[0].text` is a non-empty string (a single blank or `"\n"` counts).
  Role-only, empty-text, null-text, finish-reason-only, usage-only, comment and `[DONE]` lines do not stop the clock.
- The stamp is the client's processing time of that line: after the bytes that complete the line arrived, plus any
  delay of the shared event loop (all streams are parsed on it).
- TTFT = `first_token - sent`; None when no non-empty text arrived (empty answer, or an error before any text).
  A failed request that had text keeps its TTFT.

VERIFIED: `test_live_first_text_is_not_the_first_event`, `test_live_timestamps_follow_the_servers_send_times`
(client stamps within 0.20 s of the server's send of the same event, events 0.30 s apart).

## 4. Completion timestamp (E2E)

```
bench.py:67  except Exception as e:
bench.py:68      req["error"] = f"{type(e).__name__}: {e}"[:200]
bench.py:69  req["done"] = time.perf_counter()
bench.py:114 "e2e_ms": round(1000 * (r["done"] - r["sent"]), 1),
```

`done` is stamped after the response body has ENDED (or after the exception), not at the last text and not at
`[DONE]`: a usage event, a pause before `[DONE]` or a connection held open after `[DONE]` are all inside it. Failed
requests get a `done` too. VERIFIED: `test_live_tpot_numerator_is_the_stream_end` (`usage_last`,
`linger_after_done`), `test_live_timestamps_follow_the_servers_send_times`.

## 5. TPOT: formula and denominator

```
bench.py:108 tpot = ((r["done"] - r["first_token"]) / (r["output_tokens"] - 1)
bench.py:109         if r["error"] is None and r["first_token"] is not None and r["output_tokens"] > 1 else None)
bench.py:115 "tpot_ms": None if tpot is None else round(1000 * tpot, 1),
```

- TPOT = (end of body - first text) / (output tokens - 1). The numerator runs to the end of the body (section 4),
  the denominator is the client's re-tokenized count (section 6), NOT the number of chunks: tokens that arrive
  together in one chunk still divide the time, and a short answer whose tokens arrive in one chunk has a TPOT equal to
  the time from that chunk to the end of the body divided by n - 1 (observed 0.3-0.7 ms/token on the reference).
- Undefined (None) for an error, no first text, or <= 1 output token (no division by zero, no 0/0).
- 0.0 is a legal value (`done == first_token` at the clock's resolution); it is reported as `0.0`.
- Not reported in `requests.jsonl` (only `tasks.json` / `tasks.log`).

VERIFIED: `test_live_tpot_numerator_is_the_stream_end`, `test_golden_fixture_shows_the_documented_edge_cases`
(2 tokens: denominator 1; 4 tokens: 3; done == first text: 0.0).

## 6. Output-token count

```
bench.py:167 for r in reqs:
bench.py:168     r["output_tokens"] = len(tokenizer.encode(r["output"], add_special_tokens=False))
bench.py:70  req["output"] = "".join(chunks)
```

The concatenated output text is re-tokenized with the model's tokenizer (`AutoTokenizer.from_pretrained(--tokenizer)`,
`bench.py:161`) without special tokens. The server's `usage` and the number of generated tokens are never used
(README "측정 원칙" says the same). The count can differ from the generated tokens: two generated `"\n"` tokens come
back as one token (`"\n\n"`). Failed requests are counted too (their partial text). VERIFIED:
`test_real_tokenizer_count_is_a_retokenization_of_the_text` (needs the model's tokenizer; runs where it is present),
`test_live_tpot_numerator_is_the_stream_end` (usage event with 999 tokens ignored).

## 7. Accuracy: ROUGE-Lsum F1

```
bench.py:169 r["score"] = None if r["error"] else score(r["kind"], r["output"], r["gold"])
sample_workloads.py:147 scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=False)
sample_workloads.py:148 if isinstance(gold, list):
sample_workloads.py:149     ret = max(scorer.score(ref, output)["rougeLsum"].fmeasure for ref in gold)
sample_workloads.py:151     ret = scorer.score(gold, output)["rougeLsum"].fmeasure
```

- Library `rouge-score==0.1.2`, type `rougeLsum`, F-measure, gold = target, output = prediction. `kind` is unused.
- Tokenizer (library default): lower-case, every run of characters outside `[a-z0-9]` is a separator; no stemming
  (`use_stemmer=False`), no stop words. Text in another script (Korean, accented letters) has no tokens.
- Sentence split: `split_summaries=False` (default), so a "sentence" is a non-empty LINE (`text.split("\n")`); no
  nltk. Summary-level union LCS over the output lines, each token counted at most as often as it occurs on both sides.
- Degenerate cases (no line or no token on either side) return the INTEGER 0 (written as `0` in JSON).
- A list of golds gives the maximum; an empty list raises `ValueError`.
- The rules text says "ROUGE-L F1"; the code and the README workload section use ROUGE-Lsum; the official Q&A of
  2026-12-10 confirmed ROUGE-Lsum F1 (`docs/competition_rules.md`, Q&A item 8).

VERIFIED: `test_rouge_hand_cases`, `test_rouge_matches_the_official_scorer_on_seeded_texts` (1,500 seeded pairs,
value and type equal), `test_rouge_scorer_settings_of_the_client`.

## 8. Mean and per-request accuracy as the client reports them

```
bench.py:94  scores = [r["score"] for r in reqs if r["score"] is not None]
bench.py:101 "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
bench.py:116 "accuracy": None if r["score"] is None else round(r["score"], 4),
bench.py:183 "score": None if r["score"] is None else round(r["score"], 4),
```

The client reports per-request scores (4 decimals) and their plain mean over the requests WITHOUT error (failed
requests are left out, not counted as 0). It does NOT compare with any baseline: the 95% mean and 60% per-request
rules are not in the public client (section 12). VERIFIED: `test_live_aggregates_with_failed_requests`,
`test_golden_fixture_shows_the_documented_edge_cases`.

## 9. Error handling

```
bench.py:53  if resp.status != 200:
bench.py:54      raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
bench.py:67  except Exception as e:
bench.py:68      req["error"] = f"{type(e).__name__}: {e}"[:200]
bench.py:92  ok = [r for r in reqs if r["error"] is None]
bench.py:97  "num_errors": len(reqs) - len(ok),
```

An error is ANY exception while sending or reading one request: HTTP status other than 200, a connection closed or
reset before a chunked body ended (`ClientPayloadError`), a total timeout (`TimeoutError: `), a parse failure of
section 2, an over-long line. The text received before it is kept; the request has no score and no TPOT but keeps
TTFT and E2E; it stays in `num_requests` and in the duration (section 11) and leaves the throughput numerators.
NOT errors for the client: an in-band error object in the stream (`data: {"error": ...}`, no `choices`: read as
empty text), a body cut without length framing (`Connection: close` without chunked encoding: indistinguishable from a
normal end), an empty answer. VERIFIED: `test_live_what_counts_as_an_error`, `test_live_stream_reading`
(`http_500`, `disconnect`, `disconnect_reset`, `disconnect_unframed`, `inband_error`).
Rules text: "오류 0건: HTTP 오류, 연결 끊김, Timeout, OOM 등" (README). How the organizers detect an OOM or other
server-side failure that the client does not see as an exception is UNKNOWN.

## 10. Timeouts

`aiohttp.ClientTimeout(total=3600)` (`bench.py:74`): 3600 s per request for the whole operation (connect, upload,
headers, body); `connect`, `sock_read`, `sock_connect` are None (no other timeout). Expiry = request error
`"TimeoutError: "`, partial text kept. VERIFIED (total shortened to 0.5 s by substituting the constructor's argument;
the path is the client's own): `test_live_timeout`. The organizers' value in the private run: UNKNOWN.

## 11. Makespan and QPS

```
bench.py:81  start = time.perf_counter()
bench.py:93  duration = max(r["done"] for r in reqs) - start
bench.py:99  "req_throughput": round(len(ok) / duration, 4),
bench.py:100 "output_tok_throughput": round(sum(r["output_tokens"] for r in ok) / duration, 1),
```

- `start` is taken after `GET /v1/models`, BEFORE the first arrival offset is waited for (the sample's first offset
  is part of the duration).
- duration = last `done` over ALL requests, failed ones included, minus `start` (a failed request that ends last sets
  it). `req_throughput` = requests without error / duration (rounded to 4 decimals): the client's QPS. With a Poisson
  arrival process the QPS is bounded by the arrival rate (public sample: 60 / 554 s = 0.108).
- `summary.json` holds the same aggregate under `stages.sample` and `overall` (`bench.py:171-173`); the same
  `req_throughput` is in `tasks.json` and the `tasks.log` header.
- Which number the organizers rank by is not stated beyond "QPS"; the e-mailed result of v1.3.5 was "0.045 req/s".

VERIFIED: `test_live_aggregates_with_failed_requests`, `test_live_timeout`, golden fixture (`duration_s` 3700.0 set by
a failed request).

## 12. What the rules describe and the public client does NOT implement

The client measures one run and stops. It loads no reference, computes no ratio and prints no verdict. Everything
below is UNPUBLISHED as procedure; `official_like/validity.py` implements one reading of it, labelled ASSUMPTION
(A1-A12 in its docstring):

| Rule (README "평가 기준" / official Q&A 2026-12-10) | Public client | Our assumption (validity.py) |
|---|---|---|
| SLO = 10x the single-run value, TTFT and TPOT each, "이하" | not computed | per request, inclusive, against the same request's reference (A1) |
| Reference = organizers' uncapped Baseline, each request alone and COLD (Q&A) | not measured | a run of the same requests in the official output format; its values are not published |
| Compare rounded (0.1 ms) or raw values | n/a | reported values (A2); `sensitivity.rounding_exposure` lists the passes that depend on it |
| TPOT undefined on one side (<= 1 token) | n/a | candidate undefined: not applicable (A4); reference undefined: UNDETERMINED (A5) |
| Mean accuracy >= 95% of "the workload's measured Baseline" | mean of own scores only | ratio of means, the reading the text implies (A8); mean of ratios reported separately |
| Each request >= 60% of "that Query's Baseline" | not computed | score >= 0.6 x reference score, inclusive; reference 0 cannot be undercut (A7) |
| Zero errors | counts errors | any error invalidates (A3) |
| Rank by QPS among valid teams | `req_throughput` | valid QPS = raw QPS if VALID else 0 (A11) |
| SLO attainment threshold (share of requests) | n/a | 100% (any failing request = INVALID) |
| Private scenario (books, rates, request mix, `RATE_RPS`, `MAX_TOKENS`) | sample constants only | UNKNOWN; v1.3.5's official 0.045 req/s is 42% of the sample's arrival bound, so it is not the sample |

## 13. 0- and 1-token outputs; empty, role-only and usage-only chunks

| Case | TTFT | TPOT | tokens | score | error |
|---|---|---|---|---|---|
| 0 tokens, empty text (only role / empty / null / finish / usage chunks) | None | None | 0 | integer 0 (degenerate ROUGE) | None: NOT an error |
| 1 token | defined | None, however long the stream stays open | 1 | scored | None |
| 2 tokens | defined | (done - first text) / 1 | 2 | scored | None |
| n tokens in ONE chunk | at that chunk | (end of body - that chunk) / (n - 1) | n | scored | None |
| role-only first chunk | starts at the first chunk with text | normal | | | |
| usage-only last chunk | | its wait is inside the numerator; its counts are ignored | client's own count | | |

With the real tokenizer any non-empty text has at least one token, so 0 tokens means an empty answer. VERIFIED:
`test_live_stream_reading` (`empty`, `one_token`, `two_tokens`, `coalesced_event`, `coalesced_write`, `role_first`,
`usage_last`, `blank_first`), `test_live_empty_answer_is_not_an_error`.

## 14. Reported precision (what a results directory can and cannot tell)

| File | Field | Precision |
|---|---|---|
| `tasks.json` | `ttft_ms`, `e2e_ms`, `tpot_ms` | 0.1 ms (`round(..., 1)`, `bench.py:113-115`) |
| `requests.jsonl` | `ttft_s`, `e2e_s` | 0.1 ms (`round(..., 4)`, `bench.py:185-186`); no TPOT |
| `tasks.json` / `requests.jsonl` | `accuracy` / `score` | 4 decimals |
| `tasks.log` | TTFT s, E2E s | the ROUNDED ms / 1000, 2 decimals; TPOT ms 1 decimal; accuracy 3 decimals |
| `summary.json` | `duration_s` 2 decimals, `req_throughput` 4, `output_tok_throughput` 1, `accuracy` 4 | |

A short answer's TPOT near 0.3-0.7 ms is therefore known to +-0.05 ms (+-7-17%), which moves a 10x limit by the same
share. `official_like/rundir.py` checks a directory for consistency within this rounding.

## 15. Reproduction

`official_like.client_metrics` reproduces `summary.json`, `tasks.json`, `tasks.log`, `requests.jsonl` and the stdout
table byte for byte from raw records (sent, first text, done, output text, error; tokens and scores recomputed):
`test_golden_fixture_official_client_and_evaluator_agree` (fixture `tests/evaluation/fixtures/official_parity_golden.json`,
written by the unmodified client), `test_seeded_records_give_identical_numbers` (40 seeded record sets),
`test_live_files_are_reproduced_from_the_clients_own_timestamps`.
