"""Differential tests: the organizers' UNMODIFIED client against benchmarks/evaluation/official_like.

Three layers (docs/evaluation/official_metric_semantics.md names the test behind every rule):

1. arithmetic, exact    the same raw observations go through the client's own code and through the independent
                        evaluator; every reported number and every output file must be identical, byte for byte.
                        Deterministic: golden fixture, seeded random records, and the raw timestamps the client
                        itself took in the live run.
2. stream reading       the client is pointed at a scripted SSE server (loopback, CPU); what it reports as output,
                        token count, error and first-text event must equal what the evaluator derives from the bytes
                        the server sent.
3. wall clock, bounded  the client's timestamps must follow the server's send times of the SAME events within
                        parity_scenarios.TOL (0.20 s), with scripted gaps of G (0.30 s) around the events that matter.

CPU only, no network beyond 127.0.0.1, no model files (one optional test uses the model's tokenizer if present).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import random
from pathlib import Path

import pytest

import official_driver as od
from official_driver import bench, sample_workloads
from parity_scenarios import G, SCENARIOS, TIMEOUT_SCENARIOS, TIMEOUT_TOTAL, TOL, Scenario

from benchmarks.evaluation.official_like import client_metrics as cm
from benchmarks.evaluation.official_like import records as rec
from benchmarks.evaluation.official_like import rouge, sse
from benchmarks.evaluation.official_like.fake_server import ScriptedServer

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "benchmarks/evaluation/official_like"
GOLDEN = Path(__file__).parent / "fixtures/official_parity_golden.json"
TOKENIZER = od.WordTokenizer()


# ---------------------------------------------------------------------------------------------------------------
# what is compared
# ---------------------------------------------------------------------------------------------------------------
def evaluator_files(reqs, start, seed, base_url, tokenizer=TOKENIZER) -> dict[str, str]:
    """The four output files, produced by the independent evaluator from the RAW observations only (sent, first
    text, done, output text, error): token counts and scores are recomputed, nothing is taken from the client."""
    records = rec.finalize([rec.from_official_request(r) for r in reqs], tokenizer)
    return {"summary.json": cm.render_summary_json(records, start, seed, base_url),
            "requests.jsonl": cm.render_requests_jsonl(records),
            "tasks.log": cm.render_tasks_log(records, start),
            "tasks.json": cm.render_tasks_json(records, start, seed)}


def assert_same_files(official: dict[str, str], mine: dict[str, str]) -> None:
    for name in od.OUTPUT_FILES:
        assert mine[name] == official[name], f"{name} differs"


# ---------------------------------------------------------------------------------------------------------------
# preconditions of the proof
# ---------------------------------------------------------------------------------------------------------------
def test_the_client_under_test_is_the_pinned_unmodified_one():
    sums = dict(reversed(line.split(maxsplit=1)) for line in
                (ROOT / "third_party/official_challenge/2627.SHA256SUMS").read_text().splitlines())
    for module, name in ((bench, "2627/client/bench.py"), (sample_workloads, "2627/client/sample_workloads.py")):
        path = Path(module.__file__).resolve()
        assert path == ROOT / "third_party/official_challenge" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[name]


def test_evaluator_is_independent_of_the_client_and_its_libraries():
    """No module of the evaluator imports the official client, its scoring library or its HTTP library."""
    banned = {"bench", "sample_workloads", "rouge_score", "aiohttp", "transformers", "nltk"}
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            allowed = path.name == "__main__.py" and names == ["transformers"]      # `check --tokenizer` only
            assert allowed or not {n.split(".")[0] for n in names} & banned, f"{path.name} imports {names}"


# ---------------------------------------------------------------------------------------------------------------
# 1a. ROUGE-Lsum F1
# ---------------------------------------------------------------------------------------------------------------
ROUGE_CASES = [
    ("The answer is Emma", "The answer is Emma", 1.0),
    ("The answer is Emma", "the ANSWER is: emma!!", 1.0),                    # case and punctuation do not count
    ("The answer is Emma", "Emma", 0.4),                                      # P 1, R 1/4
    ("The answer is Emma", "The answer is Harriet", 0.75),
    ("B. He walked home.", "B", 0.4),                                         # letter only: 1 of 4 gold tokens
    ("walked", "walking", 0.0),                                               # no stemming
    ("The answer is Emma", "", 0),                                            # empty output: the integer 0
    ("The answer is Emma", "책 책 책", 0),                                     # no [a-z0-9] token: the integer 0
    ("a b\nc d", "a b c d", 1.0),                                             # gold lines, one output line
    ("a b c d", "c d\na b", 1.0),                                             # union LCS over the output lines
    ("a b c d", "c d a b", 0.5),                                              # one line: plain LCS of length 2
]


@pytest.mark.parametrize("gold,output,expected", ROUGE_CASES)
def test_rouge_hand_cases(gold, output, expected):
    official, mine = sample_workloads.score("en_sum", output, gold), rouge.score("en_sum", output, gold)
    assert mine == official and type(mine) is type(official)
    assert official == pytest.approx(expected) and isinstance(official, type(expected))


def test_rouge_matches_the_official_scorer_on_seeded_texts():
    vocab = ["the", "The", "answer", "is", "Emma", "emma.", "B.", "b", "42", "4-2", "naïve", "İstanbul", "K", "책",
             "said,", "\"Yes\"", "x", "y", "z", "walked", "home", "A", "a", "a", "of", "and", "", "  ", "\t", "—",
             "don't", "U.S.A."]
    seps = [" ", " ", " ", "\n", "\n\n", " \n ", ". ", "\r\n"]
    rng = random.Random(20261212)

    def text(n):
        return "".join(rng.choice(vocab) + rng.choice(seps) for _ in range(n))
    zeros = 0
    for _ in range(1500):
        gold, output = text(rng.choice([0, 1, 2, 5, 12, 40])), text(rng.choice([0, 1, 2, 5, 12, 40]))
        if rng.random() < 0.15:
            output = gold
        if rng.random() < 0.10:
            gold = [gold, text(7), output[: len(output) // 2]]
        official, mine = sample_workloads.score("k", output, gold), rouge.score("k", output, gold)
        assert mine == official and type(mine) is type(official), (gold, output)
        zeros += isinstance(official, int)
    assert zeros > 100                                   # the integer-zero path is exercised


def test_rouge_scorer_settings_of_the_client():
    src = inspect.getsource(sample_workloads.score)
    assert 'RougeScorer(["rougeLsum"], use_stemmer=False)' in src and "split_summaries" not in src
    with pytest.raises(ValueError):
        sample_workloads.score("k", "x", [])
    with pytest.raises(ValueError):
        rouge.score("k", "x", [])


# ---------------------------------------------------------------------------------------------------------------
# 1b. arithmetic on seeded random records: the client's functions against the evaluator's
# ---------------------------------------------------------------------------------------------------------------
def random_observations(rng: random.Random, n: int) -> tuple[list[dict], float]:
    """Request dicts as they are after `bench.run`, with awkward values on purpose."""
    start = rng.choice([0.0, 1234.5678, 987654.321012])
    reqs = []
    for seq in range(n):
        sent = start + rng.uniform(0, 600)
        shape = rng.choice(["ok", "ok", "ok", "one", "zero", "error_early", "error_late", "instant"])
        words = {"ok": rng.randrange(2, 60), "one": 1, "zero": 0, "error_early": 0, "error_late": rng.randrange(0, 9),
                 "instant": rng.randrange(2, 6)}[shape]
        output = " ".join(rng.choice(["The", "answer", "is", "Emma", "B.", "walked", "home", "책"]) for _ in range(words))
        first = None if (shape in ("zero", "error_early") or not output) else sent + rng.choice(
            [rng.uniform(0.0001, 40), 0.00015, 0.12345, 21.00005])
        done = (first if first is not None else sent) + (0.0 if shape == "instant" else rng.choice(
            [rng.uniform(0, 30), 0.00025, 1.23455, 0.0]))
        r = od.make_request(seq, f"k{seq % 3}/{seq // 3}/{seq % 2}", f"p{seq}", kind=f"k{seq % 3}", ref=seq // 3,
                            gold=rng.choice(["The answer is Emma", ["B. walked home", "Emma is home"], "", "책"]),
                            input_tokens=rng.randrange(1, 262144), offset=sent - start)
        r.update(sent=sent, first_token=first, done=done, output=output,
                 error=rng.choice(["RuntimeError: HTTP 500: x", "TimeoutError: "]) if shape.startswith("error") else None)
        reqs.append(r)
    return reqs, start


def official_post_processing(reqs: list[dict]) -> None:
    """Lines 167-169 of bench.main(), which are not a function of their own."""
    for r in reqs:
        r["output_tokens"] = len(TOKENIZER.encode(r["output"], add_special_tokens=False))
        r["score"] = None if r["error"] else bench.score(r["kind"], r["output"], r["gold"])


def test_post_processing_lines_quoted_above_are_the_clients():
    src = inspect.getsource(bench.main)
    assert 'r["output_tokens"] = len(tokenizer.encode(r["output"], add_special_tokens=False))' in src
    assert 'r["score"] = None if r["error"] else score(r["kind"], r["output"], r["gold"])' in src


@pytest.mark.parametrize("seed", range(40))
def test_seeded_records_give_identical_numbers(seed, tmp_path):
    rng = random.Random(seed)
    reqs, start = random_observations(rng, rng.randrange(1, 30))
    rng.shuffle(reqs)                                   # task_records sorts by seq; summaries keep list order
    records = rec.finalize([rec.from_official_request(r) for r in reqs], TOKENIZER)
    official_post_processing(reqs)
    assert [(r.output_tokens, r.score, type(r.score)) for r in records] == \
        [(r["output_tokens"], r["score"], type(r["score"])) for r in reqs]
    if max(r["done"] for r in reqs) == start:
        with pytest.raises(ZeroDivisionError):
            bench.summarize(reqs, start)
        with pytest.raises(ZeroDivisionError):
            cm.stage_summary(records, start)
        return
    summary = bench.summarize(reqs, start)
    assert cm.stage_summary(records, start) == summary
    assert cm.task_records(records) == bench.task_records(reqs)
    assert json.dumps(cm.task_records(records)) == json.dumps(bench.task_records(reqs))    # 0 vs 0.0 as well
    bench.write_task_log(tmp_path / "tasks.log", reqs, summary)
    bench.write_task_json(tmp_path / "tasks.json", seed, reqs, summary)
    assert cm.render_tasks_log(records, start) == (tmp_path / "tasks.log").read_text()
    assert cm.render_tasks_json(records, start, seed) == (tmp_path / "tasks.json").read_text()


def test_empty_run_fails_in_both():
    with pytest.raises(ValueError):
        bench.summarize([], 0.0)
    with pytest.raises(ValueError):
        cm.stage_summary([], 0.0)


# ---------------------------------------------------------------------------------------------------------------
# 1c. golden fixture: fixed observations through the unmodified bench.main()
# ---------------------------------------------------------------------------------------------------------------
def golden_inputs() -> dict:
    """Hand-made observations: rounding boundaries, 0 / 1 / 2 tokens, failures with and without text, integer and
    float zero scores, a list of golds, non-ASCII text, a failed request that ends last."""
    def r(seq, rid, kind, gold, sent, first, done, output, error=None, in_tok=100_000):
        return {"request": {"seq": seq, "id": rid, "kind": kind, "ref": int(rid.split("/")[1]), "gold": gold,
                            "input_tokens": in_tok, "max_tokens": 1200 if kind == "en_sum" else 128},
                "observation": {"sent": sent, "first_token": first, "done": done, "output": output, "error": error}}
    s = 86400.125                                        # a perf_counter value of a host that is up for a day
    summary = ("Emma Woodhouse, handsome, clever and rich, lives at Hartfield.\nShe decides to find a wife "
               "for Mr. Elton.\nMr. Knightley disagrees with her plans.")
    rows = [
        r(0, "en_sum/5/0", "en_sum", ["Emma Woodhouse lives at Hartfield with her father.\nShe plans a match for "
                                      "Mr. Elton and Mr. Knightley objects.", "A novel about matchmaking."],
          s + 3.2, s + 24.730049, s + 40.512345, summary, in_tok=144_717),
        r(1, "en_sum_next/5/0", "en_sum_next", "B. He walked home in the rain.", s + 9.0, s + 9.4126, s + 9.55005,
          "B. He walked home in the rain."),
        r(2, "en_sum_next/5/1", "en_sum_next", "C. She said nothing at all.", s + 12.0, s + 12.31, s + 12.4, "C"),
        r(3, "en_sum_next/5/2", "en_sum_next", "A. It was a fine morning.", s + 15.5, s + 15.80005, s + 15.80005,
          "A. It was"),                                  # done == first text: TPOT 0.0
        r(4, "en_sum_blank/5/0", "en_sum_blank", "The answer is Emma", s + 20.0, s + 20.25, s + 20.2535,
          "The answer is Emma"),                         # 4 tokens, 3.5 ms after the first text
        r(5, "en_sum_blank/5/1", "en_sum_blank", "The answer is Harriet", s + 21.0, s + 21.2, s + 21.20015,
          "Emma Woodhouse"),                             # 2 tokens: TPOT = 0.15 ms / 1
        r(6, "en_sum/14/0", "en_sum", ["책에 대한 요약"], s + 30.0, s + 51.0, s + 70.0, "책에 대한 요약입니다.", in_tok=71_003),
        r(7, "en_sum_next/14/0", "en_sum_next", "D. No one answered.", s + 31.0, None, s + 52.5, ""),
        r(8, "en_sum_next/14/1", "en_sum_next", "D. No one answered.", s + 32.0, None, s + 32.01, "",
          "RuntimeError: HTTP 500: {\"error\": \"boom\"}"),
        r(9, "en_sum_next/14/2", "en_sum_next", "A. The door opened.", s + 33.0, s + 54.0, s + 61.0, "A. The door",
          "ClientPayloadError: Response payload is not completed"),
        r(10, "en_sum_blank/14/0", "en_sum_blank", "The answer is Knightley", s + 40.0, s + 55.00005, s + 55.01,
          "The answer is Elton."),
        r(11, "en_sum_blank/14/1", "en_sum_blank", "The answer is Weston", s + 41.0, s + 60.0, s + 3700.0,
          "The answer", "TimeoutError: "),               # ends last: a failed request sets the duration
    ]
    return {"seed": 20261201, "base_url": "http://127.0.0.1:8000", "start": s,
            "requests": [x["request"] for x in rows],
            "observations": {x["request"]["id"]: x["observation"] for x in rows}}


def golden_reqs(inputs: dict) -> list[dict]:
    return [od.make_request(q["seq"], q["id"], f"prompt {q['id']}", kind=q["kind"], ref=q["ref"], gold=q["gold"],
                            max_tokens=q["max_tokens"], input_tokens=q["input_tokens"]) for q in inputs["requests"]]


def run_golden(tmp_path) -> tuple[dict, od.OfficialRun]:
    inputs = golden_inputs()
    run = od.run_official_main(tmp_path / "golden", golden_reqs(inputs), inputs["base_url"], seed=inputs["seed"],
                               replay={"start": inputs["start"], "observations": inputs["observations"]})
    return inputs, run


def test_golden_fixture_official_client_and_evaluator_agree(tmp_path):
    """Same inputs, same timestamps -> identical metrics: the stored files are what the unmodified client writes
    for the fixture's observations, and what the evaluator writes from the same observations.
    HERMES_REGEN_GOLDEN=1 rewrites the fixture from the client (never from the evaluator)."""
    inputs, run = run_golden(tmp_path)
    if os.environ.get("HERMES_REGEN_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps({
            "about": "Observations of 12 requests and the files the organizers' unmodified client "
                     "(third_party/official_challenge/2627 @ ef2c45b) writes for them. Token counts: "
                     "tests/evaluation/official_driver.WordTokenizer. Regenerate: HERMES_REGEN_GOLDEN=1 pytest "
                     "tests/evaluation/test_official_parity.py -k golden",
            "inputs": inputs, "official_files": run.files, "official_stdout_table": run.stdout.split("\n\n")[1]},
            indent=1, ensure_ascii=False) + "\n")
    golden = json.loads(GOLDEN.read_text())
    assert golden["inputs"] == json.loads(json.dumps(inputs))            # the fixture is for these observations
    assert run.files == golden["official_files"]                         # the client still writes exactly this
    mine = evaluator_files(run.reqs, inputs["start"], inputs["seed"], inputs["base_url"])
    assert_same_files(golden["official_files"], mine)
    records = rec.finalize([rec.from_official_request(r) for r in run.reqs], TOKENIZER)
    assert cm.render_stdout_table(records, inputs["start"]) == golden["official_stdout_table"] + "\n"
    assert golden["official_stdout_table"] + "\n" in run.stdout


def test_golden_fixture_shows_the_documented_edge_cases():
    """The properties of the client that the semantics document states, read off the stored official files."""
    golden = json.loads(GOLDEN.read_text())
    tasks = {t["id"]: t for t in json.loads(golden["official_files"]["tasks.json"])["stages"][0]["requests"]}
    rows = {r["id"]: r for r in map(json.loads, golden["official_files"]["requests.jsonl"].splitlines())}
    summary = json.loads(golden["official_files"]["summary.json"])
    # one token: TTFT yes, TPOT no. Two tokens: denominator 1. Four tokens: denominator 3.
    assert tasks["en_sum_next/5/1"]["output_tokens"] == 1 and tasks["en_sum_next/5/1"]["tpot_ms"] is None
    assert tasks["en_sum_next/5/1"]["ttft_ms"] == 310.0
    assert tasks["en_sum_blank/5/1"]["output_tokens"] == 2 and tasks["en_sum_blank/5/1"]["tpot_ms"] == 0.2  # 0.15 ms
    assert tasks["en_sum_blank/5/0"]["output_tokens"] == 4 and tasks["en_sum_blank/5/0"]["tpot_ms"] == 1.2  # 3.5 / 3
    # done == first text: TPOT is reported as 0.0, a legal value
    assert tasks["en_sum_next/5/2"]["tpot_ms"] == 0.0
    # empty output: no error, no TTFT, no TPOT, 0 tokens, score = integer 0
    empty = tasks["en_sum_next/14/0"]
    assert (empty["error"], empty["ttft_ms"], empty["tpot_ms"], empty["output_tokens"]) == (None, None, None, 0)
    assert rows["en_sum_next/14/0"]["score"] == 0 and '"score": 0,' in golden["official_files"]["requests.jsonl"]
    # non-ASCII answer: tokens are counted, ROUGE sees none
    assert tasks["en_sum/14/0"]["output_tokens"] > 1 and tasks["en_sum/14/0"]["accuracy"] == 0
    # failed requests: no score, no TPOT, tokens of the partial text still counted, TTFT and E2E still reported
    late = tasks["en_sum_next/14/2"]
    assert late["error"] and late["accuracy"] is None and late["tpot_ms"] is None
    assert late["output_tokens"] == 4 and late["ttft_ms"] == 21000.0 and late["e2e_ms"] == 28000.0
    # aggregates: errors leave the QPS numerator and the accuracy mean, but the last one to end sets the duration
    stage = summary["stages"]["sample"]
    assert summary["overall"] == stage and stage["num_requests"] == 12 and stage["num_errors"] == 3
    assert stage["duration_s"] == 3700.0 and stage["req_throughput"] == round(9 / 3700.0, 4)
    scores = [r["score"] for r in rows.values() if r["score"] is not None]
    assert len(scores) == 9 and stage["accuracy"] == pytest.approx(sum(scores) / 9, abs=1e-4)


# ---------------------------------------------------------------------------------------------------------------
# 2 + 3. live: the unmodified client against the scripted server
# ---------------------------------------------------------------------------------------------------------------
class Live:
    def __init__(self, scenarios: tuple[Scenario, ...], out: Path, total_timeout=None):
        self.scenarios = {s.name: s for s in scenarios}
        reqs = [od.make_request(i, f"{s.kind}/{i}/0", s.name, kind=s.kind, ref=i, gold=s.gold,
                                max_tokens=s.max_tokens + i, input_tokens=1000 + i, offset=0.004 * i)
                for i, s in enumerate(scenarios)]
        with ScriptedServer({s.name: s.script for s in scenarios}) as server:
            self.run = od.run_official_main(out, reqs, server.base_url, total_timeout=total_timeout)
            self.models_requests = server.models_requests
        self.exchanges = server.exchanges
        self.reqs = {r["prompt"]: r for r in reqs}
        self.tasks = {t["id"]: t for t in json.loads(self.run.files["tasks.json"])["stages"][0]["requests"]}
        self.rows = {r["id"]: r for r in map(json.loads, self.run.files["requests.jsonl"].splitlines())}
        self.summary = json.loads(self.run.files["summary.json"])

    def of(self, name: str):
        req = self.reqs[name]
        return self.scenarios[name], req, self.exchanges[name][0], self.tasks[req["id"]], self.rows[req["id"]]


@pytest.fixture(scope="module")
def live(tmp_path_factory) -> Live:
    return Live(SCENARIOS, tmp_path_factory.mktemp("live") / "out")


@pytest.fixture(scope="module")
def live_timeout(tmp_path_factory) -> Live:
    return Live(TIMEOUT_SCENARIOS, tmp_path_factory.mktemp("timeout") / "out", total_timeout=TIMEOUT_TOTAL)


def test_live_request_shape(live):
    """What the client sends: one GET /v1/models, then per request one POST /v1/completions with exactly five
    fields; temperature 0.0, stream true, the prompt and max_tokens of the task, the model name `submission`."""
    assert live.models_requests == 1
    for name, sc in live.scenarios.items():
        _, req, ex, _, _ = live.of(name)
        assert len(live.exchanges[name]) == 1                                  # no retry, also after an error
        assert ex.payload == {"model": "submission", "prompt": name, "max_tokens": req["max_tokens"],
                              "temperature": 0.0, "stream": True}
        assert type(ex.payload["temperature"]) is float and ex.payload["stream"] is True
        assert ex.request_headers["content-type"] == "application/json"
        assert "authorization" not in ex.request_headers


def test_live_files_are_reproduced_from_the_clients_own_timestamps(live):
    """Layer 1 on a real run: from the raw timestamps the client took, the evaluator writes the same four files."""
    mine = evaluator_files(live.run.reqs, live.run.start, live.run.seed, live.run.base_url)
    assert_same_files(live.run.files, mine)
    records = rec.finalize([rec.from_official_request(r) for r in live.run.reqs], TOKENIZER)
    assert cm.render_stdout_table(records, live.run.start) in live.run.stdout


@pytest.mark.parametrize("name", [s.name for s in SCENARIOS])
def test_live_stream_reading(live, name):
    """Layer 2: output text, token count, score, error and TPOT definedness, as scripted, as the client reports them
    and as the evaluator derives them from the bytes the server sent."""
    sc, req, ex, task, row = live.of(name)
    # the client
    assert req["output"] == sc.output == row["output"]
    assert task["output_tokens"] == sc.tokens
    assert (req["error"] is None) == (sc.error is None)
    if sc.error is not None:
        assert req["error"].startswith(sc.error) and task["accuracy"] is None and row["score"] is None
    assert (task["tpot_ms"] is not None) == sc.tpot
    assert (task["ttft_ms"] is not None) == (sc.first_text_send is not None)
    # the evaluator, from the server's side of the wire
    if sc.script.status != 200:
        assert req["error"] == sse.http_status_error(sc.script.status, sc.script.error_body.decode())
        return
    if not sc.wire_readable:
        return
    reading = sse.read_timed(ex.sends)
    assert reading.output == req["output"]
    assert reading.first_text_piece == sc.first_text_send
    if sc.parse_error:
        assert reading.error == req["error"]                                   # same exception, same message
    else:
        assert reading.error is None                                           # transport errors are not in the bytes
    assert rec.count_output_tokens(reading.output, TOKENIZER) == task["output_tokens"]
    if sc.error is None:
        assert rouge.score(sc.kind, reading.output, sc.gold) == req["score"]


@pytest.mark.parametrize("name", [s.name for s in SCENARIOS])
def test_live_timestamps_follow_the_servers_send_times(live, name):
    """Layer 3: which event each client timestamp belongs to, within TOL."""
    sc, req, ex, task, _ = live.of(name)
    assert 0 <= ex.received - req["sent"] <= TOL                               # `sent` precedes the upload
    assert req["sent"] - live.run.start >= req["offset"]                       # never sent before its arrival offset
    if sc.first_text_send is None:
        assert req["first_token"] is None
    else:
        assert 0 <= req["first_token"] - ex.sends[sc.first_text_send][0] <= TOL
    end = {"ended": ex.ended, "dropped": ex.dropped, None: None}[sc.done_at]
    if end is not None:
        assert 0 <= req["done"] - end <= TOL                                   # the END OF THE BODY, not the last text
    if sc.error is not None or end is None or sc.script.status != 200:
        return
    # the evaluator on server-side times reproduces the client's reported metrics within the tolerance
    reading = sse.read_timed(ex.sends)
    server_side = rec.finalize([rec.RequestRecord(
        id=req["id"], seq=req["seq"], sent=ex.received, first_text=reading.first_text, done=end,
        output=reading.output, error=None, kind=sc.kind, ref=req["ref"], gold=sc.gold,
        input_tokens=req["input_tokens"])], TOKENIZER)[0]
    mine = cm.task_record(server_side)
    tol_ms = 1000 * TOL
    assert mine["output_tokens"] == task["output_tokens"] and mine["accuracy"] == task["accuracy"]
    assert mine["e2e_ms"] == pytest.approx(task["e2e_ms"], abs=tol_ms)
    for key, scale in (("ttft_ms", 1), ("tpot_ms", max(task["output_tokens"] - 1, 1))):
        assert (mine[key] is None) == (task[key] is None)
        if task[key] is not None:
            assert mine[key] == pytest.approx(task[key], abs=tol_ms / scale)


def test_live_first_text_is_not_the_first_event(live):
    """Role-only, empty-text, null-text and comment events before the first text do not stop the TTFT clock."""
    for name in ("role_first", "comments_crlf"):
        sc, req, ex, task, _ = live.of(name)
        assert sc.first_text_send > 0
        assert req["first_token"] - ex.sends[0][0] >= G                        # well after the first event
        assert task["ttft_ms"] >= 1000 * G
    _, req, ex, task, _ = live.of("split_event")                               # half an event is no event
    assert req["first_token"] >= ex.sends[1][0] and task["ttft_ms"] >= 1000 * G


def test_live_tpot_numerator_is_the_stream_end(live):
    """TPOT = (end of the body - first text) / (tokens - 1): waiting for a usage event, for [DONE] or for the
    connection to close all counts, and tokens that arrived together still divide it."""
    for name, n in (("usage_last", 4), ("linger_after_done", 2), ("coalesced_event", 4), ("coalesced_write", 4),
                    ("two_tokens", 2)):
        _, req, ex, task, _ = live.of(name)
        assert task["output_tokens"] == n
        assert task["tpot_ms"] == round(1000 * (req["done"] - req["first_token"]) / (n - 1), 1)
        assert task["tpot_ms"] >= 1000 * G / (n - 1)                           # the scripted wait G is inside
    _, _, ex, task, _ = live.of("usage_last")
    assert json.loads(ex.sends[-2][1][6:])["usage"]["completion_tokens"] == 999 and task["output_tokens"] == 4
    for name in ("one_token", "blank_first"):                                  # one token: stream time, no TPOT
        _, req, _, task, _ = live.of(name)
        assert task["output_tokens"] == 1 and task["tpot_ms"] is None and task["e2e_ms"] >= 1000 * G


def test_live_empty_answer_is_not_an_error(live):
    _, req, _, task, row = live.of("empty")
    assert (req["error"], task["ttft_ms"], task["tpot_ms"], task["output_tokens"]) == (None, None, None, 0)
    assert row["score"] == 0 and row["ttft_s"] is None and row["e2e_s"] > 0


def test_live_what_counts_as_an_error(live):
    errors = {name for name in live.scenarios if live.reqs[name]["error"] is not None}
    assert errors == {"http_500", "disconnect", "disconnect_reset", "event_field", "not_an_object", "long_line"}
    # not errors: an error object inside the stream, a cut body without length framing, an empty answer
    for name in ("inband_error", "disconnect_unframed", "empty"):
        assert live.reqs[name]["error"] is None and live.rows[live.reqs[name]["id"]]["score"] is not None
    # a failed request keeps what it had: text, token count, TTFT, E2E; it has no score and no TPOT
    _, req, _, task, row = live.of("disconnect")
    assert row["output"] == "The answer" and task["output_tokens"] == 2 and task["ttft_ms"] is not None
    assert task["tpot_ms"] is None and task["accuracy"] is None and task["e2e_ms"] >= 900.0


def test_live_aggregates_with_failed_requests(live):
    """req_throughput = clean requests / (last `done` of ANY request - start); accuracy = mean over scored ones."""
    stage, reqs = live.summary["stages"]["sample"], live.run.reqs
    clean = [r for r in reqs if r["error"] is None]
    last = max(reqs, key=lambda r: r["done"])
    assert last["prompt"] == "disconnect"                                      # a failed request ends the run
    duration = last["done"] - live.run.start
    assert stage == live.summary["overall"]
    assert stage["num_requests"] == len(reqs) and stage["num_errors"] == len(reqs) - len(clean) == 6
    assert stage["duration_s"] == round(duration, 2)
    assert stage["req_throughput"] == round(len(clean) / duration, 4)
    assert stage["output_tok_throughput"] == round(sum(r["output_tokens"] for r in clean) / duration, 1)
    assert stage["accuracy"] == round(sum(r["score"] for r in clean) / len(clean), 4)


def test_live_timeout(live_timeout):
    """The client's only timeout is aiohttp's total of 3600 s per request (shortened here to 0.5 s: the path is the
    client's own). It is an error named `TimeoutError: `; text received before it is kept."""
    assert "aiohttp.ClientTimeout(total=3600)" in inspect.getsource(bench.run)
    lt = live_timeout
    for name in ("stall_after_text", "stall_before_text"):
        sc, req, _, task, row = lt.of(name)
        assert req["error"] == "TimeoutError: " and row["output"] == sc.output and task["output_tokens"] == sc.tokens
        assert TIMEOUT_TOTAL <= req["done"] - req["sent"] <= TIMEOUT_TOTAL + TOL
        assert task["tpot_ms"] is None and task["accuracy"] is None
    assert lt.of("stall_after_text")[3]["ttft_ms"] is not None and lt.of("stall_before_text")[3]["ttft_ms"] is None
    stage = lt.summary["overall"]
    assert stage["num_errors"] == 2 and stage["duration_s"] >= TIMEOUT_TOTAL   # the timeouts set the duration
    assert stage["req_throughput"] == round(1 / (max(r["done"] for r in lt.run.reqs) - lt.run.start), 4)
    assert_same_files(lt.run.files, evaluator_files(lt.run.reqs, lt.run.start, lt.run.seed, lt.run.base_url))


def test_a_models_endpoint_failure_aborts_the_run(tmp_path):
    """No result files at all: the client raises before it sends a request."""
    with ScriptedServer({}, models_status=503) as server:
        with pytest.raises(bench.aiohttp.ClientResponseError):
            od.run_official_main(tmp_path / "out", [od.make_request(0, "k/0/0", "x")], server.base_url)
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------------------------
# stream-reading rule, without a server
# ---------------------------------------------------------------------------------------------------------------
def test_sse_lines_and_timed_pieces():
    body = b'data: {"choices":[{"text":"A"}]}\n\n: c\ndata:[DONE]\ndata: {"choices":[{"text":"B"}]}'
    assert sse.split_lines(body) == [b'data: {"choices":[{"text":"A"}]}\n', b"\n", b": c\n", b"data:[DONE]\n",
                                     b'data: {"choices":[{"text":"B"}]}']
    r = sse.read_lines(sse.split_lines(body))
    assert (r.output, r.first_text_line, r.error, r.lines_read) == ("AB", 0, None, 5)
    t = sse.read_timed([(1.0, b'data: {"choices":[{"te'), (2.0, b'xt":""}]}\n\ndata: {"choices":[{"text":"x"}]}'),
                        (3.0, b"\n\n"), (4.0, b"data: [DONE]\n\n")])
    assert (t.output, t.first_text, t.first_text_piece) == ("x", 3.0, 2)      # complete only when "\n" arrived
    bad = sse.read_lines([b'data: {"choices":[{"text":"A"}]}\n', b"retry: 5\n", b'data: {"choices":[{"text":"B"}]}\n'])
    assert bad.output == "A" and bad.error.startswith("JSONDecodeError") and bad.lines_read == 2


# ---------------------------------------------------------------------------------------------------------------
# optional: the model's tokenizer (skipped where the model directory is absent)
# ---------------------------------------------------------------------------------------------------------------
def test_real_tokenizer_count_is_a_retokenization_of_the_text():
    """The client's count is the tokens of the decoded text, which can differ from the tokens the server generated:
    two generated newline tokens come back as one token."""
    model_dir = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen3.5-9B"))
    if not os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        pytest.skip(f"no tokenizer at {model_dir}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    newline = tok.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    generated = newline + newline                                              # what a server may emit as 2 tokens
    assert rec.count_output_tokens(tok.decode(generated), tok) == 1            # ... is 1 token for the client
    for text in (" ", "\n", "Emma", "The answer is Emma", "É 책!"):
        assert rec.count_output_tokens(text, tok) >= 1                         # any non-empty text has a token
    assert rec.count_output_tokens("", tok) == 0
