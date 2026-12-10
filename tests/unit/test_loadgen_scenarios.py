"""loadgen.py: the arrival traces and ids of the options that existed before 2026-12-10 are pinned (existing A100
results stay comparable); the scenario options added since are deterministic and do what their definitions say.
Offline: the official generator is replaced by a stand-in, or --fake-tasks is used."""
import argparse
import json
import random
import statistics
from pathlib import Path

import pytest

from benchmarks.stress import loadgen

ROOT = Path(__file__).resolve().parents[2]
S, N, B = "en_sum", "en_sum_next", "en_sum_blank"


def fake_generate(tok, rng, ids, max_tokens, short_max_tokens, n_next, n_blank):
    """Same shape as sample_workloads.generate: per book a summary, the next-sentence questions, the blanks."""
    out = []
    for b in ids:
        base = 100_000 + 1_000 * b
        out.append({"kind": S, "prompt": f"book {b} summary", "gold": "", "ref": b, "max_tokens": max_tokens,
                    "input_tokens": base})
        for k in range(n_next):
            out.append({"kind": N, "prompt": f"book {b} next {k}", "gold": "", "ref": b,
                        "max_tokens": short_max_tokens, "input_tokens": base + 200 + k})
        for k in range(n_blank):
            out.append({"kind": B, "prompt": f"book {b} blank {k}", "gold": "", "ref": b,
                        "max_tokens": short_max_tokens, "input_tokens": base + 60 + k})
    return out


def too_long(prompt):
    """The stand-in generator with one prompt beyond --max-input-tokens (loadgen drops such a task)."""
    def generate(*a):
        tasks = fake_generate(*a)
        for t in tasks:
            if t["prompt"] == prompt:
                t["input_tokens"] += 200_000
        return tasks
    return generate


@pytest.fixture
def gen(monkeypatch):
    monkeypatch.setattr(loadgen.sw, "generate", fake_generate)
    monkeypatch.setattr(loadgen.bench, "generate", fake_generate)     # bench.build_requests binds it by name


def legacy_ns(**kw):
    """The namespace older callers build (benchmarks/analysis/logprob_margin.py): none of the newer options."""
    base = dict(books="ids:1,2,3", seed=777, max_tokens=1200, short_max_tokens=128, next_per_book=3, blank_per_book=2,
                kinds=None, max_input_tokens=262144, order="official", limit=None, arrival="poisson", rate=0.1, burst=6)
    return argparse.Namespace(**{**base, **kw})


def args(*argv):
    return loadgen.parse_args(["--dry-run", "--out", "unused", *argv])


def short(reqs):
    return " ".join(r["id"].replace(N, "N").replace(B, "B").replace(S, "S") for r in reqs)


# values produced by the file as it was at 769b9e3 (before the scenario options), same stand-in generator
POISSON_02_SEED_777 = [13.247672, 15.157102, 23.463487, 25.134882, 25.834783, 26.129461, 30.145955, 33.792008,
                       46.275511, 58.395708, 59.731876, 61.886233, 62.035766, 62.482133, 67.073701, 69.471747,
                       73.733508, 74.657036]
OFFICIAL_ORDER = "S/1/0 N/1/0 N/1/1 N/1/2 B/1/0 B/1/1 S/2/0 N/2/0 N/2/1 N/2/2 B/2/0 B/2/1 S/3/0 N/3/0 N/3/1 N/3/2 B/3/0 B/3/1"
INTERLEAVE = "S/1/0 S/2/0 S/3/0 N/1/0 N/2/0 N/3/0 N/1/1 N/2/1 N/3/1 N/1/2 N/2/2 N/3/2 B/1/0 B/2/0 B/3/0 B/1/1 B/2/1 B/3/1"
REVISIT = "S/1/0 N/1/0 N/1/1 S/2/0 N/2/0 N/2/1 S/3/0 N/3/0 N/3/1 N/1/2 B/1/0 B/1/1 N/2/2 B/2/0 B/2/1 N/3/2 B/3/0 B/3/1"


def test_existing_arrival_traces_and_ids_are_unchanged(gen):
    _, reqs = loadgen.build(None, legacy_ns(arrival="poisson", rate=0.2, seed=777))
    assert [round(r["offset"], 6) for r in reqs] == POISSON_02_SEED_777 and short(reqs) == OFFICIAL_ORDER
    assert [r["seq"] for r in reqs] == list(range(18))
    # --arrival burst --burst 60 over 66 tasks: 60 at t=0, the next burst 60 / rate later
    _, reqs = loadgen.build(None, legacy_ns(arrival="burst", burst=60, books="ids:" + ",".join(map(str, range(1, 12)))))
    assert [r["offset"] for r in reqs] == [0.0] * 60 + [600.0] * 6
    _, reqs = loadgen.build(None, legacy_ns(arrival="burst", burst=6, rate=0.1))
    assert [r["offset"] for r in reqs] == [0.0] * 6 + [60.0] * 6 + [120.0] * 6
    _, reqs = loadgen.build(None, legacy_ns(arrival="closed"))
    assert {r["offset"] for r in reqs} == {0.0}
    # the order options keep the same poisson trace; ids follow the request, not the position
    for order, want in (("interleave", INTERLEAVE), ("revisit", REVISIT)):
        _, reqs = loadgen.build(None, legacy_ns(arrival="poisson", rate=0.2, order=order))
        assert short(reqs) == want and [round(r["offset"], 6) for r in reqs] == POISSON_02_SEED_777
    # the same through the command line, with every newer option at its default
    _, reqs = loadgen.build(None, args("--tokenizer", "x", "--books", "ids:1,2,3", "--arrival", "poisson",
                                       "--rate", "0.2", "--seed", "777"))
    assert [round(r["offset"], 6) for r in reqs] == POISSON_02_SEED_777 and short(reqs) == OFFICIAL_ORDER


def test_seeded_ids_are_counted_after_the_length_filter_as_before(gen, monkeypatch):
    monkeypatch.setattr(loadgen.sw, "generate", too_long("book 2 next 1"))
    _, reqs = loadgen.build(None, legacy_ns())
    by = {r["id"]: r["prompt"] for r in reqs}
    assert len(reqs) == 17 and by[f"{N}/2/1"] == "book 2 next 2" and f"{N}/2/2" not in by


def test_ids_name_the_same_prompt_under_every_new_order_and_arrival(gen):
    _, base = loadgen.build(None, args("--tokenizer", "x", "--books", "ids:1,2,3,4"))
    want = {r["id"]: r["prompt"] for r in base}
    for extra in (["--order", "lagged"], ["--order", "shuffle"], ["--first-kind", "blank"],
                  ["--arrival", "family", "--within-gap", "5"], ["--arrival", "mmpp"], ["--arrival", "onoff"],
                  ["--order", "lagged", "--lag", "2", "--arrival", "family", "--within-gap", "20",
                   "--within-jitter", "exp"]):
        _, reqs = loadgen.build(None, args("--tokenizer", "x", "--books", "ids:1,2,3,4", *extra))
        assert {r["id"]: r["prompt"] for r in reqs} == want, extra
        offs = [r["offset"] for r in reqs]
        assert offs == sorted(offs) and [r["seq"] for r in reqs] == list(range(len(reqs))), extra


def test_official_sample_tasks_are_the_official_clients_and_ids_do_not_move(gen, monkeypatch):
    calls = []

    def spy(tok, rng, ids, *rest):
        calls.append((rng.random(), list(ids), rest))
        return fake_generate(tok, rng, ids, *rest)
    monkeypatch.setattr(loadgen.sw, "generate", spy)
    official = {r["id"]: r["prompt"] for r in loadgen.bench.build_requests(None, loadgen.bench.SEED)}
    assert len(official) == 60
    for extra in ([], ["--order", "lagged"], ["--order", "shuffle"], ["--order", "interleave"], ["--order", "revisit"],
                  ["--arrival", "family", "--within-gap", "5"], ["--arrival", "burst", "--burst", "60"],
                  ["--arrival", "mmpp", "--rate", "0.2"], ["--first-kind", "next", "--seed", "5"]):
        calls.clear()
        books, reqs = loadgen.build(None, args("--tokenizer", "x", "--tasks", "official-sample", *extra))
        assert {r["id"]: r["prompt"] for r in reqs} == official, extra
        # one generator call, seeded and parameterised as bench.build_requests does it, whatever --seed is
        b = loadgen.bench
        assert calls == [(random.Random(f"{b.SEED}:{b.STAGE}:en_sum").random(), b.BOOK_IDS,
                          (b.MAX_TOKENS, b.SHORT_MAX_TOKENS, b.NEXT_PER_BOOK, b.BLANK_PER_BOOK))], extra
        assert books == b.BOOK_IDS
    # a part of the set keeps the official ids: they are counted before any filter
    _, reqs = loadgen.build(None, args("--tokenizer", "x", "--tasks", "official-sample", "--kinds", B, "--limit", "7"))
    assert len(reqs) == 7 and all(official[r["id"]] == r["prompt"] and r["kind"] == B for r in reqs)

    monkeypatch.setattr(loadgen.sw, "generate", too_long("book 14 next 1"))
    _, reqs = loadgen.build(None, args("--tokenizer", "x", "--tasks", "official-sample"))
    by = {r["id"]: r["prompt"] for r in reqs}
    assert len(reqs) == 59 and f"{N}/14/1" not in by and by[f"{N}/14/2"] == official[f"{N}/14/2"]
    # what the official client has no option for is refused, not ignored
    for bad in (["--next-per-book", "8"], ["--books", "heldout:10"], ["--max-tokens", "600"], ["--blank-per-book", "0"]):
        with pytest.raises(SystemExit):
            loadgen.build(None, args("--tokenizer", "x", "--tasks", "official-sample", *bad))


def test_lagged_order_matches_its_definition():
    def seq(*argv):
        """Book letter + position of the request in its book (0 = the summary that opens it)."""
        _, reqs = loadgen.build(None, args("--order", "lagged", "--arrival", "closed", *argv))
        pos = lambda r: {S: 0, N: 1, B: 4}[r["kind"]] + int(r["id"].rsplit("/", 1)[1])   # noqa: E731
        return " ".join(f"{'ABCDE'[r['ref'] - 9001]}{pos(r)}" for r in reqs)
    # the example of the docstring (K = 1, chunk 2): follow-ups ride behind the next books' cold first requests
    assert seq("--fake-tasks", "5") == ("A0 B0 A1 A2 C0 B1 B2 A3 A4 D0 C1 C2 B3 B4 A5 E0 D1 D2 C3 C4 B5 "
                                        "E1 E2 D3 D4 C5 E3 E4 D5 E5")
    assert seq("--fake-tasks", "3", "--lag", "2", "--lag-chunk", "3") == \
        "A0 B0 C0 A1 A2 A3 B1 B2 B3 A4 A5 C1 C2 C3 B4 B5 C4 C5"
    assert seq("--fake-tasks", "2", "--lag", "0", "--lag-chunk", "5") == "A0 A1 A2 A3 A4 A5 B0 B1 B2 B3 B4 B5"


def test_shuffle_first_kind_and_one_per_book():
    a = args("--fake-tasks", "6", "--order", "shuffle")
    ids = [r["id"] for r in loadgen.build(None, a)[1]]
    assert ids == [r["id"] for r in loadgen.build(None, a)[1]]                       # deterministic
    assert sorted(ids) == sorted(r["id"] for r in loadgen.build(None, args("--fake-tasks", "6"))[1])
    assert ids != [r["id"] for r in loadgen.build(None, args("--fake-tasks", "6"))[1]]
    assert ids != [r["id"] for r in loadgen.build(None, args("--fake-tasks", "6", "--order", "shuffle", "--seed", "1"))[1]]

    _, reqs = loadgen.build(None, args("--fake-tasks", "3", "--first-kind", "blank", "--arrival", "closed"))
    opens = [r for i, r in enumerate(reqs) if i % 6 == 0]
    assert [r["kind"] for r in opens] == [B] * 3 and all(r["id"].endswith("/0") for r in opens)
    assert [r["kind"] for r in reqs[1:6]] == [S, N, N, N, B]                          # the rest keeps its order

    _, reqs = loadgen.build(None, args("--fake-tasks", "7", "--one-per-book", "mixed"))
    assert [r["kind"] for r in reqs] == [S, N, B, S, N, B, S] and len({r["ref"] for r in reqs}) == 7
    _, reqs = loadgen.build(None, args("--fake-tasks", "4", "--one-per-book", "next"))
    assert [r["kind"] for r in reqs] == [N] * 4 and all(r["id"].endswith("/0") for r in reqs)


def test_mmpp_is_poisson_plus_bursts_and_keeps_the_mean_request_rate():
    plain = [r["offset"] for r in loadgen.build(None, args("--fake-tasks", "10", "--arrival", "poisson", "--rate", "0.2"))[1]]
    none = [r["offset"] for r in loadgen.build(None, args("--fake-tasks", "10", "--arrival", "mmpp", "--rate", "0.2",
                                                          "--burst-prob", "0"))[1]]
    assert none == plain
    a = args("--fake-tasks", "400", "--arrival", "mmpp", "--rate", "0.2", "--burst", "6", "--burst-prob", "0.2",
             "--burst-spread", "2")
    offs = [r["offset"] for r in loadgen.build(None, a)[1]]
    assert offs == [r["offset"] for r in loadgen.build(None, a)[1]] and offs == sorted(offs)
    n = len(offs)
    assert n == 2400 and abs(n / offs[-1] - 0.2) < 0.02                 # --rate is the mean request rate
    # bursts: 6 requests within the spread (a Poisson stream at 0.2 req/s has 6 within 2 s essentially never)
    bursts = sum(1 for i in range(n - 5) if offs[i + 5] - offs[i] <= 2.0)
    assert bursts > 50
    all_bursts = args("--fake-tasks", "2", "--arrival", "mmpp", "--burst", "6", "--burst-prob", "1", "--burst-spread", "0")
    offs = [r["offset"] for r in loadgen.build(None, all_bursts)[1]]
    assert offs[:6] == [offs[0]] * 6 and offs[6:] == [offs[6]] * 6 and offs[6] > offs[0]


def test_onoff_alternates_phases():
    a = args("--fake-tasks", "400", "--arrival", "onoff", "--rate-high", "0.4", "--rate-low", "0", "--phase-s", "50")
    offs = [r["offset"] for r in loadgen.build(None, a)[1]]
    assert offs == sorted(offs) and all(int(t // 50) % 2 == 0 for t in offs)      # nothing arrives in an off phase
    a = args("--fake-tasks", "600", "--arrival", "onoff", "--rate-high", "0.32", "--rate-low", "0.08", "--phase-s", "60")
    offs = [r["offset"] for r in loadgen.build(None, a)[1]]
    hi = sum(1 for t in offs if int(t // 60) % 2 == 0)
    assert abs(len(offs) / offs[-1] - 0.2) < 0.02 and 3.0 < hi / (len(offs) - hi) < 5.2       # 4 : 1


def test_family_arrivals():
    def fam(*extra):
        _, reqs = loadgen.build(None, args("--fake-tasks", "40", "--arrival", "family", *extra))
        by = {}
        for r in reqs:
            by.setdefault(r["ref"], []).append(r)
        return reqs, by
    # G = 0: a book's requests at once, the cold summary first in the send order
    reqs, by = fam("--book-rate", "0.02", "--within-gap", "0")
    assert all(len({r["offset"] for r in g}) == 1 and g[0]["kind"] == S for g in by.values())
    starts = [g[0]["offset"] for g in by.values()]
    assert starts == sorted(starts) and abs(len(starts) / starts[-1] - 0.02) < 0.008
    # fixed gap: follow-up k arrives k x G after the book's first request; the books' starts do not move with G
    reqs5, by5 = fam("--book-rate", "0.02", "--within-gap", "5")
    for g in by5.values():
        assert [round(r["offset"] - g[0]["offset"], 6) for r in g] == [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    assert [g[0]["offset"] for g in by5.values()] == starts
    assert [r["offset"] for r in reqs5] == sorted(r["offset"] for r in reqs5)
    refs = [r["ref"] for r in reqs5]
    assert any(refs[i] != refs[i + 1] and refs[i] in refs[i + 1:] for i in range(len(refs) - 1))   # families overlap
    # exponential gaps with the same mean; default book rate keeps --rate as the mean request rate
    _, bye = fam("--rate", "0.12", "--within-gap", "5", "--within-jitter", "exp")
    gaps = [b["offset"] - a["offset"] for g in bye.values() for a, b in zip(g, g[1:])]
    assert 3.5 < statistics.mean(gaps) < 6.5 and len({round(x, 3) for x in gaps}) > 100
    starts = [g[0]["offset"] for g in bye.values()]
    assert abs(len(starts) / starts[-1] - 0.02) < 0.008                                # 0.12 req/s over 6 per book
    # --first-kind: the request that opens each family is the short one
    _, byb = fam("--within-gap", "5", "--first-kind", "blank")
    assert all(g[0]["kind"] == B for g in byb.values())


def test_scenario_presets_expand_and_explicit_arguments_override(capsys):
    a = args("--scenario", "t3-g5", "--fake-tasks", "10")
    assert (a.arrival, a.within_gap, a.rate, a.tasks, a.workload_class) == ("family", 5.0, 0.1, "official-sample", "release")
    assert a.scenario_info["overrides"] == {} and a.scenario_info["references"] == "official sample"
    assert "--tasks official-sample --arrival family --rate 0.1 --within-gap 5" in capsys.readouterr().out
    a = args("--scenario", "t3-g5", "--within-gap", "8", "--rate", "0.3", "--class", "capacity")
    assert (a.arrival, a.within_gap, a.rate, a.workload_class) == ("family", 8.0, 0.3, "capacity")
    assert a.scenario_info["overrides"] == {"rate": [0.1, 0.3], "within_gap": [5.0, 8.0]}
    assert "overridden" in capsys.readouterr().out
    assert args("--scenario", "t2-burst").workload_class == "capacity"
    assert args("--scenario", "t10-holdout").seed == 303 and args("--scenario", "t10-holdout").books == "heldout:10"
    with pytest.raises(SystemExit):
        args("--scenario", "t1-official")                    # the official client, not a loadgen workload
    # every preset parses, builds offline and has a class; the tiers T1-T10 are all there
    assert {v[0] for v in loadgen.SCENARIOS.values()} == {f"T{i}" for i in range(1, 11)}
    for name, (tier, cls, preset, _) in loadgen.SCENARIOS.items():
        assert cls in ("release", "capacity") and name == name.lower() and " " not in name
        if preset is None:
            continue
        a = args("--scenario", name, "--fake-tasks", "12")
        _, reqs = loadgen.build(None, a)
        assert reqs and [r["offset"] for r in reqs] == sorted(r["offset"] for r in reqs), name
    # the burst of everything and the 0.2 req/s presets are capacity, the rest release
    cap = {n for n, v in loadgen.SCENARIOS.items() if v[1] == "capacity"}
    assert cap == {"t2-burst", "t2-w03", "t4-lag-r02", "t6-mmpp-r02", "t6-onoff-r02", "t8-overload"}
    # the presets on the official task set are the ones over the official books with the sample's per-book counts
    sample = {n for n, v in loadgen.SCENARIOS.items() if v[2] and loadgen.OS in v[2]}
    assert sample == {"t2-burst", "t3-g0", "t3-g5", "t3-g20", "t4-lag-r01", "t4-lag-r02", "t5-interleave",
                      "t6-mmpp-r01", "t6-mmpp-r02", "t6-onoff-r01", "t6-onoff-r02"}


def test_list_scenarios_and_the_protocol_document_agree(capsys):
    loadgen.main(["--list-scenarios"])
    out = capsys.readouterr().out
    doc = (ROOT / "docs/evaluation_protocol.md").read_text()
    for name, (tier, cls, preset, _) in loadgen.SCENARIOS.items():
        line = next(l for l in out.splitlines() if l.startswith(name + " "))
        assert f" {tier} " in line and f" {cls} " in line
        row = next((l for l in doc.splitlines() if f"`{name}`" in l), None)
        assert row is not None, f"{name} is not in docs/evaluation_protocol.md"
        assert f"| {tier} |" in row and f"| {cls} |" in row, name
        if preset:
            assert preset in line and f"`{preset}`" in row, name


def test_dry_run_with_fake_tasks_needs_no_tokenizer_and_writes_the_trace(tmp_path, monkeypatch, capsys):
    def no_tokenizer(*a, **k):
        raise AssertionError("--fake-tasks must not load a tokenizer")
    monkeypatch.setattr(loadgen.AutoTokenizer, "from_pretrained", no_tokenizer)
    monkeypatch.setattr(loadgen, "all_book_ids", no_tokenizer)
    out = tmp_path / "t4"
    loadgen.main(["--scenario", "t4-lag-r02", "--fake-tasks", "10", "--dry-run", "--out", str(out)])
    tr = json.loads((out / "trace.json").read_text())
    assert tr["scenario"]["name"] == "t4-lag-r02" and tr["workload_class"] == "capacity"
    assert tr["offered"]["label"] == "poisson 0.2 req/s" and tr["offered"]["nominal_rps"] == 0.2
    assert tr["config"]["order"] == "lagged" and tr["config"]["tasks"] == "official-sample"
    assert tr["config"]["books"] == "official" and len(tr["requests"]) == 60
    offs = [r["offset"] for r in tr["requests"]]
    assert offs == sorted(offs) and {"seq", "id", "offset", "input_tokens", "max_tokens", "prompt_sha256"} <= set(tr["requests"][0])
    assert all(70_000 <= r["input_tokens"] <= 211_000 for r in tr["requests"])
    assert sorted(p.name for p in out.iterdir()) == ["trace.json"]                  # nothing was sent or scored
    # the same arguments give the same trace
    loadgen.main(["--scenario", "t4-lag-r02", "--fake-tasks", "10", "--dry-run", "--out", str(tmp_path / "again")])
    assert json.loads((tmp_path / "again/trace.json").read_text())["requests"] == tr["requests"]
    # synthetic prompts are never sent, and a real run still needs its tokenizer and server
    for argv in (["--fake-tasks", "3", "--out", str(out), "--base-url", "http://127.0.0.1:1"],
                 ["--dry-run", "--out", str(out)], ["--tokenizer", "x", "--out", str(out)]):
        with pytest.raises(SystemExit):
            loadgen.main(argv)


def test_offered_load_labels():
    def lab(*argv):
        a = args("--fake-tasks", "10", *argv)
        return loadgen.offered_load(a, loadgen.build(None, a)[1])
    assert lab("--arrival", "burst", "--burst", "60")["label"] == "one burst of 60 at t=0"
    assert lab("--arrival", "burst", "--burst", "60")["nominal_rps"] is None
    assert lab("--arrival", "burst", "--burst", "6")["label"] == "bursts of 6 at 0.1 req/s"
    assert lab("--arrival", "closed", "--concurrency", "1")["label"] == "closed loop, concurrency 1"
    assert lab("--arrival", "onoff")["nominal_rps"] == 0.1
    fam = lab("--arrival", "family", "--rate", "0.12", "--within-gap", "5")
    assert fam["nominal_rps"] == 0.12 and "0.02 books/s" in fam["label"]


def test_heldout_books_of_the_presets(gen, monkeypatch):
    # the seeded draw is what it always was (the hold-out T10 and the A100 h10 runs depend on it)
    monkeypatch.setattr(loadgen, "all_book_ids", lambda: list(range(0, 103)))
    pool = [i for i in range(103) if i not in loadgen.bench.BOOK_IDS]
    assert loadgen.pick_books("heldout:12", 777) == sorted(random.Random("777:heldout").sample(pool, 12))
    assert loadgen.pick_books("official", 1) == loadgen.bench.BOOK_IDS and loadgen.pick_books("ids:3,1", 1) == [3, 1]
    # T7 / T8: 12 fixed books, none of the official sample and none of the hold-out T10
    for name in ("t7-revisit", "t8-mixed", "t8-sum"):
        books, reqs = loadgen.build(None, args("--tokenizer", "x", "--scenario", name))
        assert len(books) == 12 == len(set(books)) and {r["ref"] for r in reqs} == set(books), name
        assert not set(books) & set(loadgen.T10_BOOKS) and not set(books) & set(loadgen.bench.BOOK_IDS), name
    assert len(reqs) == 12 and {r["kind"] for r in reqs} == {S}                   # t8-sum: one cold summary per book
    _, reqs = loadgen.build(None, args("--tokenizer", "x", "--scenario", "t8-mixed"))
    assert [r["kind"] for r in reqs] == [S, N, B] * 4
    _, reqs = loadgen.build(None, args("--tokenizer", "x", "--scenario", "t7-revisit"))
    half = [r["ref"] for r in reqs[:36]]
    assert len(reqs) == 72 and sorted(set(half)) == sorted(set(r["ref"] for r in reqs[36:])) and len(set(half)) == 12
    # T10's listing counts the book that does not fit max_model_len (9 books, 54 requests)
    line = next(l for l in loadgen.list_scenarios().splitlines() if l.startswith("t10-holdout"))
    assert line.split()[4] == "54"


def test_overload_preset_is_one_cold_request_per_book_above_capacity(gen, monkeypatch):
    """t8-overload: the sample's 10 books and T7 / T8's 12, one request each (no prefix reuse), kinds in turn, in a
    seeded shuffle, Poisson 0.1 req/s (the 22 prefills alone take longer than the arrivals). Capacity class."""
    monkeypatch.setattr(loadgen, "all_book_ids", lambda: list(range(0, 150)))
    books, reqs = loadgen.build(None, args("--tokenizer", "x", "--scenario", "t8-overload"))
    assert len(books) == 22 == len(set(books)) == len(reqs) and sorted(r["ref"] for r in reqs) == sorted(books)
    assert not set(books) & set(loadgen.T10_BOOKS) and set(loadgen.bench.BOOK_IDS) <= set(books)
    assert {r["kind"] for r in reqs} == {S, N, B}
    assert [r["ref"] for r in reqs] != books                                    # shuffled, not book order
    assert loadgen.SCENARIOS["t8-overload"][1] == "capacity"
    again = loadgen.build(None, args("--tokenizer", "x", "--scenario", "t8-overload"))[1]
    assert [r["ref"] for r in again] == [r["ref"] for r in reqs]                # seeded
