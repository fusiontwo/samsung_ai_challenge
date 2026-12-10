#!/usr/bin/env python3
"""Extended load generator (NOT the official client; results are labelled `extended`).

Problems are produced by the official `sample_workloads.generate()` (unmodified), but over configurable
book sets, arrival processes and rates, so we can (a) test generalisation on books outside the official
sample, (b) find the maximum sustainable rate, (c) stress memory with concurrent long contexts, (d) cover arrival
patterns the public sample does not have (T2-T10 of docs/evaluation_protocol.md; added 2026-12-10 after v1.3.0
passed the sample and one burst internally and failed the official evaluation on SLO; the hidden scenario is not
published, so none of these is claimed to be it).

Task set:   --tasks seeded (default): per-book generation seeded by --seed over --books
            --tasks official-sample: exactly the 60 tasks of the official client (bench.build_requests: same
            generator call, seed string, order and ids), so a run joins by id with the single-run references measured
            for the official sample. --seed then seeds only the order / arrivals.
Book sets:  --books official | heldout:N | ids:1,2,3       (heldout = longbook_sum_eng ids not in the official
            sample, chosen deterministically from --seed; the official 10 are never included)
            --fake-tasks N                N synthetic books, no tokenizer / dataset (only with --dry-run)
Selection:  --kinds K,..  |  --one-per-book sum|next|blank|mixed  |  --first-kind sum|next|blank
Order:      --order official (book-major, as in the sample) | --order interleave (round-robin across books)
            | --order revisit (all first halves, then all second halves: books come back after eviction)
            | --order lagged --lag K [--lag-chunk C] | --order shuffle       (see sequence())
Arrivals:   --arrival poisson --rate R | --arrival burst --burst K --rate R | --arrival closed --concurrency C
            | --arrival mmpp --rate R --burst K --burst-prob P --burst-spread S
            | --arrival onoff --rate-high RH --rate-low RL --phase-s S
            | --arrival family [--book-rate RB] --within-gap G [--within-jitter fixed|exp]   (see arrival_offsets())
Presets:    --scenario NAME (--list-scenarios); the preset's arguments are put in front of the explicit ones, so
            explicit arguments override it. --class release|capacity labels the run (default: the preset's class).

Everything is deterministic by --seed. A request id is kind/book/n with n counted in the GENERATED book-major order,
so one id names the same prompt under every order, selection and arrival process. A reference matches by id only if
it ran the same task set: other per-book counts or generation seeds give other questions under the same ids
(slo_eval.py compares the prompt hashes of trace.json where both runs have them).

Output files have the official format (+ trace.json with the arrival trace, config, scenario and offered load).
"""
import argparse
import asyncio
import collections
import hashlib
import json
import math
import random
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))
import aiohttp  # noqa: E402
import bench  # noqa: E402  official, unmodified
import sample_workloads as sw  # noqa: E402  official, unmodified
from transformers import AutoTokenizer  # noqa: E402

KIND_OF = {"sum": "en_sum", "next": "en_sum_next", "blank": "en_sum_blank"}
# what --tasks official-sample fixes: the official client has no options for them
OFFICIAL_FIXED = {"max_tokens": bench.MAX_TOKENS, "short_max_tokens": bench.SHORT_MAX_TOKENS,
                  "next_per_book": bench.NEXT_PER_BOOK, "blank_per_book": bench.BLANK_PER_BOOK}

# name -> (tier, class, loadgen arguments, what it exercises). The name is usable in file names.
# class `release`: the candidate must pass 100% (every request, every reference). class `capacity`: saturation
# diagnostics; violations there characterize capacity and are not a release failure (the run still has valid QPS 0).
# Which rate is sustainable for a candidate is NOT MEASURED when a preset is written, so only the public sample's own
# request rate (0.1 req/s) is `release`; 0.2 req/s presets and the burst of everything are `capacity` until
# sustain.py has shown the rate sustainable (then run them with --class release).
# References: a preset on `--tasks official-sample` reuses the single-run references of the official sample (T1);
# every other preset needs a sequential run of its own task set (REFERENCE_RUN). T5 6+6 and T9 8+8 are
# defined by more questions per book than the sample has, T7 / T8 / T10 by other books: own references.
# T8 rate: every request there is a cold book. MEASURED prefill of the 10 official books = 143.6 s (v1.3.0, A100
# 80GB PCIe), i.e. about 0.07 cold books/s saturate prefill alone (ESTIMATE); 0.03 is about 1.7x the sample's cold
# rate (10 books / 554 s).
OS = "--tasks official-sample"
# Held-out books. MEASURED offline with the model's tokenizer (2026-12-10): 17 of the 93 books outside the official
# sample exceed 262,144 prompt tokens and loadgen drops their tasks, so `heldout:N` can yield fewer than N books.
# T10 (heldout:10, seed 303) draws T10_BOOKS; book 145 has 281,330 tokens, which leaves 9 books / 54 requests (as in
# the A100 h10 runs). T7 / T8 need 12 books that all fit and none of T10's (T10 is never used for tuning): HELD is
# what the seeded draw of 16 from the pool without T10_BOOKS (seed 777) keeps after the 4 oversized books (0, 16,
# 17, 100); 85,897-200,952 tokens each, 1,557,642 in total (the 10 official books: 1,196,920).
T10_BOOKS = (1, 19, 30, 35, 36, 50, 89, 91, 139, 145)
OVERSIZE = {"t10-holdout": 1}       # books of a preset that are dropped for length (for --list-scenarios)
HELD = "--books ids:12,22,28,29,52,82,83,95,112,123,140,142"
SCENARIOS = {
    "t1-official": ("T1", "release", None, "public sample: official client, unmodified (not loadgen)"),
    "t2-burst": ("T2", "capacity", OS + " --arrival burst --burst 60", "the 60 sample requests at t=0"),
    "t2-w03": ("T2", "capacity", "--books official --arrival burst --burst 60",
               "W03 as measured since 12-08 (official books, own questions of seed 777)"),
    "t3-g0": ("T3", "release", OS + " --arrival family --rate 0.1 --within-gap 0",
              "a book's 6 requests at once (in-flight siblings)"),
    "t3-g5": ("T3", "release", OS + " --arrival family --rate 0.1 --within-gap 5",
              "siblings 5 s apart: while the book's prefill is running"),
    "t3-g20": ("T3", "release", OS + " --arrival family --rate 0.1 --within-gap 20",
               "siblings 20 s apart: mostly after the prefix is cached"),
    "t4-lag-r01": ("T4", "release", OS + " --order lagged --lag 1 --arrival poisson --rate 0.1",
                   "cached follow-ups arrive while the next cold book prefills"),
    "t4-lag-r02": ("T4", "capacity", OS + " --order lagged --lag 1 --arrival poisson --rate 0.2", "same at 0.2 req/s"),
    "t5-interleave": ("T5", "release", OS + " --order interleave --arrival poisson --rate 0.1",
                      "the sample's mix (1 summary : 5 short answers) round-robin over the books"),
    "t5-shortlong": ("T5", "release", "--books official --next-per-book 6 --blank-per-book 6 --order interleave "
                     "--arrival poisson --rate 0.1", "1,200-token summaries among 12 short answers per book"),
    "t6-mmpp-r01": ("T6", "release", OS + " --arrival mmpp --rate 0.1 --burst 6 --burst-prob 0.2 --burst-spread 2",
                    "Poisson with compound bursts, mean 0.1 req/s"),
    "t6-mmpp-r02": ("T6", "capacity", OS + " --arrival mmpp --rate 0.2 --burst 6 --burst-prob 0.2 --burst-spread 2",
                    "same, mean 0.2 req/s"),
    "t6-onoff-r01": ("T6", "release", OS + " --arrival onoff --rate-high 0.16 --rate-low 0.04 --phase-s 60",
                     "alternating 60 s phases, mean 0.1 req/s"),
    "t6-onoff-r02": ("T6", "capacity", OS + " --arrival onoff --rate-high 0.32 --rate-low 0.08 --phase-s 60",
                     "same, mean 0.2 req/s"),
    "t7-revisit": ("T7", "release", HELD + " --order revisit --arrival poisson --rate 0.1",
                   "12 books come back after the others were served (eviction / host KV tier)"),
    "t8-mixed": ("T8", "release", HELD + " --one-per-book mixed --arrival poisson --rate 0.03",
                 "no prefix reuse: 12 cold requests, summary / next / blank in turn"),
    "t8-sum": ("T8", "release", HELD + " --kinds en_sum --arrival poisson --rate 0.03",
               "no prefix reuse: 12 cold summaries"),
    "t8-overload": ("T8", "capacity", "--books ids:5,14,32,39,43,48,86,114,134,147,12,22,28,29,52,82,83,95,112,123,140,142"
                    " --one-per-book mixed --order shuffle --arrival poisson --rate 0.1",
                    "no prefix reuse ABOVE the prefill capacity: 22 cold requests (the sample's books and T7 / T8's)"),
    "t9-reuse": ("T9", "release", "--books official --next-per-book 8 --blank-per-book 8 --order interleave "
                 "--arrival poisson --rate 0.1", "high reuse: 17 requests per book, round-robin over the books"),
    "t9-family": ("T9", "release", "--books official --next-per-book 8 --blank-per-book 8 --arrival family "
                  "--rate 0.1 --within-gap 2", "high reuse: a book's 17 requests 2 s apart"),
    "t10-holdout": ("T10", "release", "--books heldout:10 --seed 303 --arrival poisson --rate 0.1",
                    "independent hold-out: never used for tuning (9 of its books fit: 54 requests)"),
}
# on top of a preset: the sequential run of the same task set (book-major, so a book's first request is its cold
# one and the others are warm: what slo_eval.py's NAME=DIR and NAME=DIR@cold references expect)
REFERENCE_RUN = "--order official --first-kind sum --arrival closed --concurrency 1"


def all_book_ids():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(sw.REPO, sw.DATA_FILE, repo_type="dataset", revision=sw.REVISION)
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line)["id"])
    return ids


def pick_books(spec, seed):
    if spec == "official":
        return list(bench.BOOK_IDS)
    if spec.startswith("ids:"):
        return [int(x) for x in spec[4:].split(",")]
    if spec.startswith("heldout:"):
        n = int(spec.split(":")[1])
        pool = [i for i in all_book_ids() if i not in set(bench.BOOK_IDS)]
        return sorted(random.Random(f"{seed}:heldout").sample(pool, n))
    raise SystemExit(f"bad --books {spec}")


def books_spec(a):
    official = getattr(a, "tasks", "seeded") == "official-sample"
    return getattr(a, "books", None) or ("official" if official else "heldout:10")


def fake_generate(a, books):
    """Stand-ins for sw.generate() without tokenizer or dataset: the same kinds, per-book order and counts, and
    prompt lengths in the range of the official books (71K-209K tokens; a question adds 60-300). Only the arrival
    logic is meaningful on them, so main() accepts --fake-tasks with --dry-run only."""
    rng = random.Random(f"{a.seed}:fake")
    tasks = []
    for b in books:
        base = rng.randrange(70_000, 210_000)

        def one(kind, k, extra, max_tokens, b=b, base=base):
            return {"kind": kind, "prompt": f"[fake] book {b} {kind} {k}", "gold": "", "ref": b,
                    "max_tokens": max_tokens, "input_tokens": base + extra}
        tasks.append(one("en_sum", 0, 0, a.max_tokens))
        tasks += [one("en_sum_next", k, 180 + rng.randrange(120), a.short_max_tokens) for k in range(a.next_per_book)]
        tasks += [one("en_sum_blank", k, 60 + rng.randrange(40), a.short_max_tokens) for k in range(a.blank_per_book)]
    return tasks


def assign_ids(tasks):
    """kind/book/n as the official client counts it (bench.build_requests), over the list as given."""
    seen = collections.Counter()
    for task in tasks:
        key = (task["kind"], task["ref"])
        task["id"] = f"{task['kind']}/{task['ref']}/{seen[key]}"
        seen[key] += 1


def official_sample_tasks(tok, a):
    """The task set of the official client: one generator call over all official books with the official seed
    string (a book's questions depend on the generator state left by the books before it, so the set cannot be
    built per book), ids counted over that order before anything is filtered or reordered. --seed is not used.
    An option the official client does not have is refused, never ignored: the ids would name other prompts."""
    changed = [k for k, v in OFFICIAL_FIXED.items() if getattr(a, k, v) != v]
    if changed or books_spec(a) != "official":
        raise SystemExit("--tasks official-sample is the official client's task set: --books, --max-tokens, "
                         f"--short-max-tokens and the per-book counts are fixed ({changed or 'books'}); "
                         "use --kinds / --id-prefix / --limit to send a part of it")
    if getattr(a, "fake_tasks", None):
        return fake_generate(a, list(range(9001, 9001 + a.fake_tasks)))
    return sw.generate(tok, random.Random(f"{bench.SEED}:{bench.STAGE}:en_sum"), bench.BOOK_IDS, bench.MAX_TOKENS,
                       bench.SHORT_MAX_TOKENS, bench.NEXT_PER_BOOK, bench.BLANK_PER_BOOK)


def by_book(tasks):
    by = collections.defaultdict(list)
    for t in tasks:
        by[t["ref"]].append(t)
    return by


def one_per_book(tasks, spec):
    """Exactly one request per book: the book's first task of the wanted kind (`mixed`: sum, next, blank in turn over
    the books). N distinct books then give N cold requests and no prefix reuse."""
    out = []
    for i, grp in enumerate(by_book(tasks).values()):
        kind = KIND_OF[("sum", "next", "blank")[i % 3] if spec == "mixed" else spec]
        hit = [t for t in grp if t["kind"] == kind]
        if not hit:
            print(f"[loadgen] book {grp[0]['ref']} has no {kind}: its first request is used", flush=True)
        out.append((hit or grp)[0])
    return out


def open_with(tasks, first_kind):
    """Each book's first task of `first_kind` moves to the front of the book: the cold request of a book is then a
    short answer instead of the 1,200-token summary. The other requests keep their order."""
    out = []
    for grp in by_book(tasks).values():
        lead = next((t for t in grp if t["kind"] == KIND_OF[first_kind]), None)
        out += grp if lead is None else [lead] + [t for t in grp if t is not lead]
    return out


def sequence(tasks, a):
    """Send order of the book-major task list.

    official    book-major, as generated.
    interleave  round-robin across books.
    revisit     every book's first half in book order, then every book's second half.
    lagged      rounds r = 0, 1, ...: round r opens with the FIRST request of book r (while there is one), then, for
                d = K, K+1, ... (newest first), book r-d sends its next C not yet sent follow-ups (K = --lag,
                C = --lag-chunk). A book's follow-ups therefore start after K further books have opened and arrive
                behind the cold first request of another book. K=1, C=2, books A B C ...:
                  A0 | B0 A1 A2 | C0 B1 B2 A3 A4 | D0 C1 C2 B3 B4 A5 | ...
                Rounds go on without a first request until every follow-up is sent.
    shuffle     seeded permutation of all requests (seed "<seed>:order"); --first-kind has no effect on it.
    """
    order = a.order
    if order == "interleave":
        by = by_book(tasks)
        return [t for grp in zip(*by.values()) for t in grp] if by else []
    if order == "revisit":
        # every book's first half (summary + early questions) in book order, then every book's second half:
        # a book is revisited after the others were served (stresses GPU eviction / the host KV tier)
        halves = [(g[: (len(g) + 1) // 2], g[(len(g) + 1) // 2:]) for g in by_book(tasks).values()]
        return [t for h, _ in halves for t in h] + [t for _, h in halves for t in h]
    if order == "lagged":
        lag, chunk = getattr(a, "lag", 1), getattr(a, "lag_chunk", 2)
        if lag < 0 or chunk < 1:
            raise SystemExit("--lag must be >= 0 and --lag-chunk >= 1")
        groups = list(by_book(tasks).values())
        rest = [collections.deque(g[1:]) for g in groups]
        out, r = [], 0
        while r < len(groups) or any(rest):
            if r < len(groups):
                out.append(groups[r][0])
            for b in range(min(r - lag, len(groups) - 1), -1, -1):
                out += [rest[b].popleft() for _ in range(min(chunk, len(rest[b])))]
            r += 1
        return out
    if order == "shuffle":
        tasks = list(tasks)
        random.Random(f"{a.seed}:order").shuffle(tasks)
        return tasks
    return tasks


def family_book_rate(a, n, n_books):
    rate = getattr(a, "book_rate", None) or (a.rate * n_books / n if n else a.rate)
    if not rate > 0:
        raise SystemExit("family needs --book-rate > 0 (or --rate > 0)")
    return rate


def arrival_offsets(tasks, a):
    """Arrival offset (s) of every task, in list order. Seeds: "<seed>:arrival" for the gaps of the base process
    (requests, epochs or books), "<seed>:arrival:burst" / ":within" for what a variant adds, so `mmpp --burst-prob 0`
    is exactly the poisson trace.

    poisson  exponential gaps at --rate (as the official client).
    burst    --burst requests at once, the bursts --burst / --rate seconds apart.
    closed   no schedule: --concurrency workers send back to back.
    mmpp     the "mixed arrival" of T6, a compound (batch) Poisson process: epochs with exponential gaps; with
             probability --burst-prob an epoch brings --burst requests, the first at the epoch and the others
             uniformly within --burst-spread seconds after it, otherwise one request. The epoch rate is
             --rate / (1 + P (K - 1)), so --rate stays the mean REQUEST rate.
    onoff    Poisson at --rate-high during [0, S), at --rate-low during [S, 2S), ... (S = --phase-s; the high phase
             comes first; mean rate (RH + RL) / 2). Exact: a gap that crosses a phase boundary is redrawn from the
             boundary at the next phase's rate (memorylessness).
    family   the first request of each book (books in the order of their first task) arrives by a Poisson process
             at --book-rate books/s (default: --rate / mean requests per book, so --rate stays the mean request
             rate); the book's other requests follow --within-gap seconds apart (`--within-jitter exp`: exponential
             gaps with that mean). G = 0: a book's requests at once; small G: while the book's prefill is running;
             large G: after its prefix is cached.
    """
    rng = random.Random(f"{a.seed}:arrival")
    n, t, out = len(tasks), 0.0, []
    if a.arrival == "poisson":
        for _ in tasks:
            t += rng.expovariate(a.rate)
            out.append(t)
    elif a.arrival == "burst":
        for seq in range(n):
            if seq % a.burst == 0 and seq:
                t += a.burst / a.rate
            out.append(t)
    elif a.arrival == "mmpp":
        if not (a.rate > 0 and a.burst >= 1 and 0.0 <= a.burst_prob <= 1.0 and a.burst_spread >= 0):
            raise SystemExit("mmpp needs --rate > 0, --burst >= 1, 0 <= --burst-prob <= 1, --burst-spread >= 0")
        epoch_rate = a.rate / (1.0 + a.burst_prob * (a.burst - 1))
        brng = random.Random(f"{a.seed}:arrival:burst")
        while len(out) < n:
            t += rng.expovariate(epoch_rate)
            k = min(a.burst, n - len(out)) if brng.random() < a.burst_prob else 1
            out += [t] + sorted(t + brng.uniform(0.0, a.burst_spread) for _ in range(k - 1))
    elif a.arrival == "onoff":
        if not (min(a.rate_high, a.rate_low) >= 0 and max(a.rate_high, a.rate_low) > 0 and a.phase_s > 0):
            raise SystemExit("onoff needs --rate-high / --rate-low >= 0 (one of them > 0) and --phase-s > 0")
        phase = 0
        while len(out) < n:
            rate, end = (a.rate_high if phase % 2 == 0 else a.rate_low), (phase + 1) * a.phase_s
            gap = rng.expovariate(rate) if rate > 0 else math.inf
            if t + gap >= end:
                t, phase = end, phase + 1
                continue
            t += gap
            out.append(t)
    elif a.arrival == "family":
        if a.within_gap < 0:
            raise SystemExit("--within-gap must be >= 0")
        members = collections.defaultdict(list)
        for i, task in enumerate(tasks):
            members[task["ref"]].append(i)
        book_rate = family_book_rate(a, n, len(members))
        jrng = random.Random(f"{a.seed}:arrival:within")
        out = [0.0] * n
        for idx in members.values():
            t += rng.expovariate(book_rate)
            u = t
            for j, i in enumerate(idx):
                if j:
                    u += jrng.expovariate(1.0 / a.within_gap) if (a.within_jitter == "exp" and a.within_gap > 0) \
                        else a.within_gap
                out[i] = u
    else:                                    # closed
        out = [0.0] * n
    return out


def offered_load(a, reqs):
    """What the run offers, for result tables: a label, the nominal mean request rate of the process (None where the
    process has none: one burst, closed loop) and the rate of the drawn trace."""
    n = len(reqs)
    nominal = None
    if a.arrival == "poisson":
        nominal, label = a.rate, f"poisson {a.rate:g} req/s"
    elif a.arrival == "burst":
        nominal = a.rate if n > a.burst else None
        label = f"bursts of {a.burst} at {a.rate:g} req/s" if n > a.burst else f"one burst of {n} at t=0"
    elif a.arrival == "mmpp":
        nominal = a.rate
        label = f"mmpp {a.rate:g} req/s (bursts of {a.burst} w.p. {a.burst_prob:g} within {a.burst_spread:g} s)"
    elif a.arrival == "onoff":
        nominal = (a.rate_high + a.rate_low) / 2
        label = f"onoff {a.rate_high:g} / {a.rate_low:g} req/s in {a.phase_s:g} s phases (mean {nominal:g})"
    elif a.arrival == "family":
        books = len({r["ref"] for r in reqs})
        rb = family_book_rate(a, n, books) if n else 0.0
        nominal = rb * n / books if books else None
        label = (f"family {rb:.4g} books/s, siblings {a.within_gap:g} s apart ({a.within_jitter}), "
                 f"mean {nominal or 0:.3g} req/s")
    else:
        label = f"closed loop, concurrency {a.concurrency}"
    span = (reqs[-1]["offset"] - reqs[0]["offset"]) if n > 1 else 0.0
    return {"arrival": a.arrival, "label": label, "nominal_rps": None if nominal is None else round(nominal, 6),
            "trace_rps": round((n - 1) / span, 6) if span > 0 else None, "arrival_window_s": round(span, 3)}


def build(tok, a):
    g = lambda k, d=None: getattr(a, k, d)   # noqa: E731  callers pass namespaces without the newer options
    official = g("tasks", "seeded") == "official-sample"
    if official:
        tasks = official_sample_tasks(tok, a)
        books = list(dict.fromkeys(t["ref"] for t in tasks))
    elif g("fake_tasks"):
        books = list(range(9001, 9001 + a.fake_tasks))
        tasks = fake_generate(a, books)
    else:
        books = pick_books(books_spec(a), a.seed)
        tasks = []
        for b in books:  # generate per book so one unusable book doesn't kill the set
            try:
                tasks += sw.generate(tok, random.Random(f"{a.seed}:gen:{b}"), [b], a.max_tokens, a.short_max_tokens,
                                     a.next_per_book, a.blank_per_book)
            except (ValueError, SystemExit) as e:
                print(f"[loadgen] skip book {b}: {e}", flush=True)
    if official:
        assign_ids(tasks)                    # the official client's ids: before any filter
    if a.kinds:
        keep = set(a.kinds.split(","))
        tasks = [t for t in tasks if t["kind"] in keep]
    if a.max_input_tokens:
        dropped = [t for t in tasks if t["input_tokens"] + t["max_tokens"] > a.max_input_tokens]
        tasks = [t for t in tasks if t["input_tokens"] + t["max_tokens"] <= a.max_input_tokens]
        if dropped:
            print(f"[loadgen] dropped {len(dropped)} tasks longer than {a.max_input_tokens} (prompt+max_tokens)", flush=True)
    if not official:
        # seeded task sets count the ids after the two filters above, as they always did (existing results), and
        # before any reordering: the orders that existed before 2026-12-10 keep a book's requests in generated
        # order, so this is what their send-order count gave, and the newer orders cannot move an id
        assign_ids(tasks)
    if g("one_per_book"):
        tasks = one_per_book(tasks, a.one_per_book)
    if g("first_kind", "sum") != "sum":
        tasks = open_with(tasks, a.first_kind)
    tasks = sequence(tasks, a)
    if a.limit:
        tasks = tasks[: a.limit]
    offsets = arrival_offsets(tasks, a)
    # the sender walks the list and sleeps until each offset, so the list must be in arrival order (a no-op for
    # poisson / burst / closed; family and overlapping mmpp bursts need it). Ties keep the --order sequence.
    order = sorted(range(len(tasks)), key=lambda i: (offsets[i], i))
    reqs = []
    for seq, i in enumerate(order):
        task = tasks[i]
        reqs.append({**task, "stage": "extended", "seq": seq,
                     "offset": offsets[i], "sent": None, "first_token": None, "done": None, "output": "", "error": None,
                     "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest()})
    return books, reqs


async def run(a, reqs):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0)) as s:
        async with s.get(f"{a.base_url}/v1/models") as resp:
            resp.raise_for_status()
        start = time.perf_counter()
        if a.arrival == "closed":
            q = list(reqs)

            async def worker():
                while q:
                    await bench.send_request(s, a.base_url, a.model, q.pop(0))
            await asyncio.gather(*[worker() for _ in range(a.concurrency)])
        else:
            tasks = []
            for r in reqs:
                await asyncio.sleep(max(0.0, start + r["offset"] - time.perf_counter()))
                tasks.append(asyncio.create_task(bench.send_request(s, a.base_url, a.model, r)))
            await asyncio.gather(*tasks)
    return start


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", help="required unless --dry-run")
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", help="required unless --fake-tasks")
    ap.add_argument("--out", help="required unless --list-scenarios")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--tasks", choices=["seeded", "official-sample"], default="seeded",
                    help="official-sample: the official client's 60 tasks and ids (reuses the sample's references)")
    ap.add_argument("--books", help="default heldout:10 (official with --tasks official-sample)")
    ap.add_argument("--fake-tasks", type=int, metavar="N_BOOKS",
                    help="N synthetic books instead of generated ones (no tokenizer, no dataset); only with --dry-run")
    ap.add_argument("--arrival", choices=["poisson", "burst", "closed", "mmpp", "onoff", "family"], default="poisson")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--burst", type=int, default=6)
    ap.add_argument("--burst-prob", type=float, default=0.2, help="mmpp: probability that an epoch is a burst")
    ap.add_argument("--burst-spread", type=float, default=2.0, help="mmpp: a burst's requests arrive within this (s)")
    ap.add_argument("--rate-high", type=float, default=0.16, help="onoff: rate of the even phases (req/s)")
    ap.add_argument("--rate-low", type=float, default=0.04, help="onoff: rate of the odd phases (req/s)")
    ap.add_argument("--phase-s", type=float, default=60.0, help="onoff: phase length (s)")
    ap.add_argument("--book-rate", type=float, help="family: books/s (default --rate / mean requests per book)")
    ap.add_argument("--within-gap", type=float, default=0.0, help="family: seconds between a book's requests")
    ap.add_argument("--within-jitter", choices=["fixed", "exp"], default="fixed")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--order", choices=["official", "interleave", "revisit", "lagged", "shuffle"], default="official")
    ap.add_argument("--lag", type=int, default=1, help="lagged: books that open before a book's follow-ups start")
    ap.add_argument("--lag-chunk", type=int, default=2, help="lagged: follow-ups a book sends per round")
    ap.add_argument("--first-kind", choices=sorted(KIND_OF), default="sum", help="the kind that opens each book")
    ap.add_argument("--one-per-book", choices=sorted(KIND_OF) + ["mixed"], help="exactly one request per book")
    ap.add_argument("--max-tokens", type=int, default=bench.MAX_TOKENS)
    ap.add_argument("--short-max-tokens", type=int, default=bench.SHORT_MAX_TOKENS)
    ap.add_argument("--next-per-book", type=int, default=bench.NEXT_PER_BOOK)
    ap.add_argument("--blank-per-book", type=int, default=bench.BLANK_PER_BOOK)
    ap.add_argument("--kinds", help="keep only these task kinds: en_sum, en_sum_next, en_sum_blank (comma-separated)")
    ap.add_argument("--max-input-tokens", type=int, default=262144)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="keep only these request ids (comma-separated), after the seeded build")
    ap.add_argument("--id-prefix", help="keep only ids containing this substring per comma item, e.g. /134/")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), help="preset of docs/evaluation_protocol.md (T1-T10)")
    ap.add_argument("--list-scenarios", action="store_true")
    ap.add_argument("--class", dest="workload_class", choices=["release", "capacity"],
                    help="label of the run in trace.json (default: the preset's class)")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def parse_args(argv=None):
    """--scenario NAME puts the preset's arguments in front of the explicit ones: argparse keeps the last value of
    a repeated option, so every explicit argument overrides the preset. a.scenario_info records the preset, its
    class and which of its arguments were overridden (a modified preset is not the preset any more)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = parser()
    a = ap.parse_args(argv)
    a.scenario_info = None
    if a.list_scenarios or not a.scenario:
        return a
    tier, cls, preset, what = SCENARIOS[a.scenario]
    if preset is None:
        ap.error(f"{a.scenario} is the official client, not a loadgen workload: scripts/run_bench.sh IMAGE OUT official")
    a = ap.parse_args(shlex.split(preset) + argv)
    # what the preset itself sets (also where that equals the parser's default): parse it over a marker default
    unset, marked = object(), parser()
    marked.set_defaults(**{k: unset for k in vars(a)})
    base = {k: v for k, v in vars(marked.parse_args(shlex.split(preset))).items() if v is not unset}
    overrides = {k: [v, getattr(a, k)] for k, v in base.items() if getattr(a, k) != v}
    a.scenario_info = {"name": a.scenario, "tier": tier, "class": cls, "what": what, "arguments": preset,
                       "references": "official sample" if OS in preset else "own", "overrides": overrides}
    a.workload_class = a.workload_class or cls
    print(f"[loadgen] scenario {a.scenario} ({tier}, {cls}): {preset}", flush=True)
    if overrides:
        print("[loadgen] preset arguments overridden: "
              + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in overrides.items())
              + f" (class stays '{a.workload_class}' unless --class says otherwise)", flush=True)
    return a


def list_scenarios():
    """One line per preset: name, tier, class, where its references come from, requests and last arrival of its
    seeded trace, and the exact arguments. Built on synthetic books (no tokenizer): the trace depends on the
    number of books that survive, not on the prompts, and OVERSIZE holds the books known to be dropped for length."""
    ap = parser()
    rows = [("name", "tier", "class", "refs", "requests", "last arrival", "loadgen arguments")]
    for name, (tier, cls, preset, what) in SCENARIOS.items():
        if preset is None:
            rows.append((name, tier, cls, "sample", "60", "554 s", f"({what})"))
            continue
        a = ap.parse_args(shlex.split(preset))
        spec = books_spec(a)
        a.fake_tasks = (len(bench.BOOK_IDS) if spec == "official" else int(spec.split(":")[1])
                        if spec.startswith("heldout:") else len(spec.split(","))) - OVERSIZE.get(name, 0)
        _, reqs = build(None, a)
        rows.append((name, tier, cls, "sample" if OS in preset else "own", str(len(reqs)),
                     f"{reqs[-1]['offset']:.0f} s", f"{preset}   # {what}"))
    w = [max(len(r[i]) for r in rows) for i in range(6)]
    lines = ["  ".join(c.ljust(w[i]) if i < 6 else c for i, c in enumerate(r)) for r in rows]
    return "\n".join(lines + [
        "refs sample: the single-run references of the official sample match by id (--tasks official-sample).",
        f"refs own:    measure them with the preset's task set run sequentially: --scenario NAME {REFERENCE_RUN}"])


def main(argv=None):
    a = parse_args(argv)
    if a.list_scenarios:
        print(list_scenarios())
        return
    if a.fake_tasks and not a.dry_run:
        raise SystemExit("--fake-tasks builds synthetic prompts: only with --dry-run")
    missing = [f for f, need in (("--out", True), ("--tokenizer", not a.fake_tasks), ("--base-url", not a.dry_run))
               if need and not getattr(a, f[2:].replace("-", "_"))]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}")
    a.base_url = (a.base_url or "").rstrip("/")
    a.books = books_spec(a)
    tok = None if a.fake_tasks else AutoTokenizer.from_pretrained(a.tokenizer)
    books, reqs = build(tok, a)
    if a.ids:
        keep = set(a.ids.split(","))
        reqs = [r for r in reqs if r["id"] in keep]
    if a.id_prefix:
        keys = a.id_prefix.split(",")
        reqs = [r for r in reqs if any(k in r["id"] for k in keys)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    offered = offered_load(a, reqs)
    trace = {"config": {k: v for k, v in vars(a).items() if k not in ("base_url", "scenario_info")}, "books": books,
             "scenario": a.scenario_info, "workload_class": a.workload_class, "offered": offered,
             "requests": [{"seq": r["seq"], "id": r["id"], "offset": round(r["offset"], 3), "input_tokens": r["input_tokens"],
                           "max_tokens": r["max_tokens"], "prompt_sha256": r["prompt_sha256"]} for r in reqs]}
    (out / "trace.json").write_text(json.dumps(trace, indent=1))
    print(f"[loadgen] books={books} requests={len(reqs)} input_tokens_sum={sum(r['input_tokens'] for r in reqs)}", flush=True)
    print(f"[loadgen] offered: {offered['label']} | arrival window {offered['arrival_window_s']} s | "
          f"class {a.workload_class or 'not set'}", flush=True)
    if a.dry_run:
        return
    start = asyncio.run(run(a, reqs))
    for r in reqs:
        r["output_tokens"] = len(tok.encode(r["output"], add_special_tokens=False))
        r["score"] = None if r["error"] else sw.score(r["kind"], r["output"], r["gold"])
    st = bench.summarize(reqs, start)
    (out / "summary.json").write_text(json.dumps({"seed": a.seed, "mode": "extended", "stages": {"extended": st},
                                                  "overall": st}, indent=2))
    with open(out / "requests.jsonl", "w") as f:
        for r in reqs:
            # sent_s / done_s (run clock): sustain.py counts the requests in the system from them
            f.write(json.dumps({"stage": r["stage"], "seq": r["seq"], "id": r["id"], "kind": r["kind"], "ref": r["ref"],
                                "gold": r["gold"], "score": r["score"], "input_tokens": r["input_tokens"],
                                "output_tokens": r["output_tokens"],
                                "ttft_s": None if r["first_token"] is None else round(r["first_token"] - r["sent"], 4),
                                "e2e_s": round(r["done"] - r["sent"], 4), "error": r["error"], "output": r["output"],
                                "sent_s": round(r["sent"] - start, 4), "done_s": round(r["done"] - start, 4)},
                               ensure_ascii=False) + "\n")
    bench.write_task_log(out / "tasks.log", reqs, st)
    bench.write_task_json(out / "tasks.json", a.seed, reqs, st)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
