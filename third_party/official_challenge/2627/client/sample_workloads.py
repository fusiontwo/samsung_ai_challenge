# NOTE: This workload is a sample. The questions generated here only illustrate the workload format.
# The actual evaluation does not consider using these multiple-choice questions as they are.

import collections
import json
import re

REPO = "xinrongzhang2022/InfiniteBench"
REVISION = "90f0394333616266d9fe85824ceaf505093cbaa5"
DATA_FILE = "longbook_sum_eng.jsonl"

SYSTEM = "You are a careful reader. Answer using only the book provided by the user."
HEAD = "Read the following book. After the book, you will be given a task about it.\n\n{context}\n\n"
SUM_QUERY = "Summarize the book above."
NEXT_RULES = ("Task: next-sentence selection. Below is a passage quoted from the book and four candidate sentences. "
              "Exactly one candidate is the sentence that comes immediately after the passage in the book.\n\n")
NEXT_QUERY = "Which candidate comes immediately after the passage? Output the correct answer in the format \"[Option Letter]. [Exact Option Text]\"."
BLANK_RULES = ("Task: fill in the blank. Below is a sentence quoted from the book with one name replaced by ____. "
               "The name is written in the book exactly as it should fill the blank.\n\n")
BLANK_QUERY = "Which name fills the blank? Answer in the following format: \"The answer is X\""
LENGTH_NOTE = " Keep your answer within {n} tokens."

BOUNDARY = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["”’\']))\s+(?=["“‘\']?[A-Z])')
TITLE_END = re.compile(r'\b(?:Mr|Mrs|Ms|Messrs|Mme|Mlle|Dr|Prof|Rev|Revd|Fr|Sr|St|Capt|Col|Gen|Lt|Lieut|Maj|Sgt|Cpl|Adm|Gov|Sen|Rep|Hon|Pres|Supt|Insp)\.$')
PLAIN = re.compile(r"[A-Za-z0-9 ,;:'\"“”‘’!?.\-—()]+")
NAME = re.compile(r"^[A-Z][a-z]{2,}$")
NOT_NAMES = {"The", "But", "And", "Then", "There", "This", "That", "What", "When", "Where", "Why", "How", "His", "Her",
             "She", "They", "You", "Your", "Our", "Yes", "Now", "Well", "Oh", "Mr", "Mrs", "Miss", "Sir", "Madam", "Lady",
             "Lord", "God", "Heaven", "One", "Not", "For", "With", "All", "Some", "Its", "Their", "Let", "Who", "Here"}


def load_books(ids):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, DATA_FILE, repo_type="dataset", revision=REVISION)
    found = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["id"] in ids:
                    found[row["id"]] = row
                    if len(found) == len(set(ids)):
                        break
    missing = [i for i in ids if i not in found]
    if missing:
        raise SystemExit(f"en_sum: id {missing} not found in the data")
    return [found[i] for i in ids]


def make_chat(tokenizer, user, gold, ref, kind, max_tokens):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {"kind": kind, "prompt": prompt, "gold": gold, "ref": ref, "max_tokens": max_tokens,
            "input_tokens": len(tokenizer.encode(prompt, add_special_tokens=False))}


def split_sentences(text):
    out, starts, start = [], [], 0
    for m in BOUNDARY.finditer(text):
        if TITLE_END.search(text[max(0, m.start() - 10):m.start()]):
            continue
        out.append(text[start:m.start()].strip())
        starts.append(start)
        start = m.end()
    out.append(text[start:].strip())
    starts.append(start)
    return out, starts


def sentences(context):
    raw, starts = split_sentences(context)
    sents = [re.sub(r"\s+", " ", x) for x in raw]
    count = collections.Counter(sents)
    usable = [i for i, s in enumerate(sents)
              if 8 <= len(s.split()) <= 40 and not re.search(r"\n\s*\n", raw[i]) and PLAIN.fullmatch(s) and count[s] == 1]
    return sents, usable, [x / max(len(context), 1) for x in starts]


def slot_kinds(n_next, n_blank, shift):
    keyed = [((k + 0.5) / n_next, 0, "next") for k in range(n_next)] + [((k + 0.5) / n_blank, 1, "blank") for k in range(n_blank)]
    order = [kind for _, _, kind in sorted(keyed)]
    r = shift % len(order)
    return order[r:] + order[:r]


def next_question(rng, sents, usable, limit, region):
    ok = set(usable)
    i = rng.choice([i for i in region if i - 1 in ok and i + 1 in ok] or [i for i in usable if i - 1 in ok and i + 1 in ok])
    g = i + 1
    near = [j for j in region if 5 <= abs(j - g) <= 50]
    if len(near) < 3:
        near = [j for j in region if abs(j - g) >= 5]
    if len(near) < 3:
        near = [j for j in usable if abs(j - g) > 20]
    options = [sents[i + 1]] + [sents[j] for j in rng.sample(near, 3)]
    rng.shuffle(options)
    letter = "ABCD"[options.index(sents[i + 1])]
    body = f"Passage: \"{sents[i - 1]} {sents[i]}\"\n\n" + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", options)) + "\n\n"
    return NEXT_RULES + body + NEXT_QUERY + LENGTH_NOTE.format(n=limit), f"{letter}. {sents[i + 1]}"


def blank_question(rng, context, sents, usable, limit, region, used):
    words = collections.Counter(re.findall(r"\b[A-Z][a-z]{2,}\b", context))
    cands = []
    for i in (region or usable):
        toks = sents[i].split()
        for k, t in enumerate(toks[1:], 1):
            w = t.strip(",;:.!?\"“”‘’'()—-")
            if NAME.match(w) and w not in NOT_NAMES and w not in used and words[w] >= 3 and toks[k - 1][-1:] not in ".!?\"“”":
                cands.append((i, k, w))
    while cands:
        i, k, w = cands.pop(rng.randrange(len(cands)))
        toks = sents[i].split()
        masked = " ".join(toks[:k] + [toks[k].replace(w, "____")] + toks[k + 1:])
        pattern = re.escape(masked).replace("____", r"[A-Z][a-z]+").replace(r"\ ", r"\s+")
        if len(re.findall(pattern, context)) == 1:
            return BLANK_RULES + f"Sentence: \"{masked}\"\n\n" + BLANK_QUERY + LENGTH_NOTE.format(n=limit), f"The answer is {w}"
    raise ValueError("no sentence available to make a fill-in-the-blank question")


def generate(tokenizer, rng, ids, max_tokens, short_max_tokens, next_per_book, blank_per_book):
    items = []
    for b_idx, row in enumerate(load_books(ids)):
        context = row["context"]
        head = HEAD.format(context=context)
        summary = head + SUM_QUERY + LENGTH_NOTE.format(n=max_tokens)
        items.append(make_chat(tokenizer, summary, row["answer"], row["id"], "en_sum", max_tokens))
        sents, usable, depth = sentences(context)
        kinds = slot_kinds(next_per_book, blank_per_book, b_idx)
        q_n = len(kinds)
        regions = [[i for i in usable if min(int(depth[i] * q_n), q_n - 1) == b] for b in range(q_n)]
        nexts, blanks, used = [], [], []
        for b, kind in enumerate(kinds):
            if kind == "next":
                q, gold = next_question(rng, sents, usable, short_max_tokens, regions[b])
                nexts.append(make_chat(tokenizer, head + q, gold, row["id"], "en_sum_next", short_max_tokens))
            else:
                q, gold = blank_question(rng, context, sents, usable, short_max_tokens, regions[b], used)
                used.append(gold)
                blanks.append(make_chat(tokenizer, head + q, gold, row["id"], "en_sum_blank", short_max_tokens))
        items += nexts + blanks
    return items


def score(kind, output, gold):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=False)
    if isinstance(gold, list):
        ret = max(scorer.score(ref, output)["rougeLsum"].fmeasure for ref in gold)
    else:
        ret = scorer.score(gold, output)["rougeLsum"].fmeasure
    return ret
