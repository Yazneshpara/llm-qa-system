import json
import random
import re
from collections import defaultdict

from .evaluation import EvalItem
from .rag import IDK_ANSWER

GENERATE_PROMPT = (
    "You write test questions for a question answering system that only knows the user's documents. "
    "You get numbered passages from those documents. "
    "For each passage, write one question a real person might ask that the passage clearly answers, "
    "plus the short correct answer taken only from that passage. Vary the style: some direct, some that need a small inference. "
    "Then write {unanswerable} extra questions on the same topics that none of the passages answer, "
    "the kind of thing a user might plausibly ask but the documents do not cover. "
    "Reply with JSON only, in this shape: "
    '{{"answerable": [{{"passage": 1, "question": "...", "answer": "..."}}], "unanswerable": ["..."]}}'
)

MIN_CHUNK_CHARS = 120


def sample_chunks(chunks, count, seed=None):
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for chunk in chunks:
        if len(chunk.text) >= MIN_CHUNK_CHARS:
            by_source[chunk.source].append(chunk)
    if not by_source:
        by_source = defaultdict(list)
        for chunk in chunks:
            by_source[chunk.source].append(chunk)
    for group in by_source.values():
        rng.shuffle(group)
    picked = []
    sources = sorted(by_source)
    while len(picked) < count and any(by_source.values()):
        for source in sources:
            if by_source[source] and len(picked) < count:
                picked.append(by_source[source].pop())
    return picked


def parse_json(raw):
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(match.group(0) if match else raw)


def generate_eval_items(llm, store, total=10, seed=None):
    if len(store) == 0:
        raise ValueError("Upload at least one document before running a test.")
    total = max(2, total)
    unanswerable = max(1, round(total * 0.2))
    chunks = sample_chunks(store.chunks, total - unanswerable, seed)
    passages = "\n\n".join(f"Passage {i} (from {c.source}):\n{c.text}" for i, c in enumerate(chunks, 1))
    raw = llm.complete(GENERATE_PROMPT.format(unanswerable=unanswerable), passages, json_mode=True)
    try:
        data = parse_json(raw)
    except (json.JSONDecodeError, AttributeError) as exc:
        raise ValueError("The model did not return usable test questions. Please try again.") from exc

    items = []
    for row in data.get("answerable") or []:
        try:
            chunk = chunks[int(row["passage"]) - 1]
            question, answer = str(row["question"]).strip(), str(row["answer"]).strip()
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        if question and answer:
            items.append(EvalItem(f"q{len(items) + 1}", question, answer, chunk.source))
    for question in data.get("unanswerable") or []:
        question = str(question).strip()
        if question:
            items.append(EvalItem(f"q{len(items) + 1}", question, IDK_ANSWER, None))
    if not items:
        raise ValueError("The model did not return usable test questions. Please try again.")
    return items
