import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .rag import build_context

PASS_THRESHOLD = 4

JUDGE_PROMPT = (
    "You are grading answers from a question answering system. "
    "You will get a question, a reference answer, the context the system retrieved, and the system's answer. "
    "Give two scores from 1 to 5. "
    "Correctness: 5 means the answer fully agrees with the reference, 3 means it is partly right or misses key details, "
    "1 means it is wrong or contradicts the reference. "
    "Faithfulness: 5 means every claim in the answer is supported by the context, 3 means some details are unsupported, "
    "1 means it is mostly made up. "
    "Ignore differences in wording and citation style. "
    'Reply with JSON only, in this shape: {"correctness": 5, "faithfulness": 5, "reason": "one short sentence"}'
)

ABSTAIN_PATTERNS = [
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\bnot (?:mentioned|covered|stated) in the (?:provided )?(?:context|documents)\b",
]


@dataclass
class EvalItem:
    id: str
    question: str
    reference_answer: str
    source: str | None

    @property
    def answerable(self):
        return self.source is not None


@dataclass
class ItemResult:
    id: str
    question: str
    answerable: bool
    expected_source: str | None
    reference_answer: str
    answer: str
    retrieved_sources: list
    retrieval_hit: bool | None
    reciprocal_rank: float | None
    answer_similarity: float | None
    correctness: int | None
    faithfulness: int | None
    judge_reason: str
    abstained: bool
    passed: bool
    latency_s: float


@dataclass
class EvalReport:
    summary: dict
    items: list = field(default_factory=list)

    def to_dict(self):
        return {"summary": self.summary, "items": [asdict(i) for i in self.items]}


def load_eval_set(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            row = json.loads(line)
            items.append(
                EvalItem(
                    id=str(row.get("id", line_no)),
                    question=row["question"],
                    reference_answer=row["reference_answer"],
                    source=row.get("source"),
                )
            )
    if not items:
        raise ValueError(f"Eval set {path} is empty")
    return items


def is_abstention(text):
    text = text.lower().replace("’", "'")
    return any(re.search(pattern, text) for pattern in ABSTAIN_PATTERNS)


def reciprocal_rank(expected, retrieved):
    return 1.0 / (retrieved.index(expected) + 1) if expected in retrieved else 0.0


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def clamp_score(value):
    try:
        return max(1, min(5, int(round(float(value)))))
    except (TypeError, ValueError):
        return None


def judge(llm, question, reference, context, answer):
    prompt = (
        f"Question:\n{question}\n\nReference answer:\n{reference}\n\n"
        f"Retrieved context:\n{context or '(none)'}\n\nSystem answer:\n{answer}"
    )
    raw = llm.complete(JUDGE_PROMPT, prompt, json_mode=True)
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
    except (json.JSONDecodeError, AttributeError):
        return None, None, f"judge returned unparseable output: {raw[:200]!r}"
    return clamp_score(data.get("correctness")), clamp_score(data.get("faithfulness")), str(data.get("reason", ""))


def evaluate_item(item, pipeline, judge_llm, embedder):
    start = time.perf_counter()
    answer = pipeline.ask(item.question)
    latency = time.perf_counter() - start

    retrieved = answer.source_names
    abstained = is_abstention(answer.text)

    if item.answerable:
        rr = reciprocal_rank(item.source, retrieved)
        hit = rr > 0
        vectors = embedder.embed([answer.text, item.reference_answer])
        similarity = round(cosine(vectors[0], vectors[1]), 4)
        correctness, faithfulness, reason = judge(
            judge_llm, item.question, item.reference_answer, build_context(answer.sources), answer.text
        )
        passed = (
            not abstained
            and correctness is not None
            and faithfulness is not None
            and correctness >= PASS_THRESHOLD
            and faithfulness >= PASS_THRESHOLD
        )
    else:
        rr = hit = similarity = correctness = faithfulness = None
        reason = "correctly said it did not know" if abstained else "answered a question the documents cannot answer"
        passed = abstained

    return ItemResult(
        id=item.id,
        question=item.question,
        answerable=item.answerable,
        expected_source=item.source,
        reference_answer=item.reference_answer,
        answer=answer.text,
        retrieved_sources=retrieved,
        retrieval_hit=hit,
        reciprocal_rank=rr,
        answer_similarity=similarity,
        correctness=correctness,
        faithfulness=faithfulness,
        judge_reason=reason,
        abstained=abstained,
        passed=passed,
        latency_s=round(latency, 3),
    )


def mean(values):
    values = [float(v) for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def summarize(results):
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    return {
        "n_items": len(results),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "pass_rate": mean(r.passed for r in results),
        "retrieval_hit_rate": mean(r.retrieval_hit for r in answerable),
        "mrr": mean(r.reciprocal_rank for r in answerable),
        "answer_similarity": mean(r.answer_similarity for r in answerable),
        "correctness": mean(r.correctness for r in answerable),
        "faithfulness": mean(r.faithfulness for r in answerable),
        "abstention_accuracy": mean(r.abstained for r in unanswerable),
        "false_abstention": mean(r.abstained for r in answerable),
        "mean_latency_s": mean(r.latency_s for r in results),
    }


def run_evaluation(items, pipeline, judge_llm, embedder, progress=None):
    results = []
    for i, item in enumerate(items, 1):
        result = evaluate_item(item, pipeline, judge_llm, embedder)
        results.append(result)
        if progress:
            progress(i, len(items), result)
    return EvalReport(summarize(results), results)


def fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def to_markdown(report, meta=None):
    lines = ["# Evaluation report", ""]
    for key, value in (meta or {}).items():
        lines.append(f"{key}: {value}  ")
    lines += ["", "## Summary", ""]
    lines += [f"{key}: {fmt(value)}  " for key, value in report.summary.items()]
    lines += ["", "## Questions", ""]
    for r in report.items:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{status} {r.id}: {r.question} (retrieval hit {fmt(r.retrieval_hit)}, correctness {fmt(r.correctness)}, "
            f"faithfulness {fmt(r.faithfulness)}, similarity {fmt(r.answer_similarity)})  "
        )
    failures = [r for r in report.items if not r.passed]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            lines += [
                f"### {r.id}: {r.question}",
                "",
                f"Expected source: {r.expected_source or 'none, the question is unanswerable'}  ",
                f"Retrieved: {', '.join(r.retrieved_sources) or 'nothing'}  ",
                f"Reference: {r.reference_answer}  ",
                f"Answer: {r.answer}  ",
                f"Judge: {r.judge_reason}",
                "",
            ]
    return "\n".join(lines) + "\n"


def save_report(report, reports_dir, meta=None):
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = reports_dir / f"eval_{stamp}.json"
    md_path = reports_dir / f"eval_{stamp}.md"
    json_path.write_text(json.dumps({"meta": meta or {}, **report.to_dict()}, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report, meta), encoding="utf-8")
    return json_path, md_path
