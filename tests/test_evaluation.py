import json

import numpy as np
import pytest
from conftest import FakeChat

from qa.chunking import chunk_documents, load_documents
from qa.evaluation import (
    EvalItem,
    cosine,
    is_abstention,
    judge,
    load_eval_set,
    reciprocal_rank,
    run_evaluation,
    save_report,
)
from qa.rag import QAPipeline
from qa.store import VectorStore


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I don't know based on the provided documents.", True),
        ("I don’t know.", True),
        ("I do not know the answer.", True),
        ("That is not mentioned in the provided context.", True),
        ("Mars has two moons.", False),
        ("Nobody knows why cats sleep so much.", False),
    ],
)
def test_is_abstention(text, expected):
    assert is_abstention(text) is expected


def test_reciprocal_rank():
    assert reciprocal_rank("b", ["a", "b", "c"]) == 0.5
    assert reciprocal_rank("a", ["a"]) == 1.0
    assert reciprocal_rank("z", ["a", "b"]) == 0.0


def test_cosine():
    assert cosine(np.array([1, 0]), np.array([1, 0])) == pytest.approx(1.0)
    assert cosine(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    assert cosine(np.zeros(2), np.array([1, 0])) == 0.0


def test_judge_parses_and_clamps_scores():
    llm = FakeChat('Sure! {"correctness": 9, "faithfulness": "4", "reason": "fine"}')
    assert judge(llm, "q", "ref", "ctx", "ans") == (5, 4, "fine")
    assert llm.calls[0]["json_mode"] is True


def test_judge_handles_garbage():
    correctness, faithfulness, reason = judge(FakeChat("not json"), "q", "ref", "ctx", "ans")
    assert correctness is None and faithfulness is None
    assert "unparseable" in reason


def test_load_eval_set(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text(
        '{"id": "a", "question": "q1", "reference_answer": "r1", "source": "x.md"}\n'
        "\n// comment line\n"
        '{"question": "q2", "reference_answer": "r2", "source": null}\n'
    )
    items = load_eval_set(path)
    assert [i.id for i in items] == ["a", "4"]
    assert items[0].answerable and not items[1].answerable


def test_load_empty_eval_set(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text("\n")
    with pytest.raises(ValueError):
        load_eval_set(path)


def test_project_eval_set_is_valid():
    from qa.config import PROJECT_ROOT

    items = load_eval_set(PROJECT_ROOT / "data" / "eval_set.jsonl")
    docs = load_documents(PROJECT_ROOT / "data" / "docs")
    assert len({i.id for i in items}) == len(items), "eval ids must be unique"
    for item in items:
        assert item.source is None or item.source in docs, f"{item.id} points at a missing document"


class RoutingChat(FakeChat):
    def complete(self, system, user, json_mode=False):
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        if json_mode:
            return json.dumps({"correctness": 5, "faithfulness": 5, "reason": "matches"})
        if "moons" in user.split("Question:")[-1]:
            return "Mars has two moons, Phobos and Deimos [space.txt]."
        return "I don't know based on the provided documents."


def test_run_evaluation_end_to_end(tmp_path, docs_dir, embedder):
    chunks = chunk_documents(load_documents(docs_dir), 200, 20)
    store = VectorStore(chunks, embedder.embed([c.text for c in chunks]))
    llm = RoutingChat()
    pipeline = QAPipeline(store, embedder, llm, top_k=1)
    items = [
        EvalItem("1", "How many moons does Mars have?", "Mars has two moons, Phobos and Deimos.", "space.txt"),
        EvalItem("2", "How long do cats sleep?", "Sixteen hours a day.", "pets.md"),
        EvalItem("3", "What is the capital of France?", "I don't know.", None),
    ]

    seen = []
    report = run_evaluation(items, pipeline, llm, embedder, progress=lambda i, n, r: seen.append((i, n)))
    by_id = {r.id: r for r in report.items}

    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert by_id["1"].passed and by_id["1"].retrieval_hit and by_id["1"].answer_similarity > 0.8
    assert not by_id["2"].passed and by_id["2"].abstained
    assert by_id["3"].passed and by_id["3"].abstained and by_id["3"].correctness is None

    s = report.summary
    assert s["n_items"] == 3 and s["n_answerable"] == 2 and s["n_unanswerable"] == 1
    assert s["pass_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["retrieval_hit_rate"] == 1.0
    assert s["abstention_accuracy"] == 1.0
    assert s["false_abstention"] == 0.5

    json_path, md_path = save_report(report, tmp_path / "reports", {"model": "fake"})
    assert json.loads(json_path.read_text())["summary"]["n_items"] == 3
    md = md_path.read_text()
    assert "## Failures" in md and "How long do cats sleep?" in md
