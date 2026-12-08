import json

import pytest
from conftest import FakeChat

from qa.autotest import generate_eval_items, sample_chunks
from qa.checks import check_grounding, verdict_for
from qa.chunking import Chunk
from qa.store import SearchResult, VectorStore

RESULTS = [SearchResult(Chunk("a.md#0", "a.md", "Mars has two moons."), 0.9)]


def test_grounded_answer():
    judge = FakeChat(json.dumps({"faithfulness": 5, "unsupported_claims": [], "reason": "all supported"}))
    result = check_grounding(judge, "moons?", "Mars has two moons.", RESULTS)
    assert result["verdict"] == "grounded"
    assert "Mars has two moons." in judge.calls[0]["user"]


def test_hallucinated_answer_lists_claims():
    judge = FakeChat(json.dumps({"faithfulness": 2, "unsupported_claims": ["Mars has rings"], "reason": "invented"}))
    result = check_grounding(judge, "moons?", "Mars has two moons and rings.", RESULTS)
    assert result["verdict"] == "unsupported"
    assert result["unsupported_claims"] == ["Mars has rings"]


def test_abstention_skips_the_judge():
    judge = FakeChat()
    result = check_grounding(judge, "q", "I don't know based on the provided documents.", RESULTS)
    assert result["verdict"] == "abstained" and judge.calls == []


def test_answer_without_sources_is_unsupported():
    assert check_grounding(FakeChat(), "q", "Something", [])["verdict"] == "unsupported"


def test_unreadable_judge_reply():
    assert check_grounding(FakeChat("nope"), "q", "a", RESULTS)["verdict"] == "unknown"


@pytest.mark.parametrize("score,verdict", [(5, "grounded"), (4, "partly_supported"), (3, "partly_supported"), (2, "unsupported"), (None, "unknown")])
def test_verdict_for(score, verdict):
    assert verdict_for(score) == verdict


def make_store(texts_by_source):
    chunks = [Chunk(f"{s}#{i}", s, t) for s, texts in texts_by_source.items() for i, t in enumerate(texts)]
    import numpy as np

    return VectorStore(chunks, np.ones((len(chunks), 2)))


def test_sample_chunks_spreads_across_documents():
    store = make_store({"a.md": ["x" * 200] * 5, "b.md": ["y" * 200] * 5, "c.md": ["z" * 200] * 5})
    picked = sample_chunks(store.chunks, 6, seed=1)
    assert sorted(c.source for c in picked) == ["a.md", "a.md", "b.md", "b.md", "c.md", "c.md"]


def test_generate_eval_items():
    store = make_store({"a.md": ["Mars has two moons named Phobos and Deimos. " * 4], "b.md": ["Cats sleep sixteen hours. " * 6]})
    reply = {
        "answerable": [
            {"passage": 1, "question": "How many moons?", "answer": "Two"},
            {"passage": 9, "question": "Bad index", "answer": "x"},
            {"question": "Missing passage"},
        ],
        "unanswerable": ["What colour is Mars at night?", ""],
    }
    items = generate_eval_items(FakeChat(json.dumps(reply)), store, total=3, seed=0)
    assert [i.question for i in items] == ["How many moons?", "What colour is Mars at night?"]
    assert items[0].source in {"a.md", "b.md"}
    assert items[1].source is None


def test_generate_eval_items_needs_documents():
    import numpy as np

    with pytest.raises(ValueError, match="Upload"):
        generate_eval_items(FakeChat(), VectorStore([], np.zeros((0, 2))))


def test_generate_eval_items_bad_reply():
    store = make_store({"a.md": ["text " * 40]})
    with pytest.raises(ValueError, match="try again"):
        generate_eval_items(FakeChat("not json at all"), store)
