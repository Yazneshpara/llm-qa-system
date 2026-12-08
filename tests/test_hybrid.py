import numpy as np

from qa.chunking import Chunk
from qa.keyword import BM25, tokenize
from qa.store import VectorStore


def test_tokenize_keeps_numbers_together():
    assert tokenize("It costs 0.30 euros, AES 256!") == ["it", "costs", "0.30", "euros", "aes", "256"]


def test_bm25_prefers_rare_matching_terms():
    bm25 = BM25(["the cat sat", "the dog ran", "the linux app"])
    scores = bm25.scores("linux")
    assert scores.argmax() == 2
    assert scores[0] == 0 and scores[1] == 0


def test_bm25_handles_empty_input():
    assert BM25([]).scores("anything").shape == (0,)
    assert BM25(["text"]).scores("").tolist() == [0.0]


def test_hybrid_search_rescues_exact_keyword_matches():
    chunks = [Chunk(f"d#{i}", "d", t) for i, t in enumerate(["general info about plans", "pricing overview", "No Linux desktop app exists"])]
    vectors = np.array([[1, 0], [0.9, 0.1], [0.2, 1]], dtype=np.float32)
    store = VectorStore(chunks, vectors)
    query = np.array([1.0, 0.05])
    assert store.search(query, k=1)[0].chunk.id == "d#0"
    top_two = [r.chunk.id for r in store.hybrid_search(query, "is there a linux app", k=2)]
    assert "d#2" in top_two


def test_hybrid_search_without_keyword_hits_matches_vector_order():
    chunks = [Chunk(f"d#{i}", "d", f"text {i}") for i in range(3)]
    store = VectorStore(chunks, np.eye(3, dtype=np.float32))
    query = np.array([0.1, 1.0, 0.2])
    assert [r.chunk.id for r in store.hybrid_search(query, "zzz", k=3)] == [r.chunk.id for r in store.search(query, k=3)]
