import numpy as np
import pytest

from qa.chunking import Chunk
from qa.store import VectorStore


def make_store():
    chunks = [Chunk(f"doc#{i}", "doc", f"text {i}") for i in range(3)]
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0.7, 0.7, 0]], dtype=np.float32)
    return VectorStore(chunks, vectors, "test-model")


def test_search_ranks_by_cosine_similarity():
    results = make_store().search(np.array([1.0, 0.1, 0.0]), k=3)
    assert [r.chunk.id for r in results] == ["doc#0", "doc#2", "doc#1"]
    assert results[0].score == pytest.approx(0.995, abs=1e-3)
    assert results[0].score >= results[1].score >= results[2].score


def test_k_larger_than_store_returns_everything():
    assert len(make_store().search(np.array([0, 1.0, 0]), k=10)) == 3


def test_empty_store_returns_nothing():
    store = VectorStore([], np.zeros((0, 3)))
    assert store.search(np.array([1.0, 0, 0]), k=3) == []


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        VectorStore([Chunk("a#0", "a", "x")], np.zeros((2, 3)))


def test_save_and_load_roundtrip(tmp_path):
    store = make_store()
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.chunks == store.chunks
    assert loaded.embed_model == "test-model"
    np.testing.assert_allclose(loaded.vectors, store.vectors)


def test_load_missing_index_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="ingest"):
        VectorStore.load(tmp_path)
