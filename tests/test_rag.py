import pytest
from conftest import FakeChat

from qa.config import Settings
from qa.rag import IDK_ANSWER, QAPipeline, build_index, load_pipeline
from qa.store import VectorStore


def settings_for(tmp_path, docs_dir):
    return Settings(
        docs_dir=docs_dir,
        index_dir=tmp_path / "index",
        embed_model="fake-embed",
        chunk_size=200,
        chunk_overlap=20,
        top_k=1,
    )


def test_build_index_saves_all_documents(tmp_path, docs_dir, embedder):
    store = build_index(settings_for(tmp_path, docs_dir), embedder)
    assert {c.source for c in store.chunks} == {"pets.md", "space.txt"}
    assert len(VectorStore.load(tmp_path / "index")) == len(store)


def test_ask_retrieves_relevant_chunk_and_sends_it_to_llm(tmp_path, docs_dir, embedder):
    store = build_index(settings_for(tmp_path, docs_dir), embedder)
    llm = FakeChat("Mars has two moons [space.txt].")
    answer = QAPipeline(store, embedder, llm, top_k=1).ask("How many moons does Mars have?")

    assert answer.text == "Mars has two moons [space.txt]."
    assert answer.source_names == ["space.txt"]
    prompt = llm.calls[0]["user"]
    assert "Phobos" in prompt and "How many moons does Mars have?" in prompt
    assert "only the context" in llm.calls[0]["system"]


def test_ask_with_no_results_abstains_without_calling_llm(embedder):
    import numpy as np

    store = VectorStore([], np.zeros((0, 256)))
    llm = FakeChat()
    answer = QAPipeline(store, embedder, llm).ask("anything?")
    assert answer.text == IDK_ANSWER
    assert llm.calls == []


def test_min_score_filters_weak_matches(tmp_path, docs_dir, embedder):
    store = build_index(settings_for(tmp_path, docs_dir), embedder)
    pipeline = QAPipeline(store, embedder, FakeChat(), top_k=2, min_score=0.99)
    assert pipeline.retrieve("completely unrelated quantum banana") == []


def test_blank_question_rejected(tmp_path, docs_dir, embedder):
    store = build_index(settings_for(tmp_path, docs_dir), embedder)
    with pytest.raises(ValueError):
        QAPipeline(store, embedder, FakeChat()).ask("   ")


def test_load_pipeline_rejects_embed_model_mismatch(tmp_path, docs_dir, embedder):
    settings = settings_for(tmp_path, docs_dir)
    build_index(settings, embedder)
    other = Settings(index_dir=settings.index_dir, embed_model="another-model")
    with pytest.raises(RuntimeError, match="ingest"):
        load_pipeline(other, embedder=embedder, llm=FakeChat())


def test_answer_to_dict_is_json_friendly(tmp_path, docs_dir, embedder):
    import json

    store = build_index(settings_for(tmp_path, docs_dir), embedder)
    answer = QAPipeline(store, embedder, FakeChat("ok"), top_k=2).ask("cats sleep")
    data = answer.to_dict()
    json.dumps(data)
    assert data["sources"][0]["source"] == "pets.md"


class CountingEmbedder:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return self.inner.embed(texts)


def test_ensure_index_only_rebuilds_when_documents_change(tmp_path, docs_dir, embedder):
    from qa.rag import ensure_index

    settings = settings_for(tmp_path, docs_dir)
    counting = CountingEmbedder(embedder)

    store, rebuilt = ensure_index(settings, counting)
    assert rebuilt and counting.calls == 1

    store, rebuilt = ensure_index(settings, counting)
    assert not rebuilt and counting.calls == 1

    (docs_dir / "pets.md").write_text("Cats sleep a lot. Parrots can talk.")
    store, rebuilt = ensure_index(settings, counting)
    assert rebuilt and counting.calls == 2
    assert any("Parrots" in c.text for c in store.chunks)


def test_reindex_only_embeds_new_text(tmp_path, docs_dir, embedder):
    from qa.rag import ensure_index

    settings = settings_for(tmp_path, docs_dir)
    seen = []

    class Recording:
        def embed(self, texts):
            seen.append(list(texts))
            return embedder.embed(texts)

    ensure_index(settings, Recording())
    (docs_dir / "new.md").write_text("Saturn has rings made of ice.")
    store, rebuilt = ensure_index(settings, Recording())
    assert rebuilt
    assert seen[1] == ["Saturn has rings made of ice."]
    assert len(store) == 3


def test_empty_library_gives_empty_index(tmp_path, embedder):
    from qa.rag import ensure_index

    empty = tmp_path / "empty"
    empty.mkdir()
    store, _ = ensure_index(settings_for(tmp_path, empty), embedder)
    assert len(store) == 0
    answer = QAPipeline(store, embedder, FakeChat()).ask("anything?")
    assert answer.text == IDK_ANSWER
