import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .chunking import chunk_documents, load_documents
from .store import VectorStore

IDK_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = (
    "You answer questions using only the context passages you are given. "
    "Each passage starts with its source file in square brackets. "
    "When you use a passage, cite its source the same way, for example [handbook.md]. "
    "Keep your answer short, a few sentences at most. "
    f"If the passages do not contain the answer, reply with exactly this sentence: {IDK_ANSWER} "
    "Never use outside knowledge and never guess."
)


@dataclass
class Answer:
    question: str
    text: str
    sources: list = field(default_factory=list)

    @property
    def source_names(self):
        names = []
        for result in self.sources:
            if result.chunk.source not in names:
                names.append(result.chunk.source)
        return names

    def to_dict(self):
        return {
            "question": self.question,
            "answer": self.text,
            "sources": [
                {"id": r.chunk.id, "source": r.chunk.source, "score": round(r.score, 4), "text": r.chunk.text}
                for r in self.sources
            ],
        }


def build_context(results):
    return "\n\n".join(f"[{r.chunk.source}]\n{r.chunk.text}" for r in results)


class QAPipeline:
    def __init__(self, store, embedder, llm, top_k=4, min_score=0.0, hybrid=True):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.hybrid = hybrid

    def retrieve(self, question):
        query_vector = self.embedder.embed([question])
        if self.hybrid:
            results = self.store.hybrid_search(query_vector, question, self.top_k)
        else:
            results = self.store.search(query_vector, self.top_k)
        return [r for r in results if r.score >= self.min_score]

    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        results = self.retrieve(question)
        if not results:
            return Answer(question, IDK_ANSWER, [])
        prompt = f"Context:\n{build_context(results)}\n\nQuestion: {question}"
        text = self.llm.complete(SYSTEM_PROMPT, prompt).strip()
        return Answer(question, text, results)


def docs_fingerprint(docs, settings):
    payload = {
        "docs": docs,
        "embed_model": settings.embed_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def embed_with_cache(chunks, embedder, previous, embed_model):
    known = {}
    if previous is not None and previous.embed_model == embed_model:
        known = {c.text: previous.vectors[i] for i, c in enumerate(previous.chunks)}
    missing = list(dict.fromkeys(c.text for c in chunks if c.text not in known))
    if missing:
        known.update(zip(missing, embedder.embed(missing)))
    if not chunks:
        return np.zeros((0, 0), dtype=np.float32), 0
    return np.array([known[c.text] for c in chunks], dtype=np.float32), len(missing)


def build_index(settings, embedder, docs=None, previous=None):
    docs = docs if docs is not None else load_documents(settings.docs_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    vectors, _ = embed_with_cache(chunks, embedder, previous, settings.embed_model)
    store = VectorStore(chunks, vectors, settings.embed_model, docs_fingerprint(docs, settings))
    store.save(settings.index_dir)
    return store


def ensure_index(settings, embedder):
    docs = load_documents(settings.docs_dir)
    fingerprint = docs_fingerprint(docs, settings)
    previous = None
    try:
        previous = VectorStore.load(settings.index_dir)
        if previous.fingerprint == fingerprint:
            return previous, False
    except FileNotFoundError:
        pass
    return build_index(settings, embedder, docs, previous), True


def load_pipeline(settings, embedder=None, llm=None):
    from .llm import OpenAIChat, OpenAIEmbedder

    store = VectorStore.load(settings.index_dir)
    if store.embed_model and store.embed_model != settings.embed_model:
        raise RuntimeError(
            f"The index was built with {store.embed_model} but QA_EMBED_MODEL is {settings.embed_model}. "
            "Run python -m qa ingest again."
        )
    embedder = embedder or OpenAIEmbedder(settings.embed_model)
    llm = llm or OpenAIChat(settings.chat_model, temperature=settings.temperature)
    return QAPipeline(store, embedder, llm, settings.top_k, hybrid=settings.hybrid)
