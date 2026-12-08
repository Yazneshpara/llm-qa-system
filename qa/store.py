import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .keyword import BM25
from .llm import normalize

VECTORS_FILE = "vectors.npy"
META_FILE = "chunks.json"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, chunks, vectors, embed_model="", fingerprint=""):
        vectors = np.asarray(vectors, dtype=np.float32)
        if not chunks:
            width = vectors.shape[-1] if vectors.ndim == 2 else 0
            vectors = vectors.reshape(0, width)
        elif len(chunks) != vectors.shape[0]:
            raise ValueError(f"{len(chunks)} chunks but {vectors.shape[0]} vectors")
        self.chunks = list(chunks)
        self.vectors = normalize(vectors) if chunks else vectors
        self.embed_model = embed_model
        self.fingerprint = fingerprint
        self._keyword_index = None

    @property
    def keyword_index(self):
        if self._keyword_index is None:
            self._keyword_index = BM25([c.text for c in self.chunks])
        return self._keyword_index

    def __len__(self):
        return len(self.chunks)

    def search(self, query_vector, k=4):
        if not self.chunks or k <= 0:
            return []
        query = normalize(query_vector)[0]
        scores = self.vectors @ query
        k = min(k, len(self))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in top]

    def hybrid_search(self, query_vector, query_text, k=4, candidates=20, keyword_weight=1.0, rrf_k=60):
        if not self.chunks or k <= 0:
            return []
        similarity = self.vectors @ normalize(query_vector)[0]
        keyword_scores = self.keyword_index.scores(query_text)
        candidates = min(max(candidates, k), len(self))
        by_vector = np.argsort(-similarity)[:candidates]
        by_keyword = [i for i in np.argsort(-keyword_scores)[:candidates] if keyword_scores[i] > 0]
        fused = {}
        for rank, i in enumerate(by_vector):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, i in enumerate(by_keyword):
            fused[i] = fused.get(i, 0.0) + keyword_weight / (rrf_k + rank + 1)
        top = sorted(fused, key=lambda i: (-fused[i], -similarity[i]))[:k]
        return [SearchResult(self.chunks[i], float(similarity[i])) for i in top]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        meta = {
            "embed_model": self.embed_model,
            "fingerprint": self.fingerprint,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        if not (directory / META_FILE).exists():
            raise FileNotFoundError(f"No index found in {directory}. Run python -m qa ingest first.")
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        vectors = np.load(directory / VECTORS_FILE)
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, vectors, meta.get("embed_model", ""), meta.get("fingerprint", ""))

    @property
    def sources(self):
        return sorted({c.source for c in self.chunks})
