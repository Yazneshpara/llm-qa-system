import hashlib
import re

import numpy as np
import pytest

from qa.llm import normalize

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "how", "what", "do", "i", "can", "my"}


class FakeEmbedder:
    def __init__(self, dim=256):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if word in STOPWORDS:
                    continue
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                out[row, bucket] += 1.0
        return normalize(out)


class FakeChat:
    def __init__(self, *replies):
        self.replies = list(replies) or ["fake answer"]
        self.calls = []

    def complete(self, system, user, json_mode=False):
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        index = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[index]


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def docs_dir(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "pets.md").write_text("Cats sleep sixteen hours a day. Dogs need daily walks outside.")
    (folder / "space.txt").write_text("Mars has two moons named Phobos and Deimos. Jupiter is the largest planet.")
    (folder / "ignored.pdf").write_text("not a supported file")
    return folder
