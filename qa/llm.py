import numpy as np


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def make_client(client=None):
    if client is not None:
        return client
    from openai import OpenAI

    return OpenAI()


class OpenAIEmbedder:
    def __init__(self, model, client=None, batch_size=100):
        self.model = model
        self.client = make_client(client)
        self.batch_size = batch_size

    def embed(self, texts):
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return normalize(np.array(vectors, dtype=np.float32))


class OpenAIChat:
    def __init__(self, model, client=None, temperature=None):
        self.model = model
        self.client = make_client(client)
        self.temperature = temperature

    def complete(self, system, user, json_mode=False):
        options = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **options,
        )
        return response.choices[0].message.content or ""
