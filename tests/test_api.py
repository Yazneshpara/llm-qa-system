import pytest
from conftest import FakeChat
from fastapi.testclient import TestClient

import api
from qa.chunking import chunk_documents, load_documents
from qa.rag import QAPipeline
from qa.store import VectorStore


def make_pipeline(docs_dir, embedder, llm):
    chunks = chunk_documents(load_documents(docs_dir), 200, 20)
    store = VectorStore(chunks, embedder.embed([c.text for c in chunks]))
    return QAPipeline(store, embedder, llm, top_k=1)


@pytest.fixture
def client(docs_dir, embedder, monkeypatch):
    pipeline = make_pipeline(docs_dir, embedder, FakeChat("Cats sleep sixteen hours [pets.md]."))
    monkeypatch.setattr(api, "start_pipeline", lambda settings: pipeline)
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def broken_client(monkeypatch):
    def fail(settings):
        raise RuntimeError("no API key")

    monkeypatch.setattr(api, "start_pipeline", fail)
    with TestClient(api.app) as c:
        yield c


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Ask the Docs" in response.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_health(client):
    body = client.get("/health").json()
    assert body["index_loaded"] is True
    assert body["chunks"] == 2
    assert body["documents"] == ["pets.md", "space.txt"]
    assert body["error"] is None


def test_ready(client):
    assert client.get("/ready").json() == {"ready": True}


def test_ask(client):
    response = client.post("/ask", json={"question": "How long do cats sleep?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Cats sleep sixteen hours [pets.md]."
    assert body["sources"][0]["source"] == "pets.md"


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {}])
def test_ask_rejects_bad_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_startup_failure_is_reported(broken_client):
    assert broken_client.get("/health").json()["error"] == "no API key"
    assert broken_client.get("/ready").status_code == 503
    response = broken_client.post("/ask", json={"question": "hi"})
    assert response.status_code == 503
    assert response.json()["detail"] == "no API key"


def test_model_failure_returns_502(docs_dir, embedder, monkeypatch):
    class BrokenChat:
        def complete(self, system, user, json_mode=False):
            raise ConnectionError("timeout")

    pipeline = make_pipeline(docs_dir, embedder, BrokenChat())
    monkeypatch.setattr(api, "start_pipeline", lambda settings: pipeline)
    with TestClient(api.app) as c:
        response = c.post("/ask", json={"question": "cats?"})
    assert response.status_code == 502
    assert "timeout" in response.json()["detail"]


def test_retries_until_the_index_loads(docs_dir, embedder, monkeypatch):
    import threading

    pipeline = make_pipeline(docs_dir, embedder, FakeChat("ok"))
    attempts = []

    def flaky(settings):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("Connection error.")
        return pipeline

    monkeypatch.setattr(api, "start_pipeline", flaky)
    api.state["settings"] = None
    stop = threading.Event()
    assert api.try_start(None) is False
    assert api.state["error"] == "Connection error."
    api.keep_retrying(None, stop, first_delay=0.01, max_delay=0.02)
    assert len(attempts) == 3
    assert api.state["pipeline"] is pipeline
    assert api.state["error"] is None
    api.state.clear()
