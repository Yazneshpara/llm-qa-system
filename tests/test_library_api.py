import json
import time

import pytest
from conftest import FakeEmbedder
from fastapi.testclient import TestClient
from helpers import make_pdf

import api


class SmartChat:
    def __init__(self):
        self.calls = []

    def complete(self, system, user, json_mode=False):
        self.calls.append(system)
        if "write test questions" in system:
            return json.dumps(
                {
                    "answerable": [{"passage": 1, "question": "When was the bridge finished?", "answer": "In 1932."}],
                    "unanswerable": ["Who painted the bridge?"],
                }
            )
        if "check answers for hallucinations" in system:
            return json.dumps({"faithfulness": 5, "unsupported_claims": [], "reason": "supported"})
        if json_mode:
            return json.dumps({"correctness": 5, "faithfulness": 5, "reason": "matches"})
        if "bridge finished" in user.split("Question:")[-1]:
            return "The bridge was finished in 1932. [bridge.md]"
        return "I don't know based on the provided documents."


@pytest.fixture
def client(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    monkeypatch.setenv("QA_DOCS_DIR", str(docs))
    monkeypatch.setenv("QA_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("QA_CHUNK_SIZE", "300")
    monkeypatch.setenv("QA_CHUNK_OVERLAP", "50")
    embedder = FakeEmbedder()
    monkeypatch.setattr(api, "make_embedder", lambda settings: embedder)
    monkeypatch.setattr(api, "make_chat", lambda settings, model: SmartChat())
    api.jobs.clear()
    with TestClient(api.app) as c:
        yield c


BRIDGE = b"# Bridge History\n\n## Construction\n\nThe harbour bridge was finished in 1932 after eight years of work. " * 3


def upload(client, *files):
    return client.post("/documents", files=[("files", f) for f in files])


def test_starts_empty_and_refuses_to_answer(client):
    assert client.get("/documents").json()["documents"] == []
    assert client.get("/ready").status_code == 200
    body = client.post("/ask", json={"question": "When was the bridge finished?"}).json()
    assert body["answer"] == "I don't know based on the provided documents."


def test_upload_then_ask_then_delete(client):
    response = upload(client, ("bridge.md", BRIDGE, "text/markdown"))
    assert response.status_code == 200
    body = response.json()
    assert body["added"] == ["bridge.md"]
    assert body["documents"][0]["name"] == "bridge.md" and body["documents"][0]["chunks"] > 0

    answer = client.post("/ask", json={"question": "When was the bridge finished?"}).json()
    assert "1932" in answer["answer"]
    assert answer["sources"][0]["source"] == "bridge.md"

    check = client.post(
        "/check",
        json={"question": "When?", "answer": answer["answer"], "source_ids": [s["id"] for s in answer["sources"]]},
    ).json()
    assert check["verdict"] == "grounded"

    assert client.delete("/documents/bridge.md").json()["documents"] == []
    assert client.get("/health").json()["chunks"] == 0


def test_upload_pdf(client, tmp_path):
    pdf = make_pdf(tmp_path / "facts.pdf", "The museum opens at nine in the morning")
    body = upload(client, ("facts.pdf", pdf.read_bytes(), "application/pdf")).json()
    assert body["added"] == ["facts.pdf"]


def test_bad_uploads_are_rejected_with_reasons(client):
    response = upload(
        client,
        ("tool.exe", b"MZ", "application/octet-stream"),
        ("empty.txt", b"   ", "text/plain"),
        ("broken.pdf", b"garbage", "application/pdf"),
    )
    assert response.status_code == 400
    errors = {e["name"]: e["error"] for e in response.json()["errors"]}
    assert "supported" in errors["tool.exe"]
    assert "No text" in errors["empty.txt"]
    assert "Could not read" in errors["broken.pdf"]


def test_mixed_upload_keeps_good_files(client):
    response = upload(client, ("bridge.md", BRIDGE, "text/markdown"), ("tool.exe", b"MZ", "application/octet-stream"))
    assert response.status_code == 200
    assert response.json()["added"] == ["bridge.md"]
    assert len(response.json()["errors"]) == 1


def test_path_traversal_is_blocked(client, tmp_path):
    upload(client, ("../../escape.md", b"sneaky text here", "text/markdown"))
    assert not (tmp_path / "escape.md").exists()
    assert (tmp_path / "docs" / "escape.md").exists()
    assert client.delete("/documents/..%2Fsecret.md").status_code == 404
    assert client.delete("/documents/missing.md").status_code == 404


def test_evaluation_run_on_uploaded_documents(client):
    upload(client, ("bridge.md", BRIDGE, "text/markdown"))
    job = client.post("/evaluations", json={"questions": 4}).json()
    for _ in range(100):
        job = client.get(f"/evaluations/{job['id']}").json()
        if job["status"] != "running":
            break
        time.sleep(0.02)
    assert job["status"] == "finished", job["error"]
    assert job["summary"]["n_items"] == 2
    assert job["summary"]["pass_rate"] == 1.0
    assert {i["answerable"] for i in job["items"]} == {True, False}


def test_evaluation_needs_documents(client):
    assert client.post("/evaluations", json={"questions": 4}).status_code == 400


def test_unknown_evaluation(client):
    assert client.get("/evaluations/nope").status_code == 404
