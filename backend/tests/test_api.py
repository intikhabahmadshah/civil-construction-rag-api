"""Automated tests for the Civil Construction Project Management RAG API (Groq).

These tests run completely offline: TF-IDF cosine retrieval is exercised directly,
while only the external Groq LLM call (`generate`) is monkeypatched.
Run with:  pytest -v   (from inside the backend folder)
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import main  # noqa: E402


def fake_generate(prompt):
    return "FAKE GROQ CIVIL PM ANSWER"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.store, "generate", fake_generate)
    main.store.chunks = []
    main.store.vectors = None
    main.store._vocab = {}
    main.store._idf = None
    with TestClient(main.app) as c:
        yield c


def test_home(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Civil Construction" in r.json()["message"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "groq"
    assert body["documents"] == 5
    assert body["chunks"] > 0


def test_starter_documents_loaded(client):
    titles = {d["title"] for d in client.get("/documents").json()}
    expected = {
        "concrete-and-rebar-qa-qc",
        "site-safety-and-hse-policy",
        "contract-ipc-and-variations",
        "scheduling-rfi-and-site-operations",
        "snag-list-handover-and-closeout",
    }
    assert expected.issubset(titles)


def test_add_document(client):
    r = client.post(
        "/documents",
        json={
            "title": "pile-load-test",
            "text": "Static pile load tests must reach 1.5 times the working load and hold for 24 hours.",
        },
    )
    assert r.status_code == 201
    body = r.json()
    assert body["title"] == "pile-load-test"
    assert body["chunks_added"] == 1


def test_ask_returns_answer_and_sources(client):
    r = client.post(
        "/ask",
        json={
            "question": "What is the minimum wet curing duration for OPC concrete and formwork stripping times?",
            "top_k": 3,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "FAKE GROQ CIVIL PM ANSWER"
    assert len(body["sources"]) == 3
    assert body["sources"][0]["title"] == "concrete-and-rebar-qa-qc"


def test_ask_out_of_scope_returns_refusal(client):
    r = client.post("/ask", json={"question": "Who won the cricket world cup tournament?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "I don't know based on the documents I have."
    assert body["sources"] == []


def test_question_too_short_is_rejected(client):
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 422


def test_top_k_out_of_range_is_rejected(client):
    r = client.post("/ask", json={"question": "What is retention money?", "top_k": 25})
    assert r.status_code == 422


def test_delete_document_and_then_404(client):
    client.post(
        "/documents",
        json={
            "title": "temp-memo",
            "text": "Temporary site access memo for crane mobilization at Gate 2 next Monday morning.",
        },
    )
    r_del = client.delete("/documents/temp-memo")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] == "temp-memo"

    r_missing = client.delete("/documents/temp-memo")
    assert r_missing.status_code == 404


def test_delete_missing_document_gives_404(client):
    r = client.delete("/documents/does-not-exist")
    assert r.status_code == 404


def test_upload_rejects_wrong_file_type(client):
    r = client.post(
        "/upload",
        files={"file": ("site-photo.jpg", b"not really an image", "image/jpeg")},
    )
    assert r.status_code == 400


def test_upload_rejects_corrupt_pdf(client):
    r = client.post(
        "/upload",
        files={"file": ("broken.pdf", b"this is not a real pdf file", "application/pdf")},
    )
    assert r.status_code == 400


def test_upload_txt_file(client):
    content = b"All tower crane operators must hold valid third-party competency certificates."
    r = client.post(
        "/upload",
        files={"file": ("crane-policy.txt", content, "text/plain")},
    )
    assert r.status_code == 201
    assert r.json()["title"] == "crane-policy"


def test_ask_llm_failure_returns_502(client, monkeypatch):
    def broken_generate(prompt):
        raise RuntimeError("Simulated Groq outage")

    monkeypatch.setattr(main.store, "generate", broken_generate)
    r = client.post("/ask", json={"question": "What are the mandatory PPE requirements?"})
    assert r.status_code == 502
