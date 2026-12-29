from fastapi.testclient import TestClient

from faq_rag import api


def _client(monkeypatch):
    monkeypatch.setattr(api, "get_retriever", lambda: None)
    monkeypatch.setattr(api, "ask", lambda question, retrieve: f"echo: {question}")
    return TestClient(api.app)


def test_models(monkeypatch):
    data = _client(monkeypatch).get("/v1/models").json()["data"]
    assert data[0]["id"] == "faq-rag"


def test_chat_uses_last_user_message(monkeypatch):
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": "second"},
    ]
    body = _client(monkeypatch).post("/v1/chat/completions", json={"messages": messages})
    assert body.json()["choices"][0]["message"]["content"] == "echo: second"