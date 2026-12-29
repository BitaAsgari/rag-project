"""OpenAI-compatible HTTP API for the RAG pipeline."""
import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from faq_rag.pipeline import ask
from faq_rag.retrieval.search import get_retriever

MODEL_ID = "faq-rag"

app = FastAPI(title="FAQ RAG")


class Message(BaseModel):
    role: str
    content: str | list


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[Message]
    stream: bool = False


def _last_question(messages):
    """Return the text of the last user message."""
    for message in reversed(messages):
        if message.role != "user":
            continue
        if isinstance(message.content, str):
            return message.content.strip()
        # content can also be a list of parts
        parts = [p.get("text", "") for p in message.content if isinstance(p, dict)]
        return " ".join(parts).strip()
    return ""


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    question = _last_question(request.messages)
    if not question:
        raise HTTPException(400, "No user message")
    try:
        reply = ask(question, get_retriever())
    except Exception as error:
        raise HTTPException(502, f"{type(error).__name__}: {error}")

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }