from __future__ import annotations

from fastapi import FastAPI

from .agent import AgenticRAGService
from .config import load_config
from .schemas import ChatRequest, ChatResponse


config = load_config()
service = AgenticRAGService(config)

app = FastAPI(
    title="Phase 2 Agentic RAG",
    version="0.1.0",
    description="Agentic AI over Phase 1 product RAG with short-term memory and monitoring.",
)


@app.get("/health")
def health():
    return service.health()


@app.get("/metrics")
def metrics():
    return service.metrics.snapshot()


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    result = service.chat(
        chat_id=payload.chat_id,
        messages=[message.model_dump() if hasattr(message, "model_dump") else message.dict() for message in payload.messages],
    )
    return ChatResponse(**result)

