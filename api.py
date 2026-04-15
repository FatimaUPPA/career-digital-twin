"""
api.py — FastAPI backend exposing the Career Digital Twin agent as a REST API.

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /chat      — send a question, get an answer
    GET  /health    — health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from agent import run

app = FastAPI(
    title="Career Digital Twin API",
    description="AI agent representing a candidate to potential employers.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ──────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[Message]] = []


class ChatResponse(BaseModel):
    answer: str
    intent: str
    grounded: bool
    sources: List[str]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        history = [m.model_dump() for m in request.chat_history]
        result = run(question=request.question, chat_history=history)

        sources = list({
            doc.metadata.get("source_file", "unknown")
            for doc in result.get("retrieved_docs", [])
        })

        return ChatResponse(
            answer=result["answer"],
            intent=result["intent"],
            grounded=result["grounded"],
            sources=sources,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
