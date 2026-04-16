"""
main.py — FastAPI server for the Canadian Market Earnings Analysis Agent
========================================================================
Endpoints:
  POST /ask           — single-turn question (no history)
  POST /chat          — multi-turn conversational question (with session memory)
  GET  /history/{id}  — retrieve chat history for a session
  DELETE /history/{id}— clear a session
  GET  /health        — health check
  GET  /tickers       — list available tickers in the DB
"""

import os
import uuid
import logging
from typing import Optional
from datetime import datetime

import psycopg2
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pgvector.psycopg2 import register_vector
from pydantic import BaseModel

from agent import app as agent_graph

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory session store  (swap for Redis in production)
# ---------------------------------------------------------------------------
SESSIONS: dict[str, list[dict]] = {}
MAX_HISTORY = 20   # messages per session before oldest are trimmed

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Canadian Market Earnings Analysis API",
    description="Agentic RAG over earnings call transcripts for the top 20 Canadian stocks.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str
    ticker:   Optional[str] = None     # optional hint; agent auto-detects too


class ChatRequest(BaseModel):
    question:   str
    session_id: Optional[str] = None   # omit to start a new session
    ticker:     Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    answer:     str
    intent:     str
    tickers:    list
    sources:    list
    quant_stats: str
    sentiment_data: str
    comparison_data: str
    timestamp:  str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_initial_state(question: str, ticker: Optional[str], history: list) -> dict:
    """Construct the AgentState dict for a new invocation."""
    return {
        "question":          question,
        "chat_history":      history,
        # hints — agent will also extract from the question text
        "tickers":           [ticker.upper()] if ticker else [],
        "years":             [],
        "quarters":          [],
        # blanks filled by nodes
        "intent":            "",
        "context_chunks":    [],
        "quant_stats":       "",
        "sentiment_data":    "",
        "comparison_data":   "",
        "retrieval_quality": "",
        "hallucination_flag":"",
        "retry_count":       0,
        "reformulated_q":    "",
        "final_answer":      "",
        "sources":           [],
    }


def get_db():
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5433)),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASS", "pass@123"),
    )
    register_vector(conn)
    return conn


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.post("/ask")
async def ask(request: AskRequest):
    """Single-turn, stateless question."""
    try:
        state  = build_initial_state(request.question, request.ticker, [])
        result = agent_graph.invoke(state)
        return {
            "status":      "success",
            "intent":      result.get("intent", ""),
            "tickers":     result.get("tickers", []),
            "answer":      result["final_answer"],
            "data": {
                "quant_stats":      result.get("quant_stats", ""),
                "sentiment_data":   result.get("sentiment_data", ""),
                "comparison_data":  result.get("comparison_data", ""),
                "sources_count":    len(result.get("sources", [])),
                "sources":          result.get("sources", []),
            },
        }
    except Exception as e:
        log.exception("Error in /ask")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Multi-turn conversational endpoint.
    Pass session_id from the previous response to maintain context.
    """
    try:
        # Session management
        session_id = request.session_id or str(uuid.uuid4())
        history    = SESSIONS.get(session_id, [])

        state  = build_initial_state(request.question, request.ticker, history)
        result = agent_graph.invoke(state)

        # Update history
        history.append({"role": "user",      "content": request.question})
        history.append({"role": "assistant",  "content": result["final_answer"]})
        SESSIONS[session_id] = history[-MAX_HISTORY:]   # trim

        return ChatResponse(
            session_id      = session_id,
            answer          = result["final_answer"],
            intent          = result.get("intent", ""),
            tickers         = result.get("tickers", []),
            sources         = result.get("sources", []),
            quant_stats     = result.get("quant_stats", ""),
            sentiment_data  = result.get("sentiment_data", ""),
            comparison_data = result.get("comparison_data", ""),
            timestamp       = datetime.utcnow().isoformat(),
        )

    except Exception as e:
        log.exception("Error in /chat")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{session_id}")
def get_history(session_id: str):
    history = SESSIONS.get(session_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": history}


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}


@app.get("/tickers")
def list_tickers():
    """Return all tickers present in the database."""
    try:
        conn = get_db()
        cur  = conn.cursor()
        cur.execute("""
            SELECT ticker, sector,
                   COUNT(DISTINCT year || quarter) AS periods,
                   MIN(year || '-' || quarter)     AS earliest,
                   MAX(year || '-' || quarter)     AS latest
            FROM transcript_summary
            GROUP BY ticker, sector
            ORDER BY sector, ticker
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return {
            "tickers": [
                {"ticker": r[0], "sector": r[1], "periods": r[2],
                 "earliest": r[3], "latest": r[4]}
                for r in rows
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    try:
        conn = get_db()
        cur  = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM transcript_embeddings")
        chunk_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM transcript_summary")
        transcript_count = cur.fetchone()[0]
        cur.close()
        conn.close()
        return {
            "status":           "online",
            "engine":           "LangGraph + OpenRouter",
            "chunks_indexed":   chunk_count,
            "transcripts":      transcript_count,
        }
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
