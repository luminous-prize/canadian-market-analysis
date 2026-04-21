import os
import re
import json
import logging
from typing import TypedDict, List, Optional, Annotated

import ollama
import psycopg2
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv()
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = ChatOpenAI(
    model="anthropic/claude-sonnet-4-5",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.1,
)

EMBEDDING_MODEL = "nomic-embed-text"

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # ---- inputs (set by API caller) ----
    question:           str
    chat_history:       List[dict]          # [{role, content}, ...] for multi-turn

    # ---- parsed intent ----
    intent:             str                 # SIMPLE_RAG | TREND | COMPARISON | SENTIMENT
    tickers:            List[str]           # extracted from question
    years:              List[int]
    quarters:           List[str]

    # ---- retrieved evidence ----
    context_chunks:     List[str]
    quant_stats:        str
    sentiment_data:     str
    comparison_data:    str

    # ---- control ----
    retrieval_quality:  str                 # SUFFICIENT | INSUFFICIENT
    hallucination_flag: str                 # PASS | FAIL
    retry_count:        int
    reformulated_q:     str                 # used on retrieval retry

    # ---- output ----
    final_answer:       str
    sources:            List[str]           # brief source metadata for citations


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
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


def embed(text: str) -> list:
    return ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)["embedding"]


# ---------------------------------------------------------------------------
# Node 1 — Router
# Parses intent AND extracts structured metadata from free-form question
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Node 1 — Router
# Parses intent AND extracts structured metadata from free-form question
# ---------------------------------------------------------------------------
KNOWN_TICKERS = [
    "RY","TD","BNS","ENB","SU","CNQ","CP","BCE","SHOP","NTR","TRP","WCN","FTS",
    "BMO","CM","NA","CN","T",
]

# Maps natural-language sector/group phrases → tickers present in our corpus.
# Used when the question names a group ("Canadian banks") but no ticker symbol.
SECTOR_KEYWORDS: dict[str, list[str]] = {
    # banking
    "bank":          ["RY", "TD", "BNS"],
    "banks":         ["RY", "TD", "BNS"],
    "canadian bank": ["RY", "TD", "BNS"],
    "big bank":      ["RY", "TD", "BNS"],
    "big six":       ["RY", "TD", "BNS"],
    "royal bank":    ["RY"],
    "rbc":           ["RY"],
    "scotiabank":    ["BNS"],
    "toronto dominion": ["TD"],
    # energy
    "energy":        ["ENB", "SU", "CNQ", "TRP"],
    "energy stock":  ["ENB", "SU", "CNQ", "TRP"],
    "energy stocks": ["ENB", "SU", "CNQ", "TRP"],
    "energy sector": ["ENB", "SU", "CNQ", "TRP"],
    "energy companies": ["ENB", "SU", "CNQ", "TRP"],
    "pipeline":      ["ENB", "TRP"],
    "pipelines":     ["ENB", "TRP"],
    "oil":           ["SU", "CNQ"],
    "oil sands":     ["SU", "CNQ"],
    "oil stock":     ["SU", "CNQ"],
    "oil stocks":    ["SU", "CNQ"],
    # tech
    "tech":          ["SHOP"],
    "technology":    ["SHOP"],
    "shopify":       ["SHOP"],
    # others
    "telecom":       ["BCE"],
    "utility":       ["FTS"],
    "utilities":     ["FTS"],
    "railway":       ["CP"],
    "rail":          ["CP"],
    "fertilizer":    ["NTR"],
    "nutrien":       ["NTR"],
    "waste":         ["WCN"],
}


def resolve_tickers_from_question(question: str) -> list[str]:
    """
    Two-pass ticker extraction — both passes always run and results are merged.

    Pass 1 — explicit ticker symbols (TD, RY, SHOP …)
    Pass 2 — sector / alias keywords (bank, energy, shopify …)

    Running both passes handles mixed questions like:
      "Which sounds more optimistic — SHOP or the energy stocks?"
      → pass 1 finds SHOP, pass 2 finds ENB/SU/CNQ/TRP from "energy"
      → merged: [SHOP, ENB, SU, CNQ, TRP]
    """
    q_upper = question.upper()
    q_lower = question.lower()

    found: list[str] = []

    # Pass 1 — explicit ticker symbols
    for t in KNOWN_TICKERS:
        if re.search(rf"\b{t}\b", q_upper):
            if t not in found:
                found.append(t)

    # Pass 2 — sector / alias keywords (always runs, adds to found)
    for keyword, tickers in SECTOR_KEYWORDS.items():
        if keyword in q_lower:
            for t in tickers:
                if t not in found:
                    found.append(t)

    return found


def router_node(state: AgentState) -> dict:
    question = state["question"]

    # --- extract tickers (symbol + sector-keyword fallback) ---
    found_tickers = resolve_tickers_from_question(question)

    # --- extract years ---
    years = [int(y) for y in re.findall(r"\b(202[3-9]|2030)\b", question)]

    # --- extract quarters ---
    quarters = [q.upper() for q in re.findall(r"\bQ[1-4]\b", question, re.IGNORECASE)]

    # --- intent classification ---
    history_snippet = ""
    if state.get("chat_history"):
        last = state["chat_history"][-2:]
        history_snippet = "\n".join(f"{m['role']}: {m['content']}" for m in last)

    prompt = f"""You are routing a financial analyst's question to the correct analysis pipeline.

Recent conversation:
{history_snippet}

Current question: "{question}"

Choose ONE label:
- SIMPLE_RAG      → specific factual question about what management said
- TREND           → asks about change over time, trajectory, quarter-over-quarter
- COMPARISON      → compares two or more companies or periods
- SENTIMENT       → asks about tone, optimism, confidence, sentiment score, caution, optimism

Reply with ONLY the label, nothing else."""

    intent = llm.invoke(prompt).content.strip().upper()
    if intent not in {"SIMPLE_RAG", "TREND", "COMPARISON", "SENTIMENT"}:
        intent = "SIMPLE_RAG"

    return {
        "intent":          intent,
        "tickers":         found_tickers,
        "years":           years,
        "quarters":        quarters,
        "retry_count":     state.get("retry_count", 0),
        "reformulated_q":  question,
    }


# ---------------------------------------------------------------------------
# Node 2 — RAG tool
# Vector search with optional ticker / period / speaker filters
# ---------------------------------------------------------------------------
def rag_tool(state: AgentState) -> dict:
    query = state.get("reformulated_q") or state["question"]
    tickers  = state.get("tickers", [])
    years    = state.get("years", [])
    quarters = state.get("quarters", [])
    question = state.get("question", "")

    q_emb = embed(query)
    conn  = get_db()
    cur   = conn.cursor()

    # Build filter clauses — reuse the same sector-aware helper
    where, params, _ = _build_sentiment_filters(tickers, years, quarters, question)

    # Prefer management chunks; fall back to all if too few results.
    # The speaker filter must use WHERE if no prior WHERE exists, AND otherwise.
    for include_speaker in (True, False):
        if include_speaker:
            if where:
                mgmt_filter = "AND speaker IS NOT NULL"
            else:
                mgmt_filter = "WHERE speaker IS NOT NULL"
        else:
            mgmt_filter = ""

        sql = f"""
            SELECT content, ticker, year, quarter, speaker, sentiment_score,
                   dominant_topic_label
            FROM transcript_embeddings
            {where}
            {mgmt_filter}
            ORDER BY embedding <=> %s::vector
            LIMIT 6
        """
        cur.execute(sql, params + [q_emb])
        rows = cur.fetchall()
        if len(rows) >= 3:
            break

    cur.close()
    conn.close()

    chunks  = [r[0] for r in rows]
    sources = [
        f"{r[1]} {r[2]} {r[3]} | {r[4] or 'unknown'} | sentiment={r[5]:.2f} | topic={r[6]}"
        for r in rows
    ]
    return {"context_chunks": chunks, "sources": sources}


# ---------------------------------------------------------------------------
# Node 3 — Retrieval quality grader
# Checks whether the retrieved chunks actually answer the question
# ---------------------------------------------------------------------------
def grade_docs(state: AgentState) -> dict:
    if not state["context_chunks"]:
        return {"retrieval_quality": "INSUFFICIENT"}

    sample = "\n---\n".join(state["context_chunks"][:3])
    prompt = f"""You are grading whether retrieved evidence is relevant to a question.

Question: {state['question']}

Retrieved evidence (sample):
{sample}

Is this evidence SUFFICIENT to answer the question?
Reply with only: SUFFICIENT or INSUFFICIENT"""

    verdict = llm.invoke(prompt).content.strip().upper()
    if verdict not in {"SUFFICIENT", "INSUFFICIENT"}:
        verdict = "SUFFICIENT"
    return {"retrieval_quality": verdict}


# ---------------------------------------------------------------------------
# Node 4 — Query reformulator  (called when grade_docs → INSUFFICIENT)
# ---------------------------------------------------------------------------
def reformulate_node(state: AgentState) -> dict:
    prompt = f"""The initial retrieval for this question returned poor results.
Rewrite the question to be more specific and keyword-rich for a vector search
over earnings call transcripts.

Original question: {state['question']}
Tickers identified: {state.get('tickers')}

Rewritten question (one sentence, no preamble):"""

    new_q = llm.invoke(prompt).content.strip()
    return {
        "reformulated_q": new_q,
        "retry_count": state.get("retry_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Node 5 — Quant tool
# Pulls pre-aggregated sentiment + topic trend from transcript_summary
# ---------------------------------------------------------------------------
def quant_tool(state: AgentState) -> dict:
    tickers  = state.get("tickers", [])
    years    = state.get("years", [])
    quarters = state.get("quarters", [])
    question = state.get("question", "")

    conn = get_db()
    cur  = conn.cursor()

    where, params, scope_label = _build_sentiment_filters(tickers, years, quarters, question)

    cur.execute(f"""
        SELECT ticker, year, quarter, avg_sentiment, sentiment_std,
               dominant_topic_label, chunk_count, transcript_len
        FROM transcript_summary
        {where}
        ORDER BY ticker, year, quarter
    """, params)

    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return {"quant_stats": f"No summary data found for scope: {scope_label}."}

    lines = [f"Quantitative summary — {scope_label}:"]
    for r in rows:
        ticker, yr, qtr, avg_s, std_s, topic, chunks, tlen = r
        sentiment_label = (
            "POSITIVE" if avg_s > 0.2 else
            "NEGATIVE" if avg_s < -0.2 else
            "NEUTRAL"
        )
        lines.append(
            f"{ticker} {yr} {qtr}: sentiment={avg_s:+.3f} ({sentiment_label}), "
            f"volatility={std_s:.3f}, dominant_topic=[{topic}], "
            f"chunks={chunks}, transcript_length={tlen:,} chars"
        )

    return {"quant_stats": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Node 6 — Sentiment deep-dive tool
# Adds intra-call sentiment arc: first-half vs second-half of call
# (Q&A tends to be more cautious — this surfaces that delta)
# ---------------------------------------------------------------------------

# Maps question phrases to sector column values stored in the DB
SECTOR_PHRASE_MAP = {
    "bank": "Banking", "banks": "Banking", "canadian bank": "Banking",
    "energy": None,   # covers both energy sectors — handled specially below
    "tech": "Technology", "technology": "Technology",
    "telecom": "Telecom", "utility": "Utilities", "utilities": "Utilities",
    "railway": "Transportation", "rail": "Transportation",
    "fertilizer": "Agriculture", "waste": "Waste-Management",
    "pipeline": "Energy-Pipelines", "oil": "Energy-Upstream",
}

def _build_sentiment_filters(tickers, years, quarters, question=""):
    """
    Returns (where_clause, params, scope_label).
    If tickers are known, filter by ticker.
    If not, try to infer a sector from the question and filter by sector.
    Last resort: return all data (analyst asked a cross-corpus question).
    """
    filters, params = [], []
    scope_label = "all tickers"

    if tickers:
        ph = ",".join(["%s"] * len(tickers))
        filters.append(f"ticker IN ({ph})")
        params.extend([t.upper() for t in tickers])
        scope_label = ", ".join(tickers)
    else:
        # Try sector inference from question
        q_lower = question.lower()
        matched_sector = None
        for phrase, sector in SECTOR_PHRASE_MAP.items():
            if phrase in q_lower:
                matched_sector = sector
                break

        if matched_sector:
            if matched_sector == "Energy":
                filters.append("sector LIKE 'Energy%'")
                scope_label = "Energy sector"
            else:
                filters.append("sector = %s")
                params.append(matched_sector)
                scope_label = f"{matched_sector} sector"
        # else: no filters → query whole corpus (valid for "which X overall")

    if years:
        ph = ",".join(["%s"] * len(years))
        filters.append(f"year IN ({ph})")
        params.extend(years)

    if quarters:
        ph = ",".join(["%s"] * len(quarters))
        filters.append(f"quarter IN ({ph})")
        params.extend(quarters)

    where = ("WHERE " + " AND ".join(filters)) if filters else ""
    return where, params, scope_label


def sentiment_tool(state: AgentState) -> dict:
    tickers  = state.get("tickers", [])
    years    = state.get("years", [])
    quarters = state.get("quarters", [])
    question = state.get("question", "")

    conn = get_db()
    cur  = conn.cursor()

    where, params, scope_label = _build_sentiment_filters(tickers, years, quarters, question)

    # Per-period sentiment from chunk table (mgmt vs Q&A split)
    cur.execute(f"""
        SELECT ticker, year, quarter,
               AVG(sentiment_score)                                          AS avg_sent,
               STDDEV(sentiment_score)                                       AS std_sent,
               AVG(CASE WHEN speaker IS NOT NULL THEN sentiment_score END)   AS mgmt_sent,
               AVG(CASE WHEN speaker IS NULL     THEN sentiment_score END)   AS qa_sent,
               COUNT(*)                                                      AS chunks
        FROM transcript_embeddings
        {where}
        GROUP BY ticker, year, quarter
        ORDER BY avg_sent ASC   -- most cautious (lowest sentiment) first
    """, params)
    rows = cur.fetchall()

    # Per-ticker aggregate across all periods in scope — for ranking questions
    cur.execute(f"""
        SELECT ticker,
               AVG(sentiment_score)  AS avg_sent,
               STDDEV(sentiment_score) AS std_sent,
               AVG(CASE WHEN speaker IS NOT NULL THEN sentiment_score END) AS mgmt_sent,
               AVG(CASE WHEN speaker IS NULL     THEN sentiment_score END) AS qa_sent
        FROM transcript_embeddings
        {where}
        GROUP BY ticker
        ORDER BY avg_sent ASC
    """, params)
    ticker_agg = cur.fetchall()

    # Dominant topic per ticker (run before closing cursor)
    cur.execute(f"""
        SELECT ticker, dominant_topic_label, COUNT(*) as cnt
        FROM transcript_embeddings
        {where}
        GROUP BY ticker, dominant_topic_label
        ORDER BY ticker, cnt DESC
    """, params)
    topic_rows = cur.fetchall()

    cur.close()
    conn.close()

    if not rows:
        return {"sentiment_data": f"No sentiment data found for scope: {scope_label}."}

    lines = [f"=== Sentiment Analysis — {scope_label} ===\n"]

    # Ticker-level ranking (most useful for "which bank is most cautious")
    if ticker_agg:
        lines.append("--- Overall Ranking (most cautious → most optimistic) ---")
        for rank, r in enumerate(ticker_agg, 1):
            ticker, avg_s, std_s, mgmt_s, qa_s = r
            label = "CAUTIOUS" if avg_s < -0.1 else "NEUTRAL" if avg_s < 0.2 else "OPTIMISTIC"
            mgmt_str = f"{mgmt_s:+.3f}" if mgmt_s is not None else "n/a"
            qa_str   = f"{qa_s:+.3f}"   if qa_s   is not None else "n/a"
            gap_str  = ""
            if mgmt_s is not None and qa_s is not None:
                gap_str = f" | mgmt-QA gap={mgmt_s - qa_s:+.3f}"
            lines.append(
                f"  #{rank} {ticker}: avg={avg_s:+.3f} ({label}), "
                f"volatility={std_s or 0:.3f}, mgmt={mgmt_str}, QA={qa_str}{gap_str}"
            )
        lines.append("")

    # Quarter-by-quarter detail
    lines.append("--- Per-Quarter Detail ---")
    for r in rows:
        ticker, yr, qtr, avg_s, std_s, mgmt_s, qa_s, chunks = r
        mgmt_str = f"{mgmt_s:+.3f}" if mgmt_s is not None else "n/a"
        qa_str   = f"{qa_s:+.3f}"   if qa_s   is not None else "n/a"
        gap = ""
        if mgmt_s is not None and qa_s is not None:
            gap = f" | mgmt-vs-QA gap={mgmt_s - qa_s:+.3f}"
        lines.append(
            f"{ticker} {yr} {qtr}: overall={avg_s:+.3f} ± {std_s or 0:.3f}, "
            f"mgmt={mgmt_str}, QA={qa_str}{gap}"
        )

    # Top topic per ticker only (suppress noise from minor topic bleedover)
    lines.append("\n--- Dominant Topic per Ticker ---")
    seen_tickers = set()
    for r in topic_rows:
        ticker, label, cnt = r
        if ticker not in seen_tickers:
            lines.append(f"  {ticker}: {label} ({cnt} chunks)")
            seen_tickers.add(ticker)

    return {"sentiment_data": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Node 7 — Comparison tool
# Side-by-side SQL pull for multi-ticker questions
# ---------------------------------------------------------------------------
def compare_tool(state: AgentState) -> dict:
    tickers = state.get("tickers", [])
    years   = state.get("years", [])

    if len(tickers) < 2:
        # Single ticker comparison across time is still valid
        if not tickers:
            return {"comparison_data": "Need at least one ticker for comparison."}

    conn = get_db()
    cur  = conn.cursor()

    ph = ",".join(["%s"] * len(tickers))
    params: list = [t.upper() for t in tickers]

    year_filter = ""
    if years:
        yph = ",".join(["%s"] * len(years))
        year_filter = f"AND year IN ({yph})"
        params.extend(years)

    cur.execute(f"""
        SELECT ticker, year, quarter, sector,
               avg_sentiment, sentiment_std,
               dominant_topic_label, chunk_count
        FROM transcript_summary
        WHERE ticker IN ({ph}) {year_filter}
        ORDER BY ticker, year, quarter
    """, params)

    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return {"comparison_data": "No data found for requested tickers/years."}

    # Pivot into a readable table
    lines = ["Ticker  | Period   | Sentiment | ±Std  | Topic"]
    lines.append("-" * 70)
    for r in rows:
        ticker, yr, qtr, sector, avg_s, std_s, topic, chunks = r
        short_topic = (topic or "")[:35]
        lines.append(
            f"{ticker:<7} | {yr} {qtr} | {avg_s:+.3f}     | {(std_s or 0):.3f} | {short_topic}"
        )

    return {"comparison_data": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Node 8 — Generator
# Synthesises final answer from all available evidence
# ---------------------------------------------------------------------------
def generator_node(state: AgentState) -> dict:
    # Build context block — only include non-empty sections
    sections = []

    if state.get("context_chunks"):
        joined = "\n\n---\n\n".join(state["context_chunks"])
        sections.append(f"### Relevant Transcript Excerpts\n{joined}")

    if state.get("quant_stats") and state["quant_stats"] != "N/A":
        sections.append(f"### Quantitative Sentiment Summary\n{state['quant_stats']}")

    if state.get("sentiment_data"):
        sections.append(f"### Sentiment Deep-Dive\n{state['sentiment_data']}")

    if state.get("comparison_data"):
        sections.append(f"### Comparative Data\n{state['comparison_data']}")

    if state.get("sources"):
        src_block = "\n".join(f"  • {s}" for s in state["sources"][:5])
        sections.append(f"### Sources\n{src_block}")

    evidence = "\n\n".join(sections) or "No evidence retrieved."

    history = ""
    if state.get("chat_history"):
        recent = state["chat_history"][-4:]
        history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)

    prompt = f"""You are a Senior Quantitative Analyst specialising in Canadian equity markets.
Your role is to answer the analyst's question using ONLY the evidence provided below.

CONVERSATION HISTORY:
{history}

ANALYST QUESTION: {state['question']}

EVIDENCE:
{evidence}

INSTRUCTIONS:
1. Lead with a direct, crisp answer (1-2 sentences). For ranking questions ("which is most X"),
   name the winner immediately with the number that supports it.
2. Use the "Overall Ranking" table in the sentiment data if present — it is already sorted
   most cautious → most optimistic, so rank #1 is the most cautious.
3. Interpret sentiment scores: below -0.1 = cautious/negative, -0.1 to +0.2 = neutral,
   above +0.2 = optimistic. A large mgmt-QA gap means management rhetoric diverges from
   analyst reception.
4. Support your answer with specific numbers or quotes from the evidence.
5. If the quant data and text excerpts contradict each other, flag the discrepancy explicitly.
6. End with a one-line analyst takeaway.
7. Do NOT fabricate any numbers. If data is absent for a ticker, say so.
8. Keep total length under 250 words unless a comparison table genuinely helps.

FORMAT: plain prose. Use a short markdown table only for side-by-side comparison answers."""

    response = llm.invoke(prompt)
    return {"final_answer": response.content}


# ---------------------------------------------------------------------------
# Node 9 — Hallucination grader
# Checks that the final answer is grounded in the retrieved evidence
# ---------------------------------------------------------------------------
def hallucination_grader(state: AgentState) -> dict:
    if state.get("retry_count", 0) >= 2:
        # Don't loop forever
        return {"hallucination_flag": "PASS"}

    evidence = " ".join(state.get("context_chunks", []))[:3000]
    answer   = state.get("final_answer", "")

    prompt = f"""Does this analyst answer contain claims NOT supported by the evidence?

EVIDENCE (excerpt): {evidence}

ANSWER: {answer}

Reply with only: PASS (answer is grounded) or FAIL (answer contains unsupported claims)."""

    verdict = llm.invoke(prompt).content.strip().upper()
    if verdict not in {"PASS", "FAIL"}:
        verdict = "PASS"
    return {"hallucination_flag": verdict}


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------
def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent", "SIMPLE_RAG")
    if intent == "COMPARISON":
        return "compare"
    if intent == "TREND":
        return "quant"
    if intent == "SENTIMENT":
        return "sentiment"
    return "rag"  # SIMPLE_RAG default


def route_after_grade(state: AgentState) -> str:
    if state.get("retrieval_quality") == "INSUFFICIENT" and state.get("retry_count", 0) < 2:
        return "reformulate"
    return "generate"


def route_after_hallucination(state: AgentState) -> str:
    if state.get("hallucination_flag") == "FAIL":
        return "rag_retry"
    return "end"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------
workflow = StateGraph(AgentState)

workflow.add_node("router",       router_node)
workflow.add_node("rag_tool",     rag_tool)
workflow.add_node("grade_docs",   grade_docs)
workflow.add_node("reformulate",  reformulate_node)
workflow.add_node("quant_tool",   quant_tool)
workflow.add_node("sentiment_tool", sentiment_tool)
workflow.add_node("compare_tool", compare_tool)
workflow.add_node("generate",     generator_node)
workflow.add_node("hallucination_grader", hallucination_grader)

workflow.set_entry_point("router")

# router → branch by intent
workflow.add_conditional_edges(
    "router",
    route_by_intent,
    {
        "rag":      "rag_tool",
        "quant":    "quant_tool",
        "sentiment":"sentiment_tool",
        "compare":  "compare_tool",
    },
)

# all stats tools feed into rag_tool for textual grounding
workflow.add_edge("quant_tool",     "rag_tool")
workflow.add_edge("sentiment_tool", "generate")   # sentiment has enough context alone
workflow.add_edge("compare_tool",   "rag_tool")

# rag → grade → conditional
workflow.add_edge("rag_tool", "grade_docs")
workflow.add_conditional_edges(
    "grade_docs",
    route_after_grade,
    {
        "reformulate": "reformulate",
        "generate":    "generate",
    },
)

# reformulate loops back to rag
workflow.add_edge("reformulate", "rag_tool")

# generate → hallucination check
workflow.add_edge("generate", "hallucination_grader")

# hallucination → end or retry rag
workflow.add_conditional_edges(
    "hallucination_grader",
    route_after_hallucination,
    {
        "rag_retry": "reformulate",
        "end":       END,
    },
)

app = workflow.compile()

# Save graph diagram on import (optional — requires graphviz)
try:
    with open("graph.png", "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
except Exception:
    pass