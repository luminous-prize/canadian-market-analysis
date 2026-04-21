# 🍁 Canadian Market Analysis — Agentic RAG over Earnings Transcripts

An **Agentic Retrieval-Augmented Generation** system for structured financial analysis of earnings call transcripts from the top Canadian equities. The system goes beyond standard text search — it routes analyst questions through a stateful LangGraph agent that combines semantic vector retrieval, SQL sentiment aggregation, cross-ticker comparison, and LLM synthesis with self-correction loops.

---

## 📊 Corpus

| Attribute | Value |
|-----------|-------|
| Tickers | RY, TD, BNS, ENB, TRP, SU, CNQ, SHOP, NTR, CP, WCN, FTS, BCE |
| Transcripts | 83 earnings calls |
| Period | Q2 2024 — Q1 2026 |
| Avg transcript length | ~54,600 chars |
| Total chunks ingested | ~2,500 |

Sectors covered: Banking · Energy (Upstream + Pipelines) · Technology · Agriculture · Transportation · Waste Management · Utilities · Telecom

---

## 🧠 How it works

### Ingestion pipeline (`ingestion.py`)

```
Raw transcript
    │
    ├── clean_transcript()        strip InsiderMonkey ads + footers
    │
    ├── split_with_speakers()     speaker-aware chunking (1200 chars / 150 overlap)
    │   └── chunks tagged with speaker name (CEO, CFO, Analyst, null)
    │
    ├── FinBERT                   sentiment score ∈ [−1, +1] per chunk
    │
    ├── Ollama nomic-embed-text   768-D vector per chunk → pgvector
    │
    └── BERTopic                  topic clustering on full chunk corpus
        ├── UMAP  768D → 5D
        ├── HDBSCAN  auto cluster count, outlier class −1
        └── c-TF-IDF + MMR  keyword labels per cluster
```

Two tables are populated:

- **`transcript_embeddings`** — one row per chunk: content, speaker, sentiment score, topic ID, topic label, topic distribution (JSONB), 768-D embedding
- **`transcript_summary`** — one row per transcript: avg/std sentiment, dominant topic, full topic probability vector, chunk count

### Topic modeling: LDA → BERTopic

The original LDA implementation was replaced with BERTopic because LDA's bag-of-words representation caused generic filler words (`think | year | quarter | just`) to dominate every topic regardless of stop-word engineering. BERTopic clusters in embedding space first, then extracts keywords — structurally eliminating filler via c-TF-IDF cross-cluster weighting.

| | LDA | BERTopic |
|---|---|---|
| Representation | Bag-of-words | 768-D BERT embeddings |
| `NIM` vs `net interest margin` | Unrelated features | Same cluster |
| Topic count | Fixed K=8 | HDBSCAN auto-discovers |
| Outlier handling | None — everything forced into a topic | 25.6% correctly labelled −1 |
| SHOP isolation | Required manual tuning | T1 auto-isolated: `gmv | merchant | commerce` |
| Model stability | Reshuffles on every refit | Saved to `bertopic_model/`, stable IDs |

### Agent graph (`agent.py`)

Built as a stateful directed graph using LangGraph. Four intent routes, two self-correction loops:

```
router
  ├─ SIMPLE_RAG   → rag_tool → grade_docs ──────────────────┐
  ├─ TREND        → quant_tool → rag_tool → grade_docs ──────┤
  ├─ COMPARISON   → compare_tool → rag_tool → grade_docs ────┤
  └─ SENTIMENT    → sentiment_tool ──────────────────────────┤
                                                              ↓
                                                          generate
                                                              ↓
                                                   hallucination_grader
                                              PASS ──→ END
                                              FAIL ──→ reformulate → rag_tool  (max 2 retries)
```

| Node | What it does |
|------|-------------|
| `router` | LLM classifies intent; two-pass ticker extraction (symbol regex + sector keyword map e.g. "Canadian banks" → RY, TD, BNS) |
| `quant_tool` | SQL aggregation over `transcript_summary`: avg sentiment, std, dominant topic per ticker/period |
| `compare_tool` | Pivoted multi-ticker sentiment table from `transcript_summary` |
| `sentiment_tool` | Per-quarter sentiment breakdown with management vs Q&A gap (Δgap = μ_mgmt − μ_QA); sector inference when no ticker resolved |
| `rag_tool` | Ollama embeds question → pgvector cosine search k=6; prefers `speaker IS NOT NULL` chunks; sector-aware SQL filters |
| `grade_docs` | LLM judges retrieval relevance: SUFFICIENT → generate, INSUFFICIENT → reformulate |
| `reformulate` | LLM rewrites query for better vector search; increments retry counter |
| `generate` | Builds full evidence block (chunks + quant + sentiment + comparison + sources) → OpenRouter synthesis |
| `hallucination_grader` | LLM binary check: answer grounded in evidence? FAIL triggers reformulate loop |

---

## 🛠️ Technical stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph 0.2+ |
| LLM inference | OpenRouter (Claude Sonnet / GPT-4o) |
| Local embeddings | Ollama — `nomic-embed-text` (768-D) |
| Sentiment scoring | FinBERT (`ProsusAI/finbert`) |
| Topic modeling | BERTopic 0.17+ |
| Vector store | PostgreSQL 16 + pgvector |
| API | FastAPI + Uvicorn |
| Frontend | Single-file HTML chatbot (`chatbot.html`) |
| Infrastructure | Docker (`pgvector/pgvector:pg16`) |

---

## 🐳 Infrastructure

```bash
docker run --name fin-postgres \
  -e POSTGRES_PASSWORD=pass@123 \
  -p 5433:5432 \
  -d pgvector/pgvector:pg16
```

Port `5433` avoids conflicts with local Postgres. All chunks, embeddings, sentiment scores, and topic distributions are persisted here.

---

## ⚡ Quick start

### 1. Environment

```bash
# Recommended — conda handles compiled deps (numba, llvmlite, hdbscan)
conda env create -f environment.yml
conda activate fin_nlp

# Alternative
pip install -r requirements.txt
```

### 2. Configuration

Create `.env` in the project root:

```env
OPENROUTER_API_KEY=your_key_here
DB_HOST=localhost
DB_PORT=5433
DB_NAME=postgres
DB_USER=postgres
DB_PASS=pass@123
TRANSCRIPT_CSV=earnings_transcripts.csv
```

### 3. Start the database

```bash
docker start fin-postgres
```

### 4. Ingest transcripts

```bash
# First run — full ingestion
python ingestion.py

# Re-ingest from scratch (clears DB + BERTopic model, then re-runs)
python ingestion.py --fresh
```

Ingestion runs in three phases:
- **Phase 1** — split, clean, embed all chunks via Ollama (~6 min on Apple Silicon)
- **Phase 2** — fit BERTopic on full chunk corpus, save model to `bertopic_model/`
- **Phase 3** — write chunks + summaries to PostgreSQL

### 5. Run the API

```bash
python main.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

### 6. Open the chatbot

Open `chatbot.html` directly in a browser. No build step required.

---

## 💬 API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Multi-turn conversational query (session memory) |
| `POST` | `/ask` | Stateless single-turn query |
| `GET` | `/tickers` | List indexed tickers, sectors, and coverage periods |
| `GET` | `/history/{id}` | Retrieve conversation history |
| `DELETE` | `/history/{id}` | Clear session |
| `GET` | `/health` | DB connection + chunk count |

### Example queries

```bash
# Sentiment ranking
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which Canadian bank sounds most cautious in 2025?"}'

# Cross-sector comparison
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare SHOP vs energy stocks — who sounds more optimistic in 2025?"}'

# Multi-turn chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What did NTR management say about potash pricing?", "session_id": null}'
```

---

## 📈 Analysis & visualizations

```bash
python analysis.py
# → ./analysis_output/report.html
```

Produces 11 charts: sentiment timeline, heatmap, sector comparison, BERTopic drift, sector clustering (PCA), sentiment volatility, bank deep-dive, topic keywords, transcript verbosity trend, narrative arc.

---

## 📁 Project structure

```
├── ingestion.py        data ingestion — chunking, FinBERT, BERTopic, pgvector
├── agent.py            LangGraph agent — all nodes, edges, routing logic
├── main.py             FastAPI server — /chat, /ask, /health, /tickers
├── analysis.py         visualization pipeline — 11 charts + HTML report
├── chatbot.html        single-file browser UI — no build step
├── bertopic_model/     persisted BERTopic model (generated on first run)
├── analysis_output/    generated charts and report.html
├── environment.yml     conda environment (recommended)
├── requirements.txt    pip fallback
└── .env                secrets (not committed)
```

---

## 🔑 Key design decisions

**Speaker-aware chunking over sliding window** — splitting on `"Name:"` boundaries means management prepared remarks and analyst Q&A land in separate chunks. This enables the management-vs-QA sentiment gap (Δgap) metric, which surfaces calls where management optimism didn't survive analyst scrutiny.

**Single embedding model for retrieval and topic modeling** — BERTopic reuses the same `nomic-embed-text` vectors computed for pgvector. The topic space and retrieval space share the same geometry, so topic assignments are consistent with similarity search results.

**Sector-keyword resolver** — the router expands natural-language group references ("Canadian banks", "energy stocks") to ticker lists before querying, enabling questions that don't contain explicit ticker symbols.

**Outlier class as signal** — BERTopic's topic −1 (25.6% of chunks) isolates boilerplate, operator transitions, and legal disclaimers. These chunks are excluded from transcript-level topic vectors, keeping aggregates clean.
