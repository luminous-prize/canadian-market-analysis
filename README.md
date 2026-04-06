# Canadian Market Analysis: Leveraging LLMs

**Agentic RAG (Retrieval-Augmented Generation)** system designed to analyze earnings transcripts for the top 20 Canadian stocks. This project leverages **LangGraph** to coordinate between qualitative text retrieval and quantitative sentiment analytics.

---

## 🎯 Project Overview
This project aims to provide financial insights into the Canadian equity market by processing thousands of lines from earnings call transcripts. Unlike standard RAG systems that only "search for text," this engine performs **Hybrid Analysis**:
1.  **Quantitative:** Aggregating sentiment scores and dominant topics via SQL.
2.  **Qualitative:** Performing semantic vector searches to find specific executive commentary.

The goal is to provide a "Context-Aware" analyst that can identify if a CEO's optimistic tone matches the underlying statistical sentiment trends.

---

## 🛠️ Technical Stack
* **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph) (Stateful Multi-Agent Workflows).
* **LLM Interface:** [OpenRouter](https://openrouter.ai/) (Accessing Claude 3.5 Sonnet / GPT-4o).
* **Local Embeddings:** [Ollama](https://ollama.com/) (Running `nomic-embed-text` locally for cost-efficient vectorization).
* **Database:** PostgreSQL with `pgvector` for high-dimensional similarity search.
* **API Framework:** FastAPI with Uvicorn.
* **Environment:** Python 3.11+ (Conda/UV).

---

## 🐳 Infrastructure: Docker & Postgres
We utilize **Docker** to ensure a reproducible and isolated database environment. The PostgreSQL instance is specialized with the `pgvector` extension to store and query 768-dimensional embeddings.

### Setup
The database is initialized via a `docker-compose.yml` (or a direct Docker run command) mapping port `5433` to avoid conflicts with local Postgres installations:
```bash
docker run --name fin-postgres \
  -e POSTGRES_PASSWORD=pass@123 \
  -p 5433:5432 \
  -d pgvector/pgvector:pg16
```
* **Persistence:** All transcript chunks, sentiment scores, and embeddings are stored here.
* **Hybrid Queries:** We use SQL `AVG()` and `MODE()` functions alongside vector `<=>` (cosine distance) operators to retrieve a complete financial picture.

---

## 🧠 Agent Architecture
The system is built as a **State Machine** using LangGraph:
1.  **Router Node:** Analyzes the user's intent (e.g., "Is this a trend question or a fact check?").
2.  **Quant Tool:** Calculates statistical aggregates from the database.
3.  **RAG Tool:** Fetches the most relevant transcript excerpts using Ollama embeddings.
4.  **Generator:** Synthesizes a final report using OpenRouter's frontier models.

### TBD: Recursive Loops
We plan to implement **Self-Correction Loops** and **Reflexive Edges**:
* **Hallucination Grader:** A conditional loop that checks if the LLM's answer is supported by the retrieved text; if not, it triggers a re-search with different parameters.
* **Comparative Agent:** A specialized loop for multi-ticker analysis to compare "Sentiment Volatility" between competing Canadian banks (e.g., TD vs. RBC).

---

## 🚀 Deployment
* **Current State:** Local development via FastAPI and Docker.
* **Target State:** **Vercel Deployment**. 
---

## ⚡ Quick Start
1.  **Clone the repo** and create a `.env` file with your `OPENROUTER_API_KEY`.
2.  **Start Docker:** Ensure your Postgres container is running.
3.  **Ingest Data:** `python ingestion.py` to embed transcripts via Ollama.
4.  **Run API:** `python main.py`.
5.  **Test:** Visit `http://localhost:8000/docs` to interact with the Financial Agent.
