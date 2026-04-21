"""
ingestion.py  —  Canadian Market Earnings Transcript Ingester
=================================================================================
Topic modelling: LDA → BERTopic

Why BERTopic instead of LDA
─────────────────────────────
LDA is a bag-of-words model:
  • Ignores word order — "credit loss provision" == "provision credit loss"
  • Forces every document into every topic (soft assignment)
  • Requires heavy manual stop-word engineering to avoid filler dominance
  • Unstable on small corpora (<500 docs) — topics shift between runs
  • Cannot model "we do NOT expect growth" vs "we expect growth"

BERTopic pipeline (what we use here):
  1. Sentence-Transformers embed each chunk into dense semantic space
     (we reuse nomic-embed-text vectors already computed for pgvector)
  2. UMAP reduces dimensionality (768 → 5-D) to make clustering tractable
  3. HDBSCAN clusters the reduced embeddings — discovers the number of
     topics automatically; outlier chunks land in topic -1 (not forced)
  4. c-TF-IDF (class-based TF-IDF) extracts the most discriminative
     keywords *per cluster*, not per individual document — this is what
     gives BERTopic its clean, jargon-precise labels

Additional improvements:
─────────────────────────────────────────
  • BERTopic model is saved to disk (bertopic_model/) so topic IDs are
    stable across re-runs; new transcripts use model.transform()
  • topic_distribution JSONB stores top-5 BERTopic probabilities per chunk
"""

import json
import logging
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg2 import register_vector
from transformers import pipeline

import ollama

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CSV_PATH        = os.getenv("TRANSCRIPT_CSV", "/data/earnings_transcripts.csv")
CHUNK_SIZE      = 1200
CHUNK_OVERLAP   = 150
EMBEDDING_MODEL = "nomic-embed-text"
FINBERT_MODEL   = "ProsusAI/finbert"
BERTOPIC_DIR    = Path("bertopic_model")
MIN_TOPIC_SIZE = 8
NR_TOPICS = 10

# ---------------------------------------------------------------------------
# Sector mapping
# ---------------------------------------------------------------------------
SECTOR_MAP = {
    "RY": "Banking",       "TD": "Banking",        "BNS": "Banking",
    "BMO": "Banking",      "CM": "Banking",         "NA": "Banking",
    "ENB": "Energy-Pipelines", "TRP": "Energy-Pipelines",
    "SU": "Energy-Upstream",   "CNQ": "Energy-Upstream",
    "SHOP": "Technology",  "NTR": "Agriculture",
    "CP": "Transportation", "CN": "Transportation",
    "WCN": "Waste-Management", "FTS": "Utilities",
    "BCE": "Telecom",      "T": "Telecom",
}

TOPIC_LABELS: dict[int, str] = {}


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------
def get_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5433)),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASS", "pass@123"),
    )


def setup_db(conn):
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_embeddings (
            id                    SERIAL PRIMARY KEY,
            ticker                TEXT        NOT NULL,
            year                  INT         NOT NULL,
            quarter               TEXT        NOT NULL,
            sector                TEXT,
            speaker               TEXT,
            chunk_index           INT,
            content               TEXT,
            sentiment_score       FLOAT,
            topic_id              INT,
            dominant_topic_label  TEXT,
            topic_distribution    JSONB,
            embedding             vector(768)
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_summary (
            id                    SERIAL PRIMARY KEY,
            ticker                TEXT        NOT NULL,
            year                  INT         NOT NULL,
            quarter               TEXT        NOT NULL,
            sector                TEXT,
            avg_sentiment         FLOAT,
            sentiment_std         FLOAT,
            dominant_topic        INT,
            dominant_topic_label  TEXT,
            topic_vector          FLOAT[],
            transcript_len        INT,
            chunk_count           INT,
            UNIQUE (ticker, year, quarter)
        );
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_te_ticker_period ON transcript_embeddings (ticker, year, quarter);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_ts_ticker ON transcript_summary (ticker);")
    conn.commit()
    cur.close()
    log.info("Database schema ready.")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def extract_year_quarter(row: pd.Series) -> tuple[int, str]:
    year    = row.get("year", None)
    quarter = row.get("quarter", None)
    if pd.notna(year) and pd.notna(quarter):
        return int(year), str(quarter).upper()
    title  = row.get("title", "")
    year_m = re.search(r"20(\d{2})", title)
    q_m    = re.search(r"Q[1-4]", title, re.IGNORECASE)
    y = int("20" + year_m.group(1)) if year_m else 0
    q = q_m.group(0).upper() if q_m else "Unknown"
    return y, q


# ---------------------------------------------------------------------------
# Boilerplate cleaner
# ---------------------------------------------------------------------------
_BOILERPLATE_RE     = re.compile(r"Our #1 AI Stock Pick.*?30-day money back guarantee\.?", re.DOTALL | re.IGNORECASE)
_INVESTOR_FOOTER_RE = re.compile(r"Receive real-time insider trading.*$",                  re.DOTALL | re.IGNORECASE)
_RETURNS_RE         = re.compile(r"Returns since its inception.*$",                        re.DOTALL | re.IGNORECASE)

def clean_transcript(text: str) -> str:
    text = _BOILERPLATE_RE.sub(" ", text)
    text = _INVESTOR_FOOTER_RE.sub(" ", text)
    text = _RETURNS_RE.sub(" ", text)
    text = re.sub(r"\s{3,}", "  ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Speaker-aware chunking
# ---------------------------------------------------------------------------
_SPEAKER_RE = re.compile(r"(?m)^([A-Z][A-Za-z\s\-'\.]{2,40}):\s+")

def split_with_speakers(text: str, splitter: RecursiveCharacterTextSplitter):
    parts   = _SPEAKER_RE.split(text)
    results = []
    if parts[0].strip():
        for sub in splitter.split_text(parts[0]):
            results.append((None, sub))
    i = 1
    while i < len(parts) - 1:
        speaker = parts[i].strip()
        speech  = parts[i + 1]
        for sub in splitter.split_text(speech):
            results.append((speaker, sub))
        i += 2
    if not results:
        for sub in splitter.split_text(text):
            results.append((None, sub))
    return results


# ---------------------------------------------------------------------------
# Sentiment (FinBERT)
# ---------------------------------------------------------------------------
def build_sentiment_analyzer():
    log.info("Loading FinBERT ...")
    return pipeline("sentiment-analysis", model=FINBERT_MODEL, truncation=True)

def score_sentiment(analyzer, text: str) -> float:
    try:
        result    = analyzer(text[:1500], truncation=True)[0]
        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        return round(score_map[result["label"]] * result["score"], 4)
    except Exception as exc:
        log.warning("Sentiment failed: %s", exc)
        return 0.0


# ---------------------------------------------------------------------------
# BERTopic model
# ---------------------------------------------------------------------------
def _build_bertopic(chunk_texts: list[str], chunk_embeddings: np.ndarray):
    """
    Fit BERTopic on the full chunk corpus using pre-computed embeddings.

    Pipeline:
      UMAP    — 768-D -> 5-D, cosine metric
      HDBSCAN — density clustering, auto topic count, outlier class = -1
      c-TF-IDF — class-level keyword ranking
      MMR      — keyword diversity without needing to re-embed
    """
    from bertopic import BERTopic
    from bertopic.representation import MaximalMarginalRelevance
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

    # CRITICAL: start from sklearn full English stop list, then ADD domain words.
    # Previously we replaced the list entirely, leaving "the","and","to" unfiltered.
    domain_stops = {
        "think", "just", "going", "know", "really", "right", "yes", "okay",
        "sure", "actually", "sort", "kind", "bit", "ll", "ve", "re",
        "don", "isn", "wasn", "didn", "wouldn", "couldn",
        "year", "quarter", "annual", "fiscal", "period", "month", "day",
        "today", "morning", "prior", "current", "previous", "last",
        "first", "second", "third", "fourth", "half",
        "2017", "2018", "2019", "2020", "2021", "2022",
        "2023", "2024", "2025", "2026",
        "q1", "q2", "q3", "q4",
        "revenue", "income", "earnings", "results", "performance",
        "business", "company", "bank", "financial", "basis",
        "million", "billion", "percent", "number",
        "forward", "outlook", "guidance", "target", "range",
        "question", "answer", "operator", "turn", "call", "line",
        "slide", "page", "note", "noted", "remarks", "prepared",
        "said", "say", "saying", "talk", "talking", "told",
        "ask", "asked", "comment", "comments", "color", "context",
        "thank", "thanks", "welcome", "good", "great", "appreciate",
        "pleased", "excited", "happy", "strong", "continued", "continue",
        # Boilerplate that survived cleaning
        "motley", "fool", "transcript", "affiliates", "recommendations",
        "forwardlooking", "conference", "statements",
        "comes", "next", "ending", "december",
        "also", "well", "look", "looking", "seen", "seeing",
        "want", "need", "able", "make", "get", "use", "used",
        "come", "coming", "put", "take", "taking", "given",
        "new", "time", "way", "point", "lot",        "million", "billion", "percent",
        "question", "answer", "operator", "turn", "call", "slide",
        "thank", "thanks", "welcome", "good", "great", "appreciate",
        "pleased", "excited", "strong", "continued", "continue",
                "said", "say", "look", "looking", "seen", "seeing",    "think", "just", "going", "know", "really", "right", "yes", "okay",
    "sure", "actually", "basically", "simply", "maybe", "probably",
    "certainly", "obviously", "clearly", "sort", "kind", "bit", "morning","afternoon","evening",
    "ll", "ve", "re", "don", "isn", "wasn", "didn", "wouldn", "couldn", "presentation", "operator", "question", "answer", "call", "line", "queue","presentation", "remarks", "prepared", "slide", "page", "note", "noted","presentation", "remarks", "prepared", "slide", "page", "note", "noted","said", "say", "saying", "talk", "talking", "told", "ask", "asked","comment", "comments", "color", "context", "thank", "thanks","welcome", "good", "great", "appreciate", "pleased", "excited","happy", "strong", "continued", "continue", "continues","presentation contains", "will be available", "replay will be available", "operator instructions", "if you have a question", "please press", "your question will be answered", "we will now take questions", "shopify","companies", "customers", "clients", "users", "merchants", "businesses",
    # Generic time / reporting words (appear in 100% of docs — zero IDF)
    "year", "quarter", "annual", "fiscal", "period", "month", "day",
    "today", "morning", "prior", "current", "previous", "last", "first",
    "second", "third", "fourth", "half", "2024", "2025", "2026",
    "q1", "q2", "q3", "q4",
    # Generic financial structure words (appear everywhere)
    "revenue", "income", "earnings", "results", "performance",
    "business", "company", "bank", "financial", "basis",
    "million", "billion", "percent", "basis_points", "bps",
    "forward", "outlook", "guidance", "target", "range",
    # Call mechanics
    "question", "answer", "operator", "turn", "call", "line", "queue",
    "requeue", "remarks", "prepared", "slide", "page", "note", "noted",
    "said", "say", "saying", "talk", "talking", "told", "ask", "asked","dollars", "cents", "shares", "stock", "price", "dividend", "yield", "margin", "loss", "gain",
    "comment", "comments", "color", "context", "thank", "thanks","bruce power",
    "welcome", "good", "great", "appreciate", "pleased", "excited",
    "happy", "strong", "continued", "continue", "continues","francois","bruce","scott","keith","bryan","matthew","stephen","joe","frank","john","michael","susan","david","lisa","tom","andrew","jennifer","chris","patricia","mark","linda","robert",
    # Pronouns / connectives that leak through tokenisation
    "that", "this", "those", "these", "there", "their", "them","the","and","to","of","in", "we","the motley fool", "motley fool", "fool","the motley","motley","free tools affiliates",
    "they", "what", "when", "where", "which", "who", "how","cpkc","zgutowicz","keith creel","francois henri","bruce power","scott smith","montreal","canada","analyst","operator","host","speaker","questioner","unidentified","unknown","banker","executive","representative","speaker1","speaker2","speaker3","speaker4","speaker5","speaker6","speaker7","speaker8","speaker9","speaker10","speaker11","speaker12","speaker13","speaker14","speaker15","speaker16","speaker17","speaker18","speaker19","speaker20","scotiabank","next","comes from","from","comes","next comes from","next comes",
    "also", "well", "look", "looking", "seen", "seeing","keith", "bryan", "matthew", "stephen", "scott", "joe", "frank", "john", "michael", "susan", "david", "lisa", "tom", "andrew", "jennifer", "chris", "patricia", "mark", "linda", "robert", "barbara", "kevin", "jason", "nancy", "ryan", "laura", "eric", "sarah", "brian", "kim", "william", "lisa", "keith creel"
    }
    combined_stops = list(set(ENGLISH_STOP_WORDS) | domain_stops)

    representation_model = MaximalMarginalRelevance(diversity=0.3)

    topic_model = BERTopic(
        umap_model=UMAP(
            n_neighbors=10,         # tighter local structure for better cluster separation
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        ),
        hdbscan_model=HDBSCAN(
            min_cluster_size=MIN_TOPIC_SIZE,  # 8 — allows small sector-specific clusters
            min_samples=3,          # lowered: more points treated as core, fewer outliers
            metric="euclidean",
            cluster_selection_method="leaf",  # "leaf" finds more fine-grained clusters
            prediction_data=True,             # than "eom" on small homogeneous corpora
        ),
        vectorizer_model=CountVectorizer(
            stop_words=combined_stops,
            ngram_range=(1, 3),
            min_df=3,
            max_df=0.85,            # kill words appearing in >85% of chunks
        ),
        representation_model=representation_model,
        embedding_model=None,
        nr_topics=NR_TOPICS,
        top_n_words=8,
        calculate_probabilities=True,
        verbose=True,
    )

    log.info("Fitting BERTopic on %d chunks ...", len(chunk_texts))
    chunk_topics, chunk_probs = topic_model.fit_transform(
        chunk_texts,
        embeddings=chunk_embeddings,
    )

    # Build labels
    for tid in topic_model.get_topics():
        if tid == -1:
            TOPIC_LABELS[-1] = "outlier"
            continue
        words = topic_model.get_topic(tid)
        TOPIC_LABELS[tid] = " | ".join(w for w, _ in words[:6])

    log.info("BERTopic discovered %d topics (+outlier class):", len(TOPIC_LABELS) - 1)
    arr = np.array(chunk_topics)
    for tid, label in sorted(TOPIC_LABELS.items()):
        if tid == -1:
            continue
        log.info("  T%3d [%4d chunks]: %s", tid, int((arr == tid).sum()), label)
    log.info("  Outlier (-1): %d chunks (%.1f%%)",
             int((arr == -1).sum()), 100 * (arr == -1).sum() / len(arr))

    BERTOPIC_DIR.mkdir(exist_ok=True)
    topic_model.save(str(BERTOPIC_DIR), serialization="safetensors", save_ctfidf=True)
    log.info("BERTopic model saved to %s", BERTOPIC_DIR)

    return topic_model, list(chunk_topics), chunk_probs


def load_or_fit_bertopic(chunk_texts: list[str], chunk_embeddings: np.ndarray):
    """Load saved model if available, otherwise fit from scratch."""
    from bertopic import BERTopic

    if BERTOPIC_DIR.exists() and any(BERTOPIC_DIR.iterdir()):
        log.info("Loading existing BERTopic model from %s ...", BERTOPIC_DIR)
        topic_model = BERTopic.load(str(BERTOPIC_DIR))
        for tid in topic_model.get_topics():
            if tid == -1:
                TOPIC_LABELS[-1] = "outlier"
                continue
            words = topic_model.get_topic(tid)
            TOPIC_LABELS[tid] = " | ".join(w for w, _ in words[:6])
        chunk_topics, chunk_probs = topic_model.transform(chunk_texts, embeddings=chunk_embeddings)
        return topic_model, list(chunk_topics), chunk_probs

    return _build_bertopic(chunk_texts, chunk_embeddings)


# ---------------------------------------------------------------------------
# Ollama embedding (for pgvector)
# ---------------------------------------------------------------------------
def embed(text: str) -> Optional[list[float]]:
    try:
        resp = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return resp["embedding"]
    except Exception as exc:
        log.warning("Embedding failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Idempotency check
# ---------------------------------------------------------------------------
def already_ingested(conn, ticker: str, year: int, quarter: str) -> bool:
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM transcript_summary WHERE ticker=%s AND year=%s AND quarter=%s",
        (ticker, year, quarter),
    )
    exists = cur.fetchone() is not None
    cur.close()
    return exists


# ---------------------------------------------------------------------------
# DB reset  (called when --fresh flag is passed)
# ---------------------------------------------------------------------------
def reset_db(conn):
    """
    Wipe all ingested data and reset sequences.
    Equivalent to: TRUNCATE transcript_embeddings, transcript_summary RESTART IDENTITY
    Also deletes the saved BERTopic model so it is refit from scratch.
    """
    cur = conn.cursor()
    log.warning("Resetting database — all existing chunks and summaries will be deleted.")
    cur.execute("TRUNCATE transcript_embeddings, transcript_summary RESTART IDENTITY;")
    conn.commit()
    cur.close()
    log.info("Database cleared.")

    if BERTOPIC_DIR.exists():
        import shutil
        shutil.rmtree(BERTOPIC_DIR)
        log.info("BERTopic model directory deleted.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Canadian market earnings ingestion")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Wipe the database and BERTopic model before ingesting. "
             "Use this when re-ingesting from scratch or after changing "
             "topic model parameters.",
    )
    args = parser.parse_args()

    log.info("Loading CSV from %s ...", CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    df["transcript"] = df["transcript"].fillna("")

    log.info("Extracting year / quarter ...")
    df[["year", "quarter"]] = df.apply(lambda r: pd.Series(extract_year_quarter(r)), axis=1)
    df["sector"] = df["ticker"].map(SECTOR_MAP).fillna("Other")

    # Connect early so we can reset before Phase 1 if requested
    conn = get_conn()
    setup_db(conn)

    if args.fresh:
        reset_db(conn)

    conn.close()   # will re-open in Phase 3 per-transcript

    sentiment_analyzer = build_sentiment_analyzer()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # -------------------------------------------------------------------------
    # Phase 1: split + embed ALL chunks across all transcripts.
    # BERTopic must see the full corpus to cluster globally.
    # We also pre-compute all Ollama embeddings so BERTopic can reuse them.
    # -------------------------------------------------------------------------
    log.info("Phase 1 — splitting and embedding all chunks ...")
    all_chunks: list[dict] = []

    for df_idx, row in df.iterrows():
        ticker  = row["ticker"]
        year    = int(row["year"])
        quarter = row["quarter"]
        sector  = row["sector"]
        transcript = clean_transcript(row["transcript"])
        spk_chunks = split_with_speakers(transcript, splitter)

        for c_idx, (speaker, chunk_text) in enumerate(spk_chunks):
            if not chunk_text.strip():
                continue
            sentiment = score_sentiment(sentiment_analyzer, chunk_text)
            embedding = embed(chunk_text)
            if embedding is None:
                log.warning("No embedding for %s %s %s chunk %d — skipping", ticker, year, quarter, c_idx)
                continue
            all_chunks.append({
                "df_idx":    df_idx,
                "ticker":    ticker,
                "year":      year,
                "quarter":   quarter,
                "sector":    sector,
                "speaker":   speaker,
                "chunk_idx": c_idx,
                "text":      chunk_text,
                "sentiment": sentiment,
                "embedding": embedding,
            })

    log.info("Phase 1 complete — %d total chunks.", len(all_chunks))

    # -------------------------------------------------------------------------
    # Phase 2: fit BERTopic on full chunk corpus (reusing embeddings)
    # -------------------------------------------------------------------------
    chunk_texts      = [c["text"] for c in all_chunks]
    chunk_embeddings = np.array([c["embedding"] for c in all_chunks], dtype=np.float32)

    _, chunk_topics, chunk_probs = load_or_fit_bertopic(chunk_texts, chunk_embeddings)

    n_topics = max((k for k in TOPIC_LABELS if k != -1), default=0) + 1

    # Attach topic results to chunk dicts
    for i, chunk in enumerate(all_chunks):
        tid   = int(chunk_topics[i])
        probs = chunk_probs[i] if chunk_probs is not None else []
        chunk["topic_id"]    = tid
        chunk["topic_label"] = TOPIC_LABELS.get(tid, f"topic_{tid}")

        if len(probs) > 0:
            prob_arr    = np.array(probs)
            top_indices = prob_arr.argsort()[-5:][::-1]
            dist_dict   = {
                str(int(idx)): round(float(prob_arr[idx]), 4)
                for idx in top_indices
                if prob_arr[idx] > 0.001
            }
        else:
            dist_dict = {str(tid): 1.0}
        chunk["topic_dist_json"] = json.dumps(dist_dict)

    # -------------------------------------------------------------------------
    # Phase 3: write to DB
    # -------------------------------------------------------------------------
    conn = get_conn()
    cur  = conn.cursor()

    transcript_groups: dict[tuple, list[dict]] = defaultdict(list)
    for chunk in all_chunks:
        key = (chunk["df_idx"], chunk["ticker"], chunk["year"], chunk["quarter"], chunk["sector"])
        transcript_groups[key].append(chunk)

    total_chunks = 0
    skipped      = 0

    for (df_idx, ticker, year, quarter, sector), chunks in transcript_groups.items():

        if already_ingested(conn, ticker, year, quarter):
            log.info("Skipping %s %s %s (already ingested)", ticker, year, quarter)
            skipped += 1
            continue

        # Transcript-level topic vector = mean of non-outlier chunk prob vectors
        prob_rows = []
        for i, chunk in enumerate(chunks):
            global_i = all_chunks.index(chunk)
            probs = chunk_probs[global_i] if chunk_probs is not None else []
            if len(probs) > 0 and chunk["topic_id"] != -1:
                vec = np.zeros(n_topics)
                for idx, p in enumerate(probs):
                    if idx < n_topics:
                        vec[idx] = p
                prob_rows.append(vec)

        if prob_rows:
            topic_vec    = np.mean(prob_rows, axis=0).tolist()
            dominant_tid = int(np.argmax(topic_vec))
        else:
            topic_vec    = [0.0] * max(n_topics, 1)
            dominant_tid = -1
        dominant_label = TOPIC_LABELS.get(dominant_tid, f"topic_{dominant_tid}")

        # Insert chunks
        for chunk in chunks:
            try:
                cur.execute("""
                    INSERT INTO transcript_embeddings
                      (ticker, year, quarter, sector, speaker, chunk_index,
                       content, sentiment_score, topic_id, dominant_topic_label,
                       topic_distribution, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (ticker, year, quarter, sector,
                     chunk["speaker"], chunk["chunk_idx"],
                     chunk["text"],    chunk["sentiment"],
                     chunk["topic_id"], chunk["topic_label"],
                     chunk["topic_dist_json"], chunk["embedding"]),
                )
                total_chunks += 1
            except Exception as exc:
                log.error("Chunk insert failed: %s", exc)
                conn.rollback()
                continue

        # Insert summary
        sentiments = [c["sentiment"] for c in chunks]
        avg_sent   = float(np.mean(sentiments))
        std_sent   = float(np.std(sentiments))
        transcript_len = len(df.loc[df_idx, "transcript"])

        try:
            cur.execute("""
                INSERT INTO transcript_summary
                  (ticker, year, quarter, sector, avg_sentiment, sentiment_std,
                   dominant_topic, dominant_topic_label, topic_vector,
                   transcript_len, chunk_count)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (ticker, year, quarter) DO UPDATE SET
                  avg_sentiment        = EXCLUDED.avg_sentiment,
                  sentiment_std        = EXCLUDED.sentiment_std,
                  dominant_topic       = EXCLUDED.dominant_topic,
                  dominant_topic_label = EXCLUDED.dominant_topic_label,
                  topic_vector         = EXCLUDED.topic_vector,
                  chunk_count          = EXCLUDED.chunk_count
                """,
                (ticker, year, quarter, sector,
                 avg_sent, std_sent,
                 dominant_tid, dominant_label,
                 topic_vec, transcript_len, len(chunks)),
            )
            conn.commit()
            log.info("  ✓ %s %s %s — %d chunks, avg_sentiment=%.3f, topic=T%d [%s]",
                     ticker, year, quarter, len(chunks), avg_sent, dominant_tid, dominant_label)
        except Exception as exc:
            log.error("Summary insert failed: %s", exc)
            conn.rollback()

    cur.close()
    conn.close()
    log.info("Done. %d chunks written, %d transcripts skipped.", total_chunks, skipped)


if __name__ == "__main__":
    main()
