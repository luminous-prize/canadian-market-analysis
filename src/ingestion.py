"""
ingestion.py  —  Canadian Market Earnings Transcript Ingester
"""

import json
import logging
import os
import re
import sys
from typing import Optional

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg2 import register_vector
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from transformers import pipeline

import ollama

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

load_dotenv()

# Config
CSV_PATH = os.getenv("TRANSCRIPT_CSV", "earnings_transcripts.csv")
N_TOPICS = 8          
CHUNK_SIZE = 1200 
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "nomic-embed-text"
FINBERT_MODEL = "ProsusAI/finbert"

# Sector mapping  (add tickers as needed)
SECTOR_MAP = {
    "RY": "Banking",
    "TD": "Banking",
    "BNS": "Banking",
    "BMO": "Banking",
    "CM": "Banking",
    "NA": "Banking",
    "ENB": "Energy-Pipelines",
    "TRP": "Energy-Pipelines",
    "SU": "Energy-Upstream",
    "CNQ": "Energy-Upstream",
    "SHOP": "Technology",
    "NTR": "Agriculture",
    "CP": "Transportation",
    "CN": "Transportation",
    "WCN": "Waste-Management",
    "FTS": "Utilities",
    "BCE": "Telecom",
    "T": "Telecom",
}

# Human-readable topic label stubs — filled after LDA is fit
TOPIC_LABELS: dict[int, str] = {}


# Database helpers
def get_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5433)),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASS", "pass@123"),
    )


def setup_db(conn):
    """Create/migrate all tables."""
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    cur.execute("DROP TABLE IF EXISTS transcript_embeddings CASCADE;")
    cur.execute("DROP TABLE IF EXISTS transcript_summary CASCADE;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_embeddings (
            id              SERIAL PRIMARY KEY,
            ticker          TEXT        NOT NULL,
            year            INT         NOT NULL,
            quarter         TEXT        NOT NULL,
            sector          TEXT,
            speaker         TEXT,
            chunk_index     INT,
            content         TEXT,
            sentiment_score FLOAT,
            topic_id        INT,
            dominant_topic_label TEXT,
            topic_distribution   JSONB,
            embedding       vector(768)
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS transcript_summary (
            id              SERIAL PRIMARY KEY,
            ticker          TEXT        NOT NULL,
            year            INT         NOT NULL,
            quarter         TEXT        NOT NULL,
            sector          TEXT,
            avg_sentiment   FLOAT,
            sentiment_std   FLOAT,
            dominant_topic  INT,
            dominant_topic_label TEXT,
            topic_vector    FLOAT[],
            transcript_len  INT,
            chunk_count     INT,
            UNIQUE (ticker, year, quarter)
        );
    """)

    # Index for fast ticker+period queries
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_te_ticker_period
        ON transcript_embeddings (ticker, year, quarter);
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_ts_ticker
        ON transcript_summary (ticker);
    """)

    conn.commit()
    cur.close()
    log.info("Database schema ready.")


# Metadata helpers
def extract_year_quarter(row: pd.Series) -> tuple[int, str]:
    """Pull year/quarter from CSV columns if present, else parse from title."""
    year = row.get("year", None)
    quarter = row.get("quarter", None)

    if pd.notna(year) and pd.notna(quarter):
        return int(year), str(quarter).upper()

    title = row.get("title", "")
    year_m = re.search(r"20(\d{2})", title)
    q_m = re.search(r"Q[1-4]", title, re.IGNORECASE)
    y = int("20" + year_m.group(1)) if year_m else 0
    q = q_m.group(0).upper() if q_m else "Unknown"
    return y, q


# Speaker-aware chunking
_SPEAKER_RE = re.compile(
    r"(?m)^([A-Z][A-Za-z\s\-'\.]{2,40}):\s+"
)

def split_with_speakers(text: str, splitter: RecursiveCharacterTextSplitter):
    """
    First splits on speaker boundaries to preserve who-said-what context,
    then further splits long blocks with the recursive splitter.
    Returns list of (speaker_or_None, chunk_text).
    """
    # Split on explicit "Name:" speaker patterns
    parts = _SPEAKER_RE.split(text)
    # parts alternates: [pre_text, speaker, speech, speaker, speech, ...]
    results = []
    if parts[0].strip():
        # text before first speaker
        for sub in splitter.split_text(parts[0]):
            results.append((None, sub))

    i = 1
    while i < len(parts) - 1:
        speaker = parts[i].strip()
        speech = parts[i + 1]
        for sub in splitter.split_text(speech):
            results.append((speaker, sub))
        i += 2

    # fallback: if nothing was parsed return plain chunks
    if not results:
        for sub in splitter.split_text(text):
            results.append((None, sub))

    return results


# Sentiment  (FinBERT)
def build_sentiment_analyzer():
    log.info("Loading FinBERT …")
    return pipeline("sentiment-analysis", model=FINBERT_MODEL, truncation=True)


def score_sentiment(analyzer, text: str) -> float:
    try:
        result = analyzer(text[:1500], truncation=True)[0]
        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        return round(score_map[result["label"]] * result["score"], 4)
    except Exception as exc:
        log.warning("Sentiment failed: %s", exc)
        return 0.0


# Domain stop words  — earnings-call filler that swamps generic LDA
# ---------------------------------------------------------------------------
# These words appear in virtually every transcript and carry no topic signal.
# They are NOT in sklearn's built-in English stop list, so they must be
# added explicitly.  The goal: surface terms like "mortgage", "pipeline",
# "dividend", "credit_loss", "shopify_merchants" instead of "think"/"year".
EARNINGS_STOP_WORDS = {
    # Conversational filler
    "think", "just", "going", "know", "really", "right", "yes", "okay",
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
    "that", "this", "those", "these", "there", "their", "them",
    "they", "what", "when", "where", "which", "who", "how","cpkc","zgutowicz","keith creel","francois henri","bruce power","scott smith","montreal","canada","analyst","operator","host","speaker","questioner","unidentified","unknown","banker","executive","representative","speaker1","speaker2","speaker3","speaker4","speaker5","speaker6","speaker7","speaker8","speaker9","speaker10","speaker11","speaker12","speaker13","speaker14","speaker15","speaker16","speaker17","speaker18","speaker19","speaker20","scotiabank",
    "also", "well", "look", "looking", "seen", "seeing","keith", "bryan", "matthew", "stephen", "scott", "joe", "frank", "john", "michael", "susan", "david", "lisa", "tom", "andrew", "jennifer", "chris", "patricia", "mark", "linda", "robert", "barbara", "kevin", "jason", "nancy", "ryan", "laura", "eric", "sarah", "brian", "kim", "william", "lisa", "keith creel"
}

# Boilerplate cleaner  — strips insider-monkey header/footer ad copy
_BOILERPLATE_RE = re.compile(
    r"Our #1 AI Stock Pick.*?30-day money back guarantee\.?",
    re.DOTALL | re.IGNORECASE,
)
_INVESTOR_FOOTER_RE = re.compile(
    r"Receive real-time insider trading.*$",
    re.DOTALL | re.IGNORECASE,
)
_RETURNS_RE = re.compile(
    r"Returns since its inception.*$",
    re.DOTALL | re.IGNORECASE,
)

def clean_transcript(text: str) -> str:
    """Strip ad copy and boilerplate before any NLP."""
    text = _BOILERPLATE_RE.sub(" ", text)
    text = _INVESTOR_FOOTER_RE.sub(" ", text)
    text = _RETURNS_RE.sub(" ", text)
    # Collapse excessive whitespace
    text = re.sub(r"\s{3,}", "  ", text)
    return text.strip()


# Topic modeling  (LDA + TF-IDF reweighting on full corpus)
def build_topic_model(texts: list[str]):
    """
    Pipeline:
      1. Clean boilerplate from each transcript.
      2. Build a CountVectorizer with sklearn English stop words PLUS our
         domain stop word list, using bigrams.
      3. Apply TF-IDF *reweighting* on the count matrix so that words
         appearing in nearly every document (IDF ≈ 0) get down-weighted
         even if they survived the stop-word filter.  This is the key fix
         for generic terms like "growth" that appear in 80/83 docs.
      4. Feed the reweighted matrix into LDA.
      5. Label each topic with its top 6 discriminative keywords.
    """
    from sklearn.feature_extraction.text import TfidfTransformer

    log.info("Cleaning transcripts …")
    cleaned = [clean_transcript(t) for t in texts]

    log.info("Fitting LDA with %d topics …", N_TOPICS)

    # Combine sklearn's English list + our domain list
    combined_stops = list(
        CountVectorizer(stop_words="english").get_stop_words()
        | EARNINGS_STOP_WORDS
    )

    vectorizer = CountVectorizer(
        stop_words=combined_stops,
        max_features=4000,
        min_df=3,          # term must appear in ≥3 transcripts (not just noise)
        max_df=0.80,       # term must be absent from >20% of docs (kills near-universal words)
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z_]{2,}\b",  # min 3-char tokens, no numbers
    )
    count_matrix = vectorizer.fit_transform(cleaned)

    # TF-IDF reweighting: divides each cell by log(N/df) so rare-but-meaningful
    # terms score higher than ubiquitous ones that slipped through max_df
    tfidf_transformer = TfidfTransformer(sublinear_tf=True)
    tfidf_matrix = tfidf_transformer.fit_transform(count_matrix)

    lda = LatentDirichletAllocation(
        n_components=N_TOPICS,
        random_state=42,
        max_iter=30,
        learning_method="batch",
        doc_topic_prior=0.1,    # sparse doc-topic prior → each doc owns fewer topics
        topic_word_prior=0.01,  # sparse word-topic prior → each topic is more focused
    )
    doc_topic = lda.fit_transform(tfidf_matrix)

    # Build human-readable topic labels from top 6 keywords
    feature_names = vectorizer.get_feature_names_out()
    for tid, topic_vec in enumerate(lda.components_):
        top_words = [feature_names[i] for i in topic_vec.argsort()[-6:][::-1]]
        TOPIC_LABELS[tid] = " | ".join(top_words)
    log.info("Topic keywords:")
    for tid, label in TOPIC_LABELS.items():
        log.info("  T%d: %s", tid, label)

    return vectorizer, tfidf_transformer, lda, doc_topic


# Helper: transform a single text through vectorizer → tfidf → lda
def transform_text(text: str, vectorizer, tfidf_transformer, lda) -> list[float]:
    cleaned = clean_transcript(text)
    counts = vectorizer.transform([cleaned])
    tfidf = tfidf_transformer.transform(counts)
    return lda.transform(tfidf)[0].tolist()


# Embedding  (Ollama)
def embed(text: str) -> Optional[list[float]]:
    try:
        resp = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return resp["embedding"]
    except Exception as exc:
        log.warning("Embedding failed: %s", exc)
        return None


# Already-ingested check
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
# Main ingestion
def main():
    log.info("Loading CSV from %s …", CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    df["transcript"] = df["transcript"].fillna("")

    # --- parse year/quarter
    log.info("Extracting year / quarter …")
    df[["year", "quarter"]] = df.apply(
        lambda r: pd.Series(extract_year_quarter(r)), axis=1
    )
    df["sector"] = df["ticker"].map(SECTOR_MAP).fillna("Other")

    # --- Corpus-level topic model (use full transcripts)
    vectorizer, tfidf_transformer, lda, doc_topic_matrix = build_topic_model(
        df["transcript"].tolist()
    )

    # --- Models
    sentiment_analyzer = build_sentiment_analyzer()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    # --- DB
    conn = get_conn()
    setup_db(conn)
    cur = conn.cursor()

    total_chunks = 0
    skipped = 0

    for idx, row in df.iterrows():
        ticker = row["ticker"]
        year = int(row["year"])
        quarter = row["quarter"]
        sector = row["sector"]

        if already_ingested(conn, ticker, year, quarter):
            log.info("Skipping %s %s %s (already ingested)", ticker, year, quarter)
            skipped += 1
            continue

        log.info("Processing %s %s %s …", ticker, year, quarter)

        transcript = row["transcript"]

        # --- Transcript-level topic vector (from doc_topic_matrix)
        topic_vec = doc_topic_matrix[idx].tolist()
        dominant_topic = int(np.argmax(topic_vec))
        dominant_label = TOPIC_LABELS.get(dominant_topic, f"topic_{dominant_topic}")

        # --- Speaker-aware chunk splitting
        speaker_chunks = split_with_speakers(transcript, splitter)

        chunk_sentiments = []
        for chunk_idx, (speaker, chunk_text) in enumerate(speaker_chunks):
            if not chunk_text.strip():
                continue

            sentiment = score_sentiment(sentiment_analyzer, chunk_text)
            chunk_sentiments.append(sentiment)

            # Per-chunk topic distribution (transform this chunk alone)
            try:
                chunk_topic_dist = transform_text(chunk_text, vectorizer, tfidf_transformer, lda)
                chunk_topic_id = int(np.argmax(chunk_topic_dist))
                chunk_topic_label = TOPIC_LABELS.get(chunk_topic_id, f"topic_{chunk_topic_id}")
                topic_dist_json = json.dumps(
                    {str(i): round(v, 4) for i, v in enumerate(chunk_topic_dist)}
                )
            except Exception as exc:
                log.warning("Topic for chunk failed: %s", exc)
                chunk_topic_id = dominant_topic
                chunk_topic_label = dominant_label
                topic_dist_json = "{}"

            embedding = embed(chunk_text)
            if embedding is None:
                log.warning("Skipping chunk (no embedding): %s %s %s #%d", ticker, year, quarter, chunk_idx)
                continue

            try:
                cur.execute(
                    """
                    INSERT INTO transcript_embeddings
                      (ticker, year, quarter, sector, speaker, chunk_index,
                       content, sentiment_score, topic_id, dominant_topic_label,
                       topic_distribution, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        ticker, year, quarter, sector,
                        speaker, chunk_idx,
                        chunk_text, sentiment,
                        chunk_topic_id, chunk_topic_label,
                        topic_dist_json,
                        embedding,
                    ),
                )
                total_chunks += 1
            except Exception as exc:
                log.error("DB insert failed for %s %s %s chunk %d: %s", ticker, year, quarter, chunk_idx, exc)
                conn.rollback()
                continue

        # --- Transcript summary row
        avg_sent = float(np.mean(chunk_sentiments)) if chunk_sentiments else 0.0
        std_sent = float(np.std(chunk_sentiments)) if chunk_sentiments else 0.0
        try:
            cur.execute(
                """
                INSERT INTO transcript_summary
                  (ticker, year, quarter, sector, avg_sentiment, sentiment_std,
                   dominant_topic, dominant_topic_label, topic_vector,
                   transcript_len, chunk_count)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (ticker, year, quarter) DO UPDATE SET
                  avg_sentiment       = EXCLUDED.avg_sentiment,
                  sentiment_std       = EXCLUDED.sentiment_std,
                  dominant_topic      = EXCLUDED.dominant_topic,
                  dominant_topic_label= EXCLUDED.dominant_topic_label,
                  topic_vector        = EXCLUDED.topic_vector,
                  chunk_count         = EXCLUDED.chunk_count
                """,
                (
                    ticker, year, quarter, sector,
                    avg_sent, std_sent,
                    dominant_topic, dominant_label,
                    topic_vec,
                    len(transcript),
                    len(speaker_chunks),
                ),
            )
            conn.commit()
            log.info(
                "  ✓ %s %s %s — %d chunks, avg_sentiment=%.3f, topic=%s",
                ticker, year, quarter, len(speaker_chunks), avg_sent, dominant_label,
            )
        except Exception as exc:
            log.error("Summary insert failed: %s", exc)
            conn.rollback()

    cur.close()
    conn.close()
    log.info(
        "Done. Ingested %d chunks across %d transcripts (%d skipped).",
        total_chunks, len(df) - skipped, skipped,
    )


if __name__ == "__main__":
    main()
