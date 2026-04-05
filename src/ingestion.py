import pandas as pd
import numpy as np
import re
import os
from dotenv import load_dotenv
import ollama
import psycopg2
from pgvector.psycopg2 import register_vector
from transformers import pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

try:
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASS")
    )
    print("Connection successful! AI database is ready.")
except Exception as e:
    print(f" Connection failed: {e}")

cur = conn.cursor()
cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)

# Creating the table to store enriched chunks
cur.execute("""
    CREATE TABLE IF NOT EXISTS transcript_embeddings (
        id serial PRIMARY KEY,
        ticker TEXT,
        year INT,
        quarter TEXT,
        content TEXT,
        sentiment_score FLOAT,
        topic_id INT,
        embedding vector(768)  -- Dimension for nomic-embed-text
    );
""")
conn.commit()

#  ENRICHMENT MODELS SETUP
print("Loading FinBERT and LDA...")
sent_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)

def extract_metadata(title):
    """Regex to pull Year and Quarter from Motley Fool titles."""
    year_match = re.search(r'20\d{2}', title)
    q_match = re.search(r'Q[1-4]', title, re.IGNORECASE)
    return (
        int(year_match.group(0)) if year_match else 0,
        q_match.group(0).upper() if q_match else "Unknown"
    )

def get_sentiment(text):
    """FinBERT sentiment score for a text block."""
    try:
        # FinBERT has a token limit; we analyze the first 512 tokens
        result = sent_analyzer(text[:1500])[0]
        score_map = {"positive": 1, "neutral": 0, "negative": -1}
        return score_map[result['label']] * result['score']
    except: return 0.0

#  PROCESSING THE DATAFRAME
df = pd.read_csv("/Users/utkarshsingh/Documents/canadian-market-analysis/earnings_transcripts.csv")

# A. Topic Modeling (On the whole corpus first)
print("Clustering Topics...")
vectorizer = CountVectorizer(stop_words='english', max_features=1000)
lda = LatentDirichletAllocation(n_components=5, random_state=42) # 5 for better granularity
dtm = vectorizer.fit_transform(df['transcript'].fillna(''))
df['topic_id'] = lda.fit_transform(dtm).argmax(axis=1)

# B. Ingestion Loop
print("Starting Ingestion into Postgres...")
for _, row in df.iterrows():
    year, quarter = extract_metadata(row['title'])
    ticker = row['ticker']
    
    # Split the long transcript into RAG chunks
    chunks = text_splitter.split_text(row['transcript'])
    
    for chunk in chunks:
        # Calculate sentiment for this specific chunk
        chunk_sentiment = get_sentiment(chunk)
        
        # Generating Vector Embedding via Ollama
        response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
        embedding = response["embedding"]
        
        cur.execute("""
            INSERT INTO transcript_embeddings 
            (ticker, year, quarter, content, sentiment_score, topic_id, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (ticker, year, quarter, chunk, chunk_sentiment, int(row['topic_id']), embedding))

conn.commit()
print(f"Successfully ingested {ticker} data.")

cur.close()
conn.close()