import os
import psycopg2
import ollama
from typing import TypedDict, List, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from pgvector.psycopg2 import register_vector

load_dotenv()

# --- CONFIGURATION ---
OPENROUTER_KEY = "your_openrouter_api_key"
DB_PARAMS = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT")),
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASS")
}

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"

)

# --- STATE DEFINITION ---
class AgentState(TypedDict):
    question: str
    ticker: str
    year: int
    context_chunks: List[str]
    quant_stats: str
    comparison_data: str
    next_step: str
    final_answer: str

# --- TOOLS & NODES ---

def get_db():
    conn = psycopg2.connect(**DB_PARAMS)
    register_vector(conn)
    return conn

def router_node(state: AgentState):
    """Decides which tool to use based on the question."""
    prompt = f"Analyze this question: '{state['question']}'. Is it a: 'SIMPLE_RAG', 'TREND_ANALYSIS' or 'COMPARISON'. Reply with just the label."
    prediction = llm.invoke(prompt).content.strip()
    return {"next_step": prediction}

def rag_tool(state: AgentState):
    """Fetches text chunks from Postgres."""
    conn = get_db()
    cur = conn.cursor()
    q_emb = ollama.embeddings(model="nomic-embed-text", prompt=state['question'])["embedding"]
    
    cur.execute("""
        SELECT content FROM transcript_embeddings 
        WHERE ticker = %s ORDER BY embedding <=> %s::vector LIMIT 3
    """, (state['ticker'].upper(), q_emb))
    
    chunks = [r[0] for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"context_chunks": chunks}

def quant_tool(state: AgentState):
    """Fetches SQL-based sentiment and topic trends."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT year, quarter, AVG(sentiment_score), mode() WITHIN GROUP (ORDER BY topic_id)
        FROM transcript_embeddings WHERE ticker = %s
        GROUP BY year, quarter ORDER BY year, quarter
    """, (state['ticker'].upper(),))
    
    rows = cur.fetchall()
    summary = "\n".join([f"{r[0]} Q{r[1]}: Sentiment {r[2]:.2f}, Topic {r[3]}" for r in rows])
    cur.close()
    conn.close()
    return {"quant_stats": summary}

def generator_node(state: AgentState):
    """Final synthesis using OpenRouter."""
    full_prompt = f"""
    You are a Senior Quantitative Analyst. Use the evidence below to answer: {state['question']}
    
    TEXTUAL EVIDENCE: {state['context_chunks']}
    QUANT DATA: {state['quant_stats']}
    
    Synthesize a professional and concise 2 line response. If the quant data contradicts the text, highlight the discrepancy. Generate a crisp and short conclusion.
    """
    response = llm.invoke(full_prompt)
    return {"final_answer": response.content}

# --- GRAPH CONSTRUCTION ---

workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("router", router_node)
workflow.add_node("retrieve_text", rag_tool)
workflow.add_node("retrieve_stats", quant_tool)
workflow.add_node("generate", generator_node)

workflow.set_entry_point("router")

# Conditional Routing
def decide_path(state):
    if state["next_step"] == "SIMPLE_RAG":
        return "retrieve_text"
    else:
        return "retrieve_stats" # Default to stats for complex queries

workflow.add_conditional_edges(
    "router", 
    decide_path, 
    {
        "retrieve_text": "retrieve_text", 
        "retrieve_stats": "retrieve_stats"
    }
)

workflow.add_edge("retrieve_stats", "retrieve_text")

workflow.add_edge("retrieve_text", "generate")

workflow.add_edge("generate", END)

app = workflow.compile()

with open("graph.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())

# --- EXECUTION ---
if __name__ == "__main__":
    
    inputs = {
        "question": "How has TD revenue growth performance in 2025? Any surprises?",
        "ticker": "TD",
        "context_chunks": [],
        "quant_stats": "N/A",
        "comparison_data": "", 
        "final_answer": ""
    }
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"--- Node: {key} ---")
            if "final_answer" in value:
                print(value["final_answer"])