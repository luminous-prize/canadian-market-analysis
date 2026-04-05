from fastapi import FastAPI, HTTPException
import uvicorn
from pydantic import BaseModel
from agent import app as agent_graph

app = FastAPI(title="Financial Agentic RAG API")

# 1. Request Schema
class QueryRequest(BaseModel):
    question: str
    ticker: str

# 2. The Main Execution Endpoint
@app.post("/ask")
async def ask_agent(request: QueryRequest):
    try:
        # Initial state for the LangGraph
        initial_state = {
            "question": request.question,
            "ticker": request.ticker,
            "context_chunks": [],
            "quant_stats": "",
            "comparison_data": "",
            "final_answer": ""
        }

        
        result = agent_graph.invoke(initial_state)
        
        return {
            "status": "success",
            "ticker": result["ticker"],
            "analysis": result["final_answer"],
            "data_points": {
                "sentiment_summary": result.get("quant_stats", "N/A"),
                "sources_count": len(result.get("context_chunks", []))
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health Check
@app.get("/health")
def health():
    return {"status": "online", "engine": "LangGraph + OpenRouter"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)