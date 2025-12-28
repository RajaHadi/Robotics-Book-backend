from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import logging
import time
from agent import run_agent
from fastapi.middleware.cors import CORSMiddleware



# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="OpenAI Agent Backend", description="RAG Agent for Physical AI Book")

class AgentRequest(BaseModel):
    query: str
    

class Source(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: Optional[Dict[str, Any]] = None

class AgentResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    reasoning: Optional[str] = None
    latency_ms: float

@app.get("/health")
async def health_check():
    """System Health Check"""
    return {"status": "ok"}

@app.post("/agent/query", response_model=AgentResponse)
async def query_agent(request: AgentRequest):
    """Ask the Agent a question"""
    start_time = time.time()
    try:
        # Run the agent
        result = await run_agent(request.query)
        
        end_time = time.time()
        latency = (end_time - start_time) * 1000
        
        return AgentResponse(
            answer=str(result.get("answer", "")),
            sources=[Source(**s) for s in result.get("sources", [])], # Convert dict to Pydantic Source
            reasoning=result.get("reasoning"),
            latency_ms=latency
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class RetrievalTestRequest(BaseModel):
    query: str
    limit: int = 5

class RetrievalTestResponse(BaseModel):
    chunks: List[Source]

@app.post("/retrieval/test", response_model=RetrievalTestResponse)
async def test_retrieval(request: RetrievalTestRequest):
    """Diagnostic Retrieval Endpoint"""
    try:
        from retrieve import RAGRetriever
        import json
        
        retriever = RAGRetriever()
        # retriever.retrieve returns a JSON string
        json_result = retriever.retrieve(request.query, top_k=request.limit)
        data = json.loads(json_result)
        
        results = data.get("results", [])
        
        # Map to Source model
        sources = []
        for r in results:
            sources.append(Source(
                chunk_id=str(r.get("chunk_id", "")),
                text=r.get("content", ""),
                score=float(r.get("similarity_score", 0.0)),
                metadata={
                    "url": r.get("url"),
                    "position": r.get("position")
                }
            ))
            
        return RetrievalTestResponse(chunks=sources)
    except Exception as e:
        logger.error(f"Error in retrieval test: {e}")
        raise HTTPException(status_code=500, detail=str(e))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000","https://rajahadi.github.io"],  # your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)