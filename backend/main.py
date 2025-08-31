import os
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

app = FastAPI(title="Conversational AI Tutor Backend")

# Request and Response Models
class QueryRequest(BaseModel):
    query: str

class ChatMessage(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]

class ResponseModel(BaseModel):
    text: str
    emotion: str  # happy|thinking|explaining|neutral
    sources: List[str]

# Initialize RAG pipeline with environment variables
INDEX_DIR = os.getenv("INDEX_DIR", "./index")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

rag_pipeline = RAGPipeline(index_dir=INDEX_DIR, llm_provider=LLM_PROVIDER, openai_api_key=OPENAI_API_KEY)

@app.post("/query", response_model=ResponseModel)
async def query_endpoint(request: QueryRequest):
    result = rag_pipeline.query(request.query)
    return result

@app.post("/chat", response_model=ResponseModel)
async def chat_endpoint(request: ChatRequest):
    messages = [msg.dict() for msg in request.messages]
    result = rag_pipeline.chat(messages)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
