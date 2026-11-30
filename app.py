"""
app.py - واجهة FastAPI الخلفية لنظام الصيدلية (Corrective RAG).
التشغيل: uvicorn app:app --reload --port 8000
"""
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from rag_engine import LLMError, RAGEngine

engine: Optional[RAGEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = RAGEngine()
    yield


app = FastAPI(title="Pharmacy Corrective RAG API", version="2.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["عايز Augmntn 1g ولو مش متوفر هات البديل"])
    course: Optional[str] = Field(None, description="القسم (مثل pharmacy) أو اتركه فارغاً للبحث في الكل")
    top_k: int = Field(config.DEFAULT_TOP_K, ge=1, le=20)
    source_filter: Optional[Literal["primary_book", "quick_ref"]] = None
    lang: Optional[Literal["auto", "ar", "en"]] = Field("auto", description="لغة الإجابة: auto | ar | en")


class ChunkMetadata(BaseModel):
    course: str
    file_name: str
    file_type: str
    source_tier: str
    chunk_number: int
    row_number: Optional[int] = None
    page_number: Optional[int] = None
    chapter: Optional[str] = None


class ChunkOut(BaseModel):
    rank: int
    chunk_id: int
    score: float
    effective_score: float
    cited: bool
    text: str
    metadata: ChunkMetadata


class AskResponse(BaseModel):
    answer: str
    chunks: list[ChunkOut]


@app.get("/health")
def health():
    active_model = (
        config.GEMINI_MODEL
        if config.LLM_PROVIDER == "gemini"
        else (config.HF_MODEL if config.LLM_PROVIDER == "huggingface" else config.OLLAMA_MODEL)
    )
    return {
        "status": "ok",
        "chunks": engine.index.ntotal,
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": active_model,
    }


@app.get("/courses")
def courses():
    return {"courses": engine.courses}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if req.course and req.course not in engine.courses:
        raise HTTPException(404, f"Unknown category '{req.course}'. Available: {engine.courses}")
    lang_param = None if req.lang == "auto" else req.lang
    try:
        return engine.answer(
            req.question.strip(),
            course=req.course,
            top_k=req.top_k,
            source_filter=req.source_filter,
            lang=lang_param,
        )
    except LLMError as e:
        raise HTTPException(503, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
