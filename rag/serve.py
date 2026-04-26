"""
FastAPI server with Prometheus metrics.

Exposes:
  POST /query   — run end-to-end RAG
  GET  /health  — liveness probe
  GET  /metrics — Prometheus scrape endpoint

Author: Parikshit Sharma
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app

from .pipeline import RAGPipeline, PipelineConfig


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

QUERY_COUNT = Counter(
    "rag_queries_total",
    "Total RAG queries processed",
    ["status"],          # success | error | low_confidence
)
RETRIEVAL_LAT = Histogram(
    "rag_retrieval_latency_ms",
    "Retrieval stage latency in milliseconds",
    buckets=[5, 10, 20, 40, 80, 150, 300, 600],
)
GENERATION_LAT = Histogram(
    "rag_generation_latency_ms",
    "LLM generation stage latency in milliseconds",
    buckets=[100, 250, 500, 1000, 2000, 4000, 8000],
)
NLI_SCORE = Histogram(
    "rag_nli_confidence_score",
    "NLI entailment confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
IN_FLIGHT = Gauge("rag_requests_in_flight", "Requests currently being processed")

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

_pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the RAG pipeline once on startup."""
    global _pipeline
    cfg = PipelineConfig(
        weaviate_url=os.getenv("WEAVIATE_URL", "http://localhost:8080"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        skip_validation=os.getenv("SKIP_NLI", "false").lower() == "true",
    )
    _pipeline = RAGPipeline(cfg)
    yield
    # Shutdown: close Weaviate connection
    if _pipeline and _pipeline._retriever:
        _pipeline._retriever.close()


app = FastAPI(
    title="production-rag-kit",
    version="1.0.0",
    description="Enterprise RAG API: semantic chunking, NLI guardrails, Prometheus observability",
    lifespan=lifespan,
)

# Mount /metrics endpoint (Prometheus scraping)
app.mount("/metrics", make_asgi_app())


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2048)
    top_k: int = Field(default=5, ge=1, le=20)
    collection: str = Field(default="default")


class QueryResponse(BaseModel):
    answer: str
    confident: bool
    sources: List[dict]
    retrieval_ms: float
    generation_ms: float
    nli_score: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    IN_FLIGHT.inc()
    try:
        response = await call_next(request)
    finally:
        IN_FLIGHT.dec()
    return response


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """Run end-to-end RAG pipeline and return a grounded, validated answer."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    try:
        result = _pipeline.query(req.query, collection_tag=req.collection)
    except TimeoutError as exc:
        QUERY_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        QUERY_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Record Prometheus observations
    RETRIEVAL_LAT.observe(result.retrieval_ms)
    GENERATION_LAT.observe(result.generation_ms)
    NLI_SCORE.observe(result.nli_score)

    status = "success" if result.confident else "low_confidence"
    QUERY_COUNT.labels(status=status).inc()

    return QueryResponse(
        answer=result.answer,
        confident=result.confident,
        sources=result.sources,
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
        nli_score=result.nli_score,
    )


@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": _pipeline is not None}
