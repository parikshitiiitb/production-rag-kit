"""
End-to-end RAG pipeline orchestrator.

Wires together: Chunker -> Embedder -> Retriever -> Generator -> Validator
with separate latency budgets and full observability hooks.

Author: Parikshit Sharma
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from .chunker import SemanticChunker
from .embedder import get_embedder, BaseEmbedder
from .retriever import WeaviateRetriever, RetrievalResult
from .generator import LLMGenerator, GenerationResult
from .validator import NLIValidator, ValidationResult


@dataclass
class PipelineConfig:
    # Embedder
    embedder_provider: str = "local"
    embedder_model: str = "all-MiniLM-L6-v2"

    # Retrieval
    weaviate_url: str = "http://localhost:8080"
    collection_name: str = "default"
    top_k: int = 5
    retrieval_budget_ms: float = 40.0

    # Generation
    llm_model: str = "gpt-4o-mini"
    generation_budget_ms: float = 5000.0
    temperature: float = 0.0
    max_tokens: int = 1024

    # Validation
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    nli_threshold: float = 0.72
    skip_validation: bool = False


@dataclass
class RAGResponse:
    query: str
    answer: str
    confident: bool
    sources: List[dict]
    retrieval_ms: float
    generation_ms: float
    nli_score: float
    flagged_sentences: List[str] = field(default_factory=list)


class RAGPipeline:
    """
    Orchestrates end-to-end RAG: embed query -> retrieve -> generate -> validate.

    Latency budgets are enforced per stage. Validation is post-hoc and does
    not block generation — it enriches the response with a confidence flag.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._embedder: BaseEmbedder = get_embedder(
            provider=self.config.embedder_provider,
            model_name=self.config.embedder_model,
        )
        self._retriever = WeaviateRetriever(
            url=self.config.weaviate_url,
            collection_name=self.config.collection_name,
        )
        self._generator = LLMGenerator(
            model=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            latency_budget_ms=self.config.generation_budget_ms,
        )
        self._validator: Optional[NLIValidator] = (
            None
            if self.config.skip_validation
            else NLIValidator(
                model_name=self.config.nli_model,
                threshold=self.config.nli_threshold,
            )
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, query: str, collection_tag: Optional[str] = None) -> RAGResponse:
        """Run end-to-end RAG for *query*.

        Stages:
          1. Embed the query
          2. Retrieve top-k chunks from Weaviate (budget: 40ms)
          3. Generate answer from retrieved context (budget: 5s)
          4. Validate answer against sources via NLI
        """
        # 1. Embed query
        query_vector = self._embedder.embed_query(query)

        # 2. Retrieve
        t_ret = time.perf_counter()
        results: List[RetrievalResult] = self._retriever.search(
            query_text=query,
            query_vector=query_vector,
            top_k=self.config.top_k,
            collection_tag=collection_tag,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        context_chunks = [r.text for r in results]

        if not context_chunks:
            return RAGResponse(
                query=query,
                answer="I could not find relevant information to answer this question.",
                confident=False,
                sources=[],
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                nli_score=0.0,
            )

        # 3. Generate
        t_gen = time.perf_counter()
        gen_result: GenerationResult = self._generator.generate(query, context_chunks)
        generation_ms = (time.perf_counter() - t_gen) * 1000

        # 4. Validate
        if self._validator:
            val_result: ValidationResult = self._validator.validate(
                gen_result.answer, context_chunks
            )
        else:
            val_result = ValidationResult(
                answer=gen_result.answer,
                is_confident=True,
                entailment_score=1.0,
                flagged_sentences=[],
            )

        sources = [
            {"text": r.text[:200], "score": r.score, **r.metadata}
            for r in results
        ]

        return RAGResponse(
            query=query,
            answer=val_result.answer,
            confident=val_result.is_confident,
            sources=sources,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            nli_score=val_result.entailment_score,
            flagged_sentences=val_result.flagged_sentences,
        )
