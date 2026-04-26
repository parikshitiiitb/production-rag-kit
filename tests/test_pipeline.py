"""Tests for RAGPipeline orchestrator."""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from rag.pipeline import RAGPipeline, PipelineConfig, RAGResponse


def make_pipeline(confident: bool = True):
    """Return a fully-mocked RAGPipeline."""
    cfg = PipelineConfig(skip_validation=True)

    with patch("rag.pipeline.get_embedder") as mock_emb, \
         patch("rag.pipeline.WeaviateRetriever") as mock_ret, \
         patch("rag.pipeline.LLMGenerator") as mock_gen:

        # Embedder returns a random vector
        mock_emb.return_value.embed_query.return_value = np.random.rand(384).astype(np.float32)

        # Retriever returns two fake chunks
        from rag.retriever import RetrievalResult
        mock_ret.return_value.search.return_value = [
            RetrievalResult(text="Refunds within 30 days.", score=0.9, metadata={}, retrieval_ms=12.0),
            RetrievalResult(text="Free shipping over $50.", score=0.75, metadata={}, retrieval_ms=12.0),
        ]

        # Generator returns a grounded answer
        from rag.generator import GenerationResult
        mock_gen.return_value.generate.return_value = GenerationResult(
            answer="Refunds are processed within 30 days.",
            model="gpt-4o-mini",
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=450.0,
        )

        pipeline = RAGPipeline(cfg)
        return pipeline


class TestRAGPipeline:
    def test_query_returns_rag_response(self):
        pipeline = make_pipeline()
        result = pipeline.query("What is the refund policy?")
        assert isinstance(result, RAGResponse)

    def test_answer_non_empty(self):
        pipeline = make_pipeline()
        result = pipeline.query("Tell me about shipping.")
        assert result.answer.strip() != ""

    def test_sources_list_populated(self):
        pipeline = make_pipeline()
        result = pipeline.query("Refund policy?")
        assert isinstance(result.sources, list)
        assert len(result.sources) >= 1

    def test_retrieval_ms_recorded(self):
        pipeline = make_pipeline()
        result = pipeline.query("Shipping?")
        assert result.retrieval_ms >= 0.0

    def test_generation_ms_recorded(self):
        pipeline = make_pipeline()
        result = pipeline.query("Warranty?")
        assert result.generation_ms >= 0.0

    def test_no_chunks_returns_graceful_response(self):
        cfg = PipelineConfig(skip_validation=True)
        with patch("rag.pipeline.get_embedder") as mock_emb, \
             patch("rag.pipeline.WeaviateRetriever") as mock_ret, \
             patch("rag.pipeline.LLMGenerator"):
            mock_emb.return_value.embed_query.return_value = np.random.rand(384).astype(np.float32)
            mock_ret.return_value.search.return_value = []  # empty retrieval
            pipeline = RAGPipeline(cfg)
            result = pipeline.query("Unanswerable question")
            assert result.confident is False
            assert "not find" in result.answer.lower() or result.answer != ""

    def test_nli_score_in_valid_range(self):
        pipeline = make_pipeline()
        result = pipeline.query("Test?")
        assert 0.0 <= result.nli_score <= 1.0
