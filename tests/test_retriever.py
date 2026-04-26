"""Tests for WeaviateRetriever."""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from rag.retriever import WeaviateRetriever, RetrievalResult


def make_mock_weaviate(results: list):
    """Build a mock Weaviate client that returns *results* on hybrid search."""
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_client.collections.get.return_value = mock_collection
    mock_client.collections.exists.return_value = True

    # Build fake response objects
    fake_objects = []
    for r in results:
        obj = MagicMock()
        obj.properties = {"text": r["text"], **r.get("metadata", {})}
        obj.metadata.score = r.get("score", 0.8)
        fake_objects.append(obj)

    mock_collection.query.hybrid.return_value.objects = fake_objects
    return mock_client


@pytest.fixture
def retriever():
    with patch("rag.retriever.weaviate") as mock_weaviate_module:
        mock_client = make_mock_weaviate([
            {"text": "Refunds are issued within 30 days.", "score": 0.92},
            {"text": "Shipping is free over $50.",          "score": 0.75},
        ])
        mock_weaviate_module.connect_to_custom.return_value = mock_client
        r = WeaviateRetriever(url="http://localhost:8080")
        r._client = mock_client
        return r


class TestWeaviateRetriever:
    def test_search_returns_list(self, retriever):
        query_vec = np.random.rand(384).astype(np.float32)
        results = retriever.search("refund policy", query_vec, top_k=5)
        assert isinstance(results, list)

    def test_search_returns_retrieval_results(self, retriever):
        query_vec = np.random.rand(384).astype(np.float32)
        results = retriever.search("refund", query_vec, top_k=5)
        assert all(isinstance(r, RetrievalResult) for r in results)

    def test_result_text_non_empty(self, retriever):
        query_vec = np.random.rand(384).astype(np.float32)
        results = retriever.search("shipping", query_vec)
        for r in results:
            assert r.text.strip() != ""

    def test_score_threshold_filters_results(self, retriever):
        with patch("rag.retriever.weaviate") as mock_weaviate_module:
            mock_client = make_mock_weaviate([
                {"text": "High score chunk.", "score": 0.90},
                {"text": "Low score chunk.",  "score": 0.10},
            ])
            mock_weaviate_module.connect_to_custom.return_value = mock_client
            r = WeaviateRetriever()
            r._client = mock_client
            q = np.random.rand(384).astype(np.float32)
            results = r.search("query", q, score_threshold=0.50)
            assert all(res.score >= 0.50 for res in results)

    def test_retrieval_ms_positive(self, retriever):
        q = np.random.rand(384).astype(np.float32)
        results = retriever.search("test", q)
        for r in results:
            assert r.retrieval_ms >= 0.0

    def test_key_helper(self):
        r = WeaviateRetriever.__new__(WeaviateRetriever)
        r.KEY_PREFIX = "fs:v1:"
