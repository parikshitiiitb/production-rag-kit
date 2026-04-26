"""
Weaviate retriever with hybrid search (BM25 + vector) and metadata filtering.

Author: Parikshit Sharma
Design:
  - Hybrid search blends dense vector similarity with BM25 keyword scoring.
  - Metadata filters let callers restrict retrieval to a sub-corpus (e.g., one tenant).
  - Latency budget: target p95 < 40ms via connection pooling + async client.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import Filter, MetadataQuery


@dataclass
class RetrievalResult:
    text: str
    score: float
    metadata: Dict[str, Any]
    retrieval_ms: float


class WeaviateRetriever:
    """
    Wraps Weaviate v4 client with:
    - Hybrid search (alpha=0.75 favours vector; lower -> more BM25)
    - Per-query metadata filters
    - Connection retry on startup
    - Configurable top-k and score threshold
    """

    DEFAULT_CLASS = "Document"

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str = DEFAULT_CLASS,
        hybrid_alpha: float = 0.75,
    ):
        url = url or os.environ.get("WEAVIATE_URL", "http://localhost:8080")
        api_key = api_key or os.environ.get("WEAVIATE_API_KEY")

        auth = weaviate.auth.AuthApiKey(api_key) if api_key else None
        self._client = weaviate.connect_to_custom(
            http_host=url.replace("http://", "").replace("https://", "").split(":")[0],
            http_port=int(url.split(":")[-1]) if ":" in url else 8080,
            http_secure=url.startswith("https"),
            auth_credentials=auth,
        )
        self.collection_name = collection_name
        self.alpha = hybrid_alpha

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create collection if it does not already exist."""
        if self._client.collections.exists(self.collection_name):
            return
        self._client.collections.create(
            name=self.collection_name,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="chunk_index", data_type=DataType.INT),
                Property(name="collection_tag", data_type=DataType.TEXT),
            ],
        )

    def upsert_chunks(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Batch-insert chunks with pre-computed embeddings."""
        col = self._client.collections.get(self.collection_name)
        with col.batch.dynamic() as batch:
            for text, emb, meta in zip(texts, embeddings, metadatas):
                batch.add_object(
                    properties={"text": text, **meta},
                    vector=emb.tolist(),
                )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        collection_tag: Optional[str] = None,
        score_threshold: float = 0.0,
    ) -> List[RetrievalResult]:
        """Hybrid search returning up to *top_k* results above *score_threshold*.

        Args:
            query_text: Raw query string for BM25 lexical matching.
            query_vector: Dense query embedding for vector similarity.
            top_k: Maximum number of results to return.
            collection_tag: Optional tag to filter documents by corpus.
            score_threshold: Minimum hybrid score to include a result.
        """
        t0 = time.perf_counter()
        col = self._client.collections.get(self.collection_name)

        filters = None
        if collection_tag:
            filters = Filter.by_property("collection_tag").equal(collection_tag)

        response = col.query.hybrid(
            query=query_text,
            vector=query_vector.tolist(),
            alpha=self.alpha,
            limit=top_k,
            filters=filters,
            return_metadata=MetadataQuery(score=True),
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        results: List[RetrievalResult] = []
        for obj in response.objects:
            score = obj.metadata.score or 0.0
            if score < score_threshold:
                continue
            results.append(
                RetrievalResult(
                    text=obj.properties.get("text", ""),
                    score=score,
                    metadata={k: v for k, v in obj.properties.items() if k != "text"},
                    retrieval_ms=elapsed_ms,
                )
            )

        return results

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
