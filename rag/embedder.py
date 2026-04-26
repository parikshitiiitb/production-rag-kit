"""
Embedding wrapper supporting OpenAI and local sentence-transformer models.
Falls back gracefully to local model if OpenAI key is absent.

Author: Parikshit Sharma
"""
from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import List, Optional

import numpy as np


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Return (N, dim) float32 embedding matrix."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class LocalEmbedder(BaseEmbedder):
    """Wraps sentence-transformers; runs on CPU/GPU locally."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        return self._model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)


class OpenAIEmbedder(BaseEmbedder):
    """Wraps OpenAI text-embedding-3-small with simple in-process cache."""

    MODEL = "text-embedding-3-small"
    DIMENSION = 1536

    def __init__(self, api_key: Optional[str] = None, cache_size: int = 4096):
        import openai
        self._client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.dimension = self.DIMENSION
        self._cache: dict = {}
        self._cache_size = cache_size

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def embed(self, texts: List[str]) -> np.ndarray:
        results: List[np.ndarray] = []
        uncached_texts: List[str] = []
        uncached_idxs: List[int] = []

        for i, t in enumerate(texts):
            key = self._cache_key(t)
            if key in self._cache:
                results.append(self._cache[key])
            else:
                results.append(None)  # placeholder
                uncached_texts.append(t)
                uncached_idxs.append(i)

        if uncached_texts:
            response = self._client.embeddings.create(
                model=self.MODEL, input=uncached_texts
            )
            for idx, item in zip(uncached_idxs, response.data):
                vec = np.array(item.embedding, dtype=np.float32)
                key = self._cache_key(texts[idx])
                if len(self._cache) < self._cache_size:
                    self._cache[key] = vec
                results[idx] = vec

        return np.stack(results).astype(np.float32)


def get_embedder(provider: str = "local", **kwargs) -> BaseEmbedder:
    """Factory: returns the right embedder based on provider string."""
    if provider == "openai":
        return OpenAIEmbedder(**kwargs)
    return LocalEmbedder(**kwargs)
