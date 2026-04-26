"""Tests for SemanticChunker."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from rag.chunker import SemanticChunker, Chunk


@pytest.fixture
def chunker():
    """Return a SemanticChunker with a mocked SentenceTransformer."""
    with patch("rag.chunker.SentenceTransformer") as MockST:
        instance = MockST.return_value
        # encode() returns random unit vectors for any input
        def fake_encode(texts, **kwargs):
            rng = np.random.default_rng(42)
            vecs = rng.random((len(texts), 384)).astype(np.float32)
            # Normalise
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms
        instance.encode.side_effect = fake_encode
        yield SemanticChunker(similarity_threshold=0.5)


SAMPLE_TEXT = (
    "Machine learning is a branch of artificial intelligence. "
    "It focuses on building systems that learn from data. "
    "Deep learning is a subset of machine learning. "
    "Neural networks are the core building blocks of deep learning. "
    "Transformers revolutionised natural language processing in 2017."
)


def test_chunk_returns_list_of_chunks(chunker):
    chunks = chunker.chunk(SAMPLE_TEXT)
    assert isinstance(chunks, list)
    assert all(isinstance(c, Chunk) for c in chunks)


def test_chunk_non_empty_text(chunker):
    chunks = chunker.chunk(SAMPLE_TEXT)
    assert len(chunks) >= 1
    for c in chunks:
        assert c.text.strip() != ""


def test_chunk_metadata_attached(chunker):
    meta = {"source": "test_doc.txt"}
    chunks = chunker.chunk(SAMPLE_TEXT, metadata=meta)
    for c in chunks:
        assert c.metadata["source"] == "test_doc.txt"


def test_chunk_index_is_sequential(chunker):
    chunks = chunker.chunk(SAMPLE_TEXT)
    for i, c in enumerate(chunks):
        assert c.metadata["chunk_index"] == i


def test_empty_text_returns_empty_list(chunker):
    assert chunker.chunk("") == []


def test_single_sentence_returns_one_chunk(chunker):
    chunks = chunker.chunk("This is a single sentence.")
    assert len(chunks) == 1


def test_cosine_similarity_bounds(chunker):
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert abs(chunker._cosine_similarity(a, b) - 1.0) < 1e-6

    c = np.array([0.0, 1.0, 0.0])
    assert abs(chunker._cosine_similarity(a, c)) < 1e-6


def test_max_chunk_size_respected(chunker):
    long_text = ". ".join(["Word " * 30] * 20)
    chunks = chunker.chunk(long_text)
    for c in chunks:
        assert len(c.text) <= chunker.max_size * 1.2  # 20% tolerance for test


def test_char_offsets_are_non_negative(chunker):
    chunks = chunker.chunk(SAMPLE_TEXT)
    for c in chunks:
        assert c.char_start >= 0
        assert c.char_end > c.char_start
