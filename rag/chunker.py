"""
Semantic chunker: groups sentences into coherent chunks
using cosine similarity between adjacent sentence embeddings.

Author: Parikshit Sharma
Design: Boundary detection fires when cosine similarity between
        consecutive sentence embeddings drops below `threshold`.
        Ensures each chunk is semantically self-contained.
"""
from __future__ import annotations

import re
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer


@dataclass
class Chunk:
    text: str
    metadata: dict
    char_start: int
    char_end: int
    embedding: Optional[np.ndarray] = field(default=None, repr=False)

    def token_estimate(self) -> int:
        """Rough token estimate: ~4 chars per token."""
        return len(self.text) // 4


class SemanticChunker:
    """
    Splits documents at semantic boundaries rather than fixed token counts.

    Boundary detected when cosine similarity between adjacent sentences
    drops below `threshold`. Consecutive sentences above the threshold
    are merged into one chunk.

    Why this beats fixed-size chunking:
    - Preserves semantic units (argument, paragraph, definition)
    - Avoids splitting mid-concept
    - Reduces retrieval noise: retrieved chunks stay on-topic
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.35,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1500,
    ):
        self.model = SentenceTransformer(model_name)
        self.threshold = similarity_threshold
        self.min_size = min_chunk_size
        self.max_size = max_chunk_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, text: str, metadata: dict | None = None) -> List[Chunk]:
        """Split *text* into semantically coherent chunks.

        Returns a list of Chunk objects with character offsets and the
        supplied metadata attached.
        """
        metadata = metadata or {}
        sentences, offsets = self._split_sentences(text)
        if not sentences:
            return []

        # Embed all sentences in one batched call for efficiency
        embeddings: np.ndarray = self.model.encode(
            sentences, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )

        # Detect semantic boundaries between consecutive sentences
        boundaries = self._detect_boundaries(embeddings)

        # Build raw chunk groups from boundary positions
        groups = self._group_sentences(sentences, offsets, boundaries)

        # Post-process: merge short groups, split oversized ones
        groups = self._merge_short_groups(groups, embeddings, sentences, offsets, boundaries)
        groups = self._split_oversized_groups(groups)

        # Convert to Chunk objects
        chunks: List[Chunk] = []
        for group_sentences, char_start, char_end in groups:
            chunk_text = " ".join(group_sentences).strip()
            if not chunk_text:
                continue
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={**metadata, "chunk_index": len(chunks)},
                    char_start=char_start,
                    char_end=char_end,
                )
            )

        return chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        """Split *text* on sentence boundaries, returning sentences + char offsets.

        Uses a regex-based splitter (works without NLTK/spaCy installed).
        Swap `_regex_sentence_split` for spaCy for superior accuracy.
        """
        return self._regex_sentence_split(text)

    def _regex_sentence_split(
        self, text: str
    ) -> Tuple[List[str], List[Tuple[int, int]]]:
        """Lightweight regex sentence splitter."""
        # Split on '.', '!', '?' followed by whitespace or end of string
        pattern = r"(?<=[.!?])\s+"
        parts = re.split(pattern, text.strip())
        sentences: List[str] = []
        offsets: List[Tuple[int, int]] = []
        cursor = 0
        for part in parts:
            part = part.strip()
            if not part:
                continue
            start = text.find(part, cursor)
            end = start + len(part)
            sentences.append(part)
            offsets.append((start, end))
            cursor = end
        return sentences, offsets

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two *already-normalised* embedding vectors."""
        # Both vectors are L2-normalised via encode(..., normalize_embeddings=True)
        # so cosine similarity == dot product
        return float(np.dot(a, b))

    def _detect_boundaries(self, embeddings: np.ndarray) -> List[int]:
        """Return indices *after* which a new chunk should start.

        A boundary fires at position i when sim(embed[i], embed[i+1]) < threshold.
        """
        boundaries: List[int] = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            if sim < self.threshold:
                boundaries.append(i)
        return boundaries

    def _group_sentences(
        self,
        sentences: List[str],
        offsets: List[Tuple[int, int]],
        boundaries: List[int],
    ) -> List[Tuple[List[str], int, int]]:
        """Collect sentences into groups split at *boundaries*."""
        boundary_set = set(boundaries)
        groups: List[Tuple[List[str], int, int]] = []
        current: List[str] = []
        start_char = offsets[0][0] if offsets else 0
        end_char = offsets[0][1] if offsets else 0

        for i, (sent, (cs, ce)) in enumerate(zip(sentences, offsets)):
            current.append(sent)
            end_char = ce
            if i in boundary_set:
                groups.append((list(current), start_char, end_char))
                current = []
                if i + 1 < len(offsets):
                    start_char = offsets[i + 1][0]

        if current:
            groups.append((current, start_char, end_char))
        return groups

    def _merge_short_groups(
        self,
        groups: List[Tuple[List[str], int, int]],
        embeddings: np.ndarray,
        sentences: List[str],
        offsets: List[Tuple[int, int]],
        boundaries: List[int],
    ) -> List[Tuple[List[str], int, int]]:
        """Merge groups whose combined text is shorter than *min_size* chars."""
        merged: List[Tuple[List[str], int, int]] = []
        for group_sents, cs, ce in groups:
            text = " ".join(group_sents)
            if merged and len(text) < self.min_size:
                prev_sents, prev_cs, _ = merged[-1]
                merged[-1] = (prev_sents + group_sents, prev_cs, ce)
            else:
                merged.append((group_sents, cs, ce))
        return merged

    def _split_oversized_groups(
        self, groups: List[Tuple[List[str], int, int]]
    ) -> List[Tuple[List[str], int, int]]:
        """Hard-split groups that exceed *max_size* at the midpoint sentence."""
        result: List[Tuple[List[str], int, int]] = []
        for group_sents, cs, ce in groups:
            text = " ".join(group_sents)
            if len(text) <= self.max_size or len(group_sents) < 2:
                result.append((group_sents, cs, ce))
                continue
            mid = len(group_sents) // 2
            # Estimate offsets for sub-groups (approximate)
            result.append((group_sents[:mid], cs, cs + len(" ".join(group_sents[:mid]))))
            result.append((group_sents[mid:], cs + len(" ".join(group_sents[:mid])) + 1, ce))
        return result
