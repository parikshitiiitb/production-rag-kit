"""
NLI-based hallucination validator.

Checks whether generated answers are entailed by retrieved source chunks
using a cross-encoder NLI model (DeBERTa-v3).

Author: Parikshit Sharma
Design:
  - Premise  = concatenated source chunks
  - Hypothesis = each sentence of the generated answer
  - Verdict: ENTAILMENT score >= threshold => confident; else flagged
  - Per-sentence attribution gives debugging granularity
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from transformers import pipeline as hf_pipeline


@dataclass
class ValidationResult:
    answer: str
    is_confident: bool
    entailment_score: float
    flagged_sentences: List[str]
    fallback_message: Optional[str] = None


class NLIValidator:
    """
    Post-generation validator using Natural Language Inference.

    Flags answers where the model synthesised beyond what sources support.

    Typical usage:
        validator = NLIValidator()
        result = validator.validate(answer, source_chunks)
        if not result.is_confident:
            return result.fallback_message
    """

    DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-base"
    CONFIDENCE_THRESHOLD = 0.72
    FALLBACK_MESSAGE = (
        "I found relevant information but cannot confirm this answer "
        "with high confidence. Please review the source documents."
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        threshold: float = CONFIDENCE_THRESHOLD,
        device: int = -1,  # -1 = CPU, 0 = first GPU
    ):
        self.nli = hf_pipeline(
            "text-classification",
            model=model_name,
            device=device,
            top_k=None,  # Return all labels so we can pick ENTAILMENT
        )
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self, answer: str, source_chunks: List[str]
    ) -> ValidationResult:
        """Validate answer against source chunks.

        Args:
            answer: The LLM-generated answer string.
            source_chunks: The retrieved context passages used to generate it.

        Returns:
            ValidationResult with confidence flag and any flagged sentences.
        """
        if not answer.strip() or not source_chunks:
            return ValidationResult(
                answer=answer,
                is_confident=False,
                entailment_score=0.0,
                flagged_sentences=[answer],
                fallback_message=self.FALLBACK_MESSAGE,
            )

        # Build a single premise from all retrieved chunks
        premise = " ".join(chunk.strip() for chunk in source_chunks)

        # Score the full answer against the concatenated premise
        full_score = self._nli_entailment_score(premise, answer)

        # Per-sentence attribution for fine-grained debugging
        sentences = self._split_sentences(answer)
        flagged: List[str] = []
        for sent in sentences:
            sent_score = self._sentence_attribution_score(sent, source_chunks)
            if sent_score < self.threshold:
                flagged.append(sent)

        is_confident = full_score >= self.threshold and len(flagged) == 0

        return ValidationResult(
            answer=answer,
            is_confident=is_confident,
            entailment_score=full_score,
            flagged_sentences=flagged,
            fallback_message=None if is_confident else self.FALLBACK_MESSAGE,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _nli_entailment_score(self, premise: str, hypothesis: str) -> float:
        """Return the ENTAILMENT probability for (premise, hypothesis)."""
        # Truncate to avoid exceeding model max-length (512 tokens for DeBERTa)
        premise_trunc = premise[:2000]
        hypothesis_trunc = hypothesis[:500]

        raw = self.nli(f"{premise_trunc} [SEP] {hypothesis_trunc}")
        # raw is a list of lists: [[{'label': ..., 'score': ...}, ...]]
        label_scores = raw[0] if isinstance(raw[0], list) else raw
        for item in label_scores:
            if item["label"].upper() in ("ENTAILMENT", "entailment"):
                return item["score"]
        return 0.0

    def _sentence_attribution_score(
        self, sentence: str, chunks: List[str]
    ) -> float:
        """Score how well a single answer sentence is supported by any one chunk.

        Returns the maximum entailment score across all source chunks.
        This is more lenient than requiring joint entailment (appropriate
        when information is spread across multiple retrieved passages).
        """
        scores = [
            self._nli_entailment_score(chunk, sentence) for chunk in chunks
        ]
        return max(scores, default=0.0)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Minimal regex sentence splitter for attribution checking."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s for s in sentences if s.strip()]
