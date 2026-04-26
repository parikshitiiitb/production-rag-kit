"""Tests for NLIValidator."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from rag.validator import NLIValidator, ValidationResult


def make_nli_output(label: str, score: float):
    """Simulate transformers pipeline output format."""
    labels = ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]
    return [[{"label": l, "score": score if l == label else (1 - score) / 2} for l in labels]]


@pytest.fixture
def validator():
    with patch("rag.validator.hf_pipeline") as mock_pipe:
        instance = MagicMock()
        mock_pipe.return_value = instance
        v = NLIValidator(threshold=0.72)
        v.nli = instance
        return v


def test_confident_answer(validator):
    validator.nli.return_value = make_nli_output("ENTAILMENT", 0.90)
    result = validator.validate(
        answer="The sky is blue.",
        source_chunks=["The sky appears blue due to Rayleigh scattering."],
    )
    assert isinstance(result, ValidationResult)
    assert result.is_confident is True
    assert result.fallback_message is None


def test_uncertain_answer_flagged(validator):
    validator.nli.return_value = make_nli_output("CONTRADICTION", 0.10)
    result = validator.validate(
        answer="The sky is green.",
        source_chunks=["The sky appears blue due to Rayleigh scattering."],
    )
    assert result.is_confident is False
    assert result.fallback_message is not None


def test_empty_answer_is_not_confident(validator):
    result = validator.validate(answer="", source_chunks=["Some context."])
    assert result.is_confident is False


def test_empty_chunks_is_not_confident(validator):
    result = validator.validate(answer="Some answer.", source_chunks=[])
    assert result.is_confident is False


def test_entailment_score_range(validator):
    validator.nli.return_value = make_nli_output("ENTAILMENT", 0.85)
    result = validator.validate("Answer.", ["Context."])
    assert 0.0 <= result.entailment_score <= 1.0


def test_split_sentences():
    sentences = NLIValidator._split_sentences(
        "First sentence. Second sentence! Third sentence?"
    )
    assert len(sentences) == 3
