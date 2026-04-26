"""
Generation evaluation: answer accuracy on a labeled evaluation set.

Metrics:
  - Exact match (strict string equality after normalisation)
  - F1 token overlap (lenient — partial credit for partially correct answers)
  - ROUGE-L (longest common subsequence)
  - Faithfulness rate (% answers flagged confident by NLI validator)

Author: Parikshit Sharma
"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np


@dataclass
class GenerationEvalResult:
    n_questions: int
    exact_match: float          # 0–1
    f1_token: float             # 0–1
    rouge_l: float              # 0–1
    faithfulness_rate: float    # fraction that passed NLI validator
    failures: List[dict] = field(default_factory=list)   # low-confidence answers

    def summary(self) -> str:
        return (
            f"GenerationEval | n={self.n_questions} | "
            f"EM={self.exact_match:.3f} | F1={self.f1_token:.3f} | "
            f"ROUGE-L={self.rouge_l:.3f} | Faithful={self.faithfulness_rate:.3f}"
        )


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation and extra whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(_normalise(prediction) == _normalise(ground_truth))


def f1_token_overlap(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between prediction and ground truth (SQuAD-style)."""
    pred_tokens = _normalise(prediction).split()
    gt_tokens   = _normalise(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)

    common = Counter(pred_tokens) & Counter(gt_tokens)
    n_common = sum(common.values())

    if n_common == 0:
        return 0.0

    precision = n_common / len(pred_tokens)
    recall    = n_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, ground_truth: str) -> float:
    """ROUGE-L: F1 based on longest common subsequence."""
    pred = _normalise(prediction).split()
    gt   = _normalise(ground_truth).split()

    if not pred or not gt:
        return 0.0

    # LCS via dynamic programming
    m, n = len(pred), len(gt)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred[i - 1] == gt[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    precision = lcs / m
    recall    = lcs / n
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class GenerationEvaluator:
    """
    Evaluates RAG answer quality on a labelled question set.

    Each item in eval_data:
        {
            "question": str,
            "ground_truth": str,
            "context_chunks": List[str]   # optional — used for faithfulness
        }

    Usage:
        evaluator = GenerationEvaluator(pipeline)
        result = evaluator.evaluate(eval_data)
        print(result.summary())
    """

    def __init__(
        self,
        pipeline,                          # RAGPipeline instance
        faithfulness_threshold: float = 0.72,
    ):
        self._pipeline = pipeline
        self._threshold = faithfulness_threshold

    def evaluate(
        self,
        eval_data: List[dict],
        verbose: bool = False,
    ) -> GenerationEvalResult:
        """Run full generation eval over all items in *eval_data*."""
        em_scores, f1_scores, rl_scores = [], [], []
        n_faithful = 0
        failures = []

        for item in eval_data:
            question = item["question"]
            ground_truth = item["ground_truth"]

            response = self._pipeline.query(question)
            prediction = response.answer

            em = exact_match(prediction, ground_truth)
            f1 = f1_token_overlap(prediction, ground_truth)
            rl = rouge_l(prediction, ground_truth)

            em_scores.append(em)
            f1_scores.append(f1)
            rl_scores.append(rl)

            if response.confident:
                n_faithful += 1
            else:
                failures.append({
                    "question": question,
                    "prediction": prediction,
                    "ground_truth": ground_truth,
                    "nli_score": response.nli_score,
                    "f1": f1,
                })

            if verbose:
                print(f"Q: {question[:60]}…")
                print(f"  EM={em:.2f} F1={f1:.2f} ROUGE-L={rl:.2f} confident={response.confident}")

        return GenerationEvalResult(
            n_questions=len(eval_data),
            exact_match=float(np.mean(em_scores)),
            f1_token=float(np.mean(f1_scores)),
            rouge_l=float(np.mean(rl_scores)),
            faithfulness_rate=n_faithful / len(eval_data) if eval_data else 0.0,
            failures=failures,
        )


def load_eval_set(path: str) -> List[dict]:
    return json.loads(Path(path).read_text())
