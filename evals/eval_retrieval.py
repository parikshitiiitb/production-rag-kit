"""
Retrieval evaluation: Precision@K, Recall@K, MRR.

Author: Parikshit Sharma
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


@dataclass
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k: float
    mrr: float          # Mean Reciprocal Rank
    k: int
    n_queries: int


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of top-k retrieved docs that are relevant."""
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of all relevant docs found in top-k."""
    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    return len(top_k & relevant_set) / len(relevant_set)


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """1 / rank of first relevant document (0 if none found)."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    eval_data: List[Dict[str, Any]],
    retriever_fn,        # Callable[[str], List[str]] → ordered doc_ids
    k: int = 5,
) -> RetrievalMetrics:
    """
    Evaluate retriever over a labelled dataset.

    Args:
        eval_data: List of {"query": str, "relevant_ids": List[str]}
        retriever_fn: Function that takes a query and returns ordered doc IDs.
        k: Cutoff for Precision and Recall.

    Returns:
        RetrievalMetrics aggregated over all queries.
    """
    p_scores, r_scores, rr_scores = [], [], []

    for item in eval_data:
        query = item["query"]
        relevant = item["relevant_ids"]
        retrieved = retriever_fn(query)

        p_scores.append(precision_at_k(retrieved, relevant, k))
        r_scores.append(recall_at_k(retrieved, relevant, k))
        rr_scores.append(reciprocal_rank(retrieved, relevant))

    return RetrievalMetrics(
        precision_at_k=float(np.mean(p_scores)),
        recall_at_k=float(np.mean(r_scores)),
        mrr=float(np.mean(rr_scores)),
        k=k,
        n_queries=len(eval_data),
    )


def load_eval_set(path: str) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text())
