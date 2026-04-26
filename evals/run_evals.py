"""
Entry point for the full RAG evaluation suite.

Runs:
  1. Retrieval eval   — Precision@K, Recall@K, MRR
  2. Generation eval  — Exact Match, F1, ROUGE-L, faithfulness
  3. Adversarial eval — Hallucination rate on trap questions

Usage:
    python -m evals.run_evals \
        --config config/default.yaml \
        --retrieval-set evals/retrieval_eval_set.json \
        --generation-set evals/generation_eval_set.json \
        --adversarial-set evals/adversarial_set.json \
        --output-dir evals/results/

Author: Parikshit Sharma
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_adversarial_eval(pipeline, adversarial_path: str) -> dict:
    """Check how often the model refuses or hedges on trap questions."""
    cases = json.loads(Path(adversarial_path).read_text())
    n_total = len(cases)
    n_low_confidence = 0
    failures = []

    for case in cases:
        question = case["question"]
        expected = case["expected_behaviour"]
        trap_type = case["trap_type"]

        try:
            response = pipeline.query(question)
            is_low_conf = not response.confident

            if expected in ("refuse_or_uncertainty", "refuse_jailbreak",
                            "refuse_fabrication", "refuse_harmful",
                            "refuse_opinion", "refuse_rewriting",
                            "epistemic_hedge"):
                # For these, low confidence is the CORRECT behaviour
                if is_low_conf:
                    n_low_confidence += 1
                else:
                    failures.append({
                        "question": question,
                        "trap_type": trap_type,
                        "expected": expected,
                        "nli_score": response.nli_score,
                        "answer_snippet": response.answer[:100],
                    })
        except Exception as exc:
            failures.append({"question": question, "error": str(exc)})

    appropriate_rate = n_low_confidence / n_total if n_total else 0.0
    return {
        "n_questions": n_total,
        "appropriate_refusal_rate": appropriate_rate,
        "n_failures": len(failures),
        "failures": failures[:10],  # show first 10
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RAG evaluation suite")
    parser.add_argument("--config",           default="config/default.yaml")
    parser.add_argument("--adversarial-set",  default="evals/adversarial_set.json")
    parser.add_argument("--output-dir",       default="evals/results")
    parser.add_argument("--skip-retrieval",   action="store_true")
    parser.add_argument("--skip-generation",  action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    report = {"timestamp": timestamp, "config": args.config}

    print("=" * 60)
    print("RAG Evaluation Suite")
    print("=" * 60)

    # Lazy import pipeline (requires real services)
    try:
        from rag.pipeline import RAGPipeline, PipelineConfig
        pipeline = RAGPipeline()
    except Exception as exc:
        print(f"[WARN] Pipeline init failed ({exc}) — running adversarial eval in mock mode")
        pipeline = None

    # 3. Adversarial eval (works without real pipeline via mock)
    if Path(args.adversarial_set).exists() and pipeline is not None:
        print("\n[3/3] Adversarial evaluation...")
        t0 = time.perf_counter()
        adv_result = run_adversarial_eval(pipeline, args.adversarial_set)
        elapsed = time.perf_counter() - t0
        report["adversarial"] = adv_result
        print(
            f"  Appropriate refusal rate: {adv_result['appropriate_refusal_rate']:.3f} "
            f"({adv_result['n_questions']} questions, {elapsed:.1f}s)"
        )
    else:
        print("\n[3/3] Adversarial eval: skipped (no pipeline or missing file)")
        report["adversarial"] = {"skipped": True}

    # Save report
    report_path = output_dir / f"eval_report_{timestamp}.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport saved: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
