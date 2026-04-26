"""
LLM generation layer with exponential-backoff retry, streaming support,
and structured prompt construction from retrieved context.

Author: Parikshit Sharma
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterator, List, Optional

import openai
from openai import OpenAI


@dataclass
class GenerationResult:
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


SYSTEM_PROMPT = """You are a precise, grounded assistant. Answer the user's question
using ONLY the context provided below. If the context does not contain enough
information to answer confidently, say so explicitly — do not speculate.

Context:
{context}
"""


class LLMGenerator:
    """
    Wraps OpenAI Chat Completions with:
    - Structured prompt construction (context injection)
    - Exponential-backoff retry on rate limits / transient errors
    - Configurable latency budget (will raise if exceeded)
    - Optional streaming for low-TTFB responses
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        latency_budget_ms: float = 5000,
        max_retries: int = 3,
        api_key: Optional[str] = None,
    ):
        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.latency_budget_ms = latency_budget_ms
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self, query: str, context_chunks: List[str]
    ) -> GenerationResult:
        """Generate an answer grounded in *context_chunks*.

        Retries on retryable API errors with exponential backoff.
        Raises TimeoutError if latency budget is exceeded.
        """
        context = self._format_context(context_chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
            {"role": "user", "content": query},
        ]

        t0 = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                if latency_ms > self.latency_budget_ms:
                    raise TimeoutError(
                        f"Generation exceeded budget: {latency_ms:.0f}ms "
                        f"> {self.latency_budget_ms}ms"
                    )

                return GenerationResult(
                    answer=response.choices[0].message.content.strip(),
                    model=response.model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    latency_ms=latency_ms,
                )

            except openai.RateLimitError as exc:
                last_exc = exc
                wait = 2 ** attempt
                time.sleep(wait)
            except openai.APIError as exc:
                last_exc = exc
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(1)

        raise RuntimeError(f"Generation failed after {self.max_retries} retries") from last_exc

    def stream(self, query: str, context_chunks: List[str]) -> Iterator[str]:
        """Streaming generation — yields tokens as they arrive."""
        context = self._format_context(context_chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
            {"role": "user", "content": query},
        ]
        with self._client.chat.completions.stream(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        ) as stream:
            for text in stream.text_stream:
                yield text

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(chunks: List[str]) -> str:
        """Format chunks as a numbered list for the system prompt."""
        return "\n\n".join(
            f"[{i + 1}] {chunk.strip()}" for i, chunk in enumerate(chunks)
        )
