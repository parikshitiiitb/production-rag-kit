"""
CLI entry point: chunk documents, embed them, and store in Weaviate.

Usage:
    python -m rag.ingest --docs ./sample-docs --collection my_kb

Author: Parikshit Sharma
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from .chunker import SemanticChunker, Chunk
from .embedder import get_embedder
from .retriever import WeaviateRetriever


SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".html"}


def load_documents(docs_dir: str) -> List[Dict[str, Any]]:
    """Recursively load all text files from *docs_dir*."""
    docs = []
    for path in Path(docs_dir).rglob("*"):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            docs.append({"text": text, "source": str(path.relative_to(docs_dir))})
        except OSError as exc:
            print(f"  [WARN] Could not read {path}: {exc}")
    return docs


def ingest(
    docs_dir: str,
    collection: str,
    weaviate_url: str,
    embedder_provider: str = "local",
    batch_size: int = 64,
) -> None:
    """Full ingest pipeline: load -> chunk -> embed -> store."""

    print(f"Loading documents from: {docs_dir}")
    documents = load_documents(docs_dir)
    print(f"  Loaded {len(documents)} document(s)")

    chunker = SemanticChunker(
        similarity_threshold=0.35,
        min_chunk_size=100,
        max_chunk_size=1500,
    )
    embedder = get_embedder(provider=embedder_provider)
    retriever = WeaviateRetriever(url=weaviate_url, collection_name=collection)
    retriever.ensure_collection()

    all_texts: List[str] = []
    all_meta: List[Dict[str, Any]] = []

    print("Chunking documents…")
    for doc in documents:
        chunks: List[Chunk] = chunker.chunk(
            doc["text"],
            metadata={"source": doc["source"], "collection_tag": collection},
        )
        for chunk in chunks:
            all_texts.append(chunk.text)
            all_meta.append(chunk.metadata)

    print(f"  Created {len(all_texts)} chunk(s)")

    print("Embedding chunks…")
    import numpy as np
    embeddings = embedder.embed(all_texts)  # (N, dim)

    print(f"Storing {len(all_texts)} chunks in Weaviate collection '{collection}'…")
    # Process in batches to avoid memory spikes
    for i in range(0, len(all_texts), batch_size):
        batch_t = all_texts[i: i + batch_size]
        batch_e = embeddings[i: i + batch_size]
        batch_m = all_meta[i: i + batch_size]
        retriever.upsert_chunks(batch_t, batch_e, batch_m)
        print(f"  Stored batch {i // batch_size + 1} / {len(all_texts) // batch_size + 1}")

    retriever.close()
    print("Ingest complete ✓")


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into RAG knowledge base")
    parser.add_argument("--docs", required=True, help="Directory of documents to ingest")
    parser.add_argument("--collection", default="default", help="Weaviate collection name")
    parser.add_argument(
        "--weaviate-url",
        default=os.getenv("WEAVIATE_URL", "http://localhost:8080"),
    )
    parser.add_argument("--embedder", default="local", choices=["local", "openai"])
    args = parser.parse_args()

    ingest(
        docs_dir=args.docs,
        collection=args.collection,
        weaviate_url=args.weaviate_url,
        embedder_provider=args.embedder,
    )


if __name__ == "__main__":
    main()
