#!/usr/bin/env python3
"""Run cleaning, chunking, metadata creation, embeddings, and Qdrant storage."""
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

RAG_PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = RAG_PIPELINE_DIR.parent
load_dotenv(PROJECT_DIR / ".env")

sys.path.insert(0, str(RAG_PIPELINE_DIR))
sys.path.insert(0, str(PROJECT_DIR))

from ingestion.clean import clean_new_docs
from ingestion.chunk import chunk_new_docs
from ingestion.embed import embed_new_chunks


def run_rag_pipeline() -> None:
    print("=== RAG PIPELINE START (skip scraping) ===")

    raw_txt = list((PROJECT_DIR / "outputs_aiohttp").glob("*.txt"))
    print(f"[info] Found {len(raw_txt)} .txt files in outputs_aiohttp/")
    if not raw_txt:
        print("[stop] No .txt files found in outputs_aiohttp/ - run scraper first")
        return

    print("\n[Step 1] Cleaning docs...")
    clean_new_docs()

    cleaned_files = list((RAG_PIPELINE_DIR / "data" / "cleaned").glob("*.txt"))
    print(f"[info] data/cleaned/ has {len(cleaned_files)} files")
    if not cleaned_files:
        print("[stop] No cleaned files produced - check clean.py logs above")
        return

    print("\n[Step 2] Chunking docs...")
    chunk_new_docs()

    chunk_file = RAG_PIPELINE_DIR / "chunk_metadata.json"
    if not chunk_file.exists():
        print("[stop] chunk_metadata.json was not created")
        return

    chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
    print(f"[info] chunk_metadata.json has {len(chunks)} chunks")
    if not chunks:
        print("[stop] chunk_metadata.json is empty — check chunk.py logs above")
        return

    print("\n[Step 3] Embedding and storing in Qdrant...")
    embed_new_chunks()

    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(
            url=os.getenv("QDRANT_URL", "") or "http://localhost:6333",
            api_key=os.getenv("QDRANT_API_KEY") or None,
        )
        count = client.count(
            collection_name="track2college_docs",
            exact=True,
        ).count
        print(f"\n[ok] Qdrant 'track2college_docs' contains {count} points")
    except Exception as exc:
        print(f"\n[warning] Could not verify Qdrant point count: {exc}")

    print("\n=== RAG PIPELINE COMPLETE ===")


if __name__ == "__main__":
    run_rag_pipeline()
