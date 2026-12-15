#!/usr/bin/env python3
"""Run cleaning, chunking, metadata creation, embeddings, and Qdrant storage."""
import json
import logging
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

logger = logging.getLogger(__name__)


def run_rag_pipeline() -> None:
    logger.info("RAG pipeline started (skipping scraping)")

    raw_txt = list((PROJECT_DIR / "outputs_aiohttp").glob("*.txt"))
    logger.info("Found %d text files in outputs_aiohttp", len(raw_txt))
    if not raw_txt:
        logger.error("No text files found in outputs_aiohttp; run the scraper first")
        return

    logger.info("Step 1: cleaning documents")
    clean_new_docs()

    cleaned_files = list((RAG_PIPELINE_DIR / "data" / "cleaned").glob("*.txt"))
    logger.info("data/cleaned contains %d files", len(cleaned_files))
    if not cleaned_files:
        logger.error("No cleaned files produced")
        return

    logger.info("Step 2: chunking documents")
    chunk_new_docs()

    chunk_file = RAG_PIPELINE_DIR / "chunk_metadata.json"
    if not chunk_file.exists():
        logger.error("chunk_metadata.json was not created")
        return

    chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
    logger.info("chunk_metadata.json contains %d chunks", len(chunks))
    if not chunks:
        logger.error("chunk_metadata.json is empty")
        return

    logger.info("Step 3: embedding and storing in Qdrant")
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
        logger.info("Qdrant collection track2college_docs contains %d points", count)
    except Exception as exc:
        logger.warning("Could not verify Qdrant point count", exc_info=True)

    logger.info("RAG pipeline complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_rag_pipeline()
