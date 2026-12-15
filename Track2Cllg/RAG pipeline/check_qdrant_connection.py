#!/usr/bin/env python3
"""Check Qdrant Cloud connectivity using the project's .env configuration."""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent.parent
COLLECTION_NAME = "track2college_docs"


def main() -> int:
    load_dotenv(PROJECT_DIR / ".env")

    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if not url:
        logger.error("QDRANT_URL is not set in the environment or project .env")
        return 1
    if not api_key:
        logger.error("QDRANT_API_KEY is not set; Qdrant Cloud requires an API key")
        return 1

    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=10)
        collections = client.get_collections().collections
    except Exception as exc:
        logger.exception("Could not connect to Qdrant (%s)", type(exc).__name__)
        return 1

    collection_names = {collection.name for collection in collections}
    logger.info("Connected to Qdrant and authenticated successfully")

    if COLLECTION_NAME in collection_names:
        logger.info("Collection %r exists", COLLECTION_NAME)
    else:
        logger.warning("Collection %r was not found", COLLECTION_NAME)

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
