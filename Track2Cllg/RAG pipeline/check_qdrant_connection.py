#!/usr/bin/env python3
"""Check Qdrant Cloud connectivity using the project's .env configuration."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient


PROJECT_DIR = Path(__file__).resolve().parent.parent
COLLECTION_NAME = "track2college_docs"


def main() -> int:
    load_dotenv(PROJECT_DIR / ".env")

    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if not url:
        print("[error] QDRANT_URL is not set in the environment or project .env.")
        return 1
    if not api_key:
        print("[error] QDRANT_API_KEY is not set; Qdrant Cloud requires an API key.")
        return 1

    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=10)
        collections = client.get_collections().collections
    except Exception as exc:
        print(f"[error] Could not connect to Qdrant ({type(exc).__name__}): {exc}")
        return 1

    collection_names = {collection.name for collection in collections}
    print("[ok] Connected to Qdrant and authenticated successfully.")

    if COLLECTION_NAME in collection_names:
        print(f"[ok] Collection '{COLLECTION_NAME}' exists.")
    else:
        print(f"[warning] Collection '{COLLECTION_NAME}' was not found.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
