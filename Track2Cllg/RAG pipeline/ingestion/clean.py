import os
import json
import re
import hashlib
import logging
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

DOCUMENT_FIELDS = ("institution_name", "state", "institution_type", "page_title", "content_category", "degree_level", "canonical_url", "source_url", "source_authority")

def _backup(path: Path) -> None:
    if path.exists():
        backup = path.with_suffix(path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)

def _atomic_json(path: Path, data) -> None:
    _backup(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)

def _document_metadata(source: dict, text: str) -> dict:
    result = {field: source.get(field) for field in DOCUMENT_FIELDS}
    result["source_url"] = source.get("source_url") or source.get("final_url") or source.get("url")
    result["canonical_url"] = source.get("canonical_url") or source.get("final_url") or source.get("url")
    result["page_title"] = source.get("page_title") or None
    result["institution_name"] = source.get("institution_name") or None
    result["state"] = source.get("state") or None
    result["institution_type"] = source.get("institution_type") or None
    result["content_category"] = source.get("content_category") or None
    result["degree_level"] = source.get("degree_level") or None
    result["source_authority"] = source.get("source_authority") or None
    return result

RAG_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = RAG_DIR.parent
RAW_DIR = PROJECT_DIR / "outputs_aiohttp"
METADATA_FILE = PROJECT_DIR / "scraped_metadata.json"   # Optional: used to pull url/source metadata
CLEANED_DIR = RAG_DIR / "data" / "cleaned"
CLEANED_METADATA_FILE = RAG_DIR / "cleaned_metadata.json"

def clean_text(text: str) -> str:
    """Basic text cleaning."""
    # Remove excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def clean_new_docs():
    """
    Primary source of truth: scan ALL .txt files in outputs_aiohttp/.
    Use scraped_metadata.json only to look up url/source for known files.
    Any file not in scraped_metadata.json is treated as a manual upload.
    """
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    # Build a lookup: filename → metadata entry (url, source, doc_id)
    meta_by_filename = {}
    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r") as f:
                raw_metadata = json.load(f)
            for item in raw_metadata:
                if item.get("status") != "success":
                    continue
                fp = item.get("file_path", "")
                if not fp:
                    continue
                fname = Path(fp).name
                # Only register a filename once (first occurrence wins)
                if fname not in meta_by_filename:
                    meta_by_filename[fname] = {
                        "doc_id": item["doc_id"],
                        "url": item.get("url", ""),
                        "source": item.get("source", "web"),
                        **{field: item.get(field) for field in DOCUMENT_FIELDS},
                        "final_url": item.get("final_url"),
                    }
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Could not fully parse %s", METADATA_FILE, exc_info=True)

    # Load existing cleaned_metadata to update in-place
    cleaned_metadata = []
    if CLEANED_METADATA_FILE.exists():
        try:
            with open(CLEANED_METADATA_FILE, "r") as f:
                cleaned_metadata = json.load(f)
        except json.JSONDecodeError:
            cleaned_metadata = []

    existing_map = {item["doc_id"]: i for i, item in enumerate(cleaned_metadata)}

    new_items_count = 0
    updated_items_count = 0
    skipped_count = 0

    if not RAW_DIR.exists():
        logger.error("Raw directory not found: %s", RAW_DIR)
        return

    txt_files = sorted(RAW_DIR.glob("*.txt"))
    logger.info("Found %d text files in %s", len(txt_files), RAW_DIR)

    for file_path in txt_files:
        fname = file_path.name

        if fname in meta_by_filename:
            # Known file from scraped_metadata.json
            meta = meta_by_filename[fname]
            doc_id = meta["doc_id"]
            url = meta["url"]
            source = meta["source"]
        else:
            # Unknown file — treat as manual upload; generate stable ID from filename
            file_id_hash = hashlib.md5(fname.encode("utf-8")).hexdigest()
            doc_id = f"manual_{file_id_hash}"
            url = None
            source = "manual_upload"

        text = file_path.read_text(encoding="utf-8", errors="replace")
        cleaned_text = clean_text(text)

        if not cleaned_text.strip():
            skipped_count += 1
            continue  # Skip effectively empty files

        cleaned_filename = f"{doc_id}.txt"
        cleaned_path = CLEANED_DIR / cleaned_filename
        cleaned_path.write_text(cleaned_text, encoding="utf-8")

        new_entry = {
            "doc_id": doc_id,
            "url": url,
            "source": source,
            "cleaned_path": str(cleaned_path),
            **_document_metadata(meta if fname in meta_by_filename else {}, cleaned_text),
        }

        if doc_id in existing_map:
            cleaned_metadata[existing_map[doc_id]] = new_entry
            updated_items_count += 1
        else:
            cleaned_metadata.append(new_entry)
            existing_map[doc_id] = len(cleaned_metadata) - 1
            new_items_count += 1

    _atomic_json(CLEANED_METADATA_FILE, cleaned_metadata)

    logger.info(
        "Cleaning complete: %d new, %d updated, %d skipped (empty); metadata: %s",
        new_items_count,
        updated_items_count,
        skipped_count,
        CLEANED_METADATA_FILE,
    )
    logger.info("Total cleaned metadata entries: %d", len(cleaned_metadata))

if __name__ == "__main__":
    clean_new_docs()
