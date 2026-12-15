import json
import logging
import re
import shutil
import tempfile
from pathlib import Path
import tiktoken

logger = logging.getLogger(__name__)

# =========================
# Paths
# =========================
RAG_DIR = Path(__file__).resolve().parents[1]
CLEANED_METADATA_FILE = RAG_DIR / "cleaned_metadata.json"
CHUNK_METADATA_FILE = RAG_DIR / "chunk_metadata.json"

# =========================
# Chunking config (RAG-optimized)
# =========================
CHUNK_SIZE = 250        # LLM tokens
OVERLAP = 60
MIN_TOKENS = 50

# =========================
# LLM tokenizer (generation-aligned)
# =========================
ENCODING_NAME = "cl100k_base"  # GPT-4 / GPT-3.5 compatible
tokenizer = tiktoken.get_encoding(ENCODING_NAME)

CHUNK_FIELDS = (
    "section_heading",
    "topic",
    "subtopic",
    "program_name",
    "applicant_type",
    "policy_name",
    "scholarship_name",
    "academic_year",
    "effective_date",
    "institution_name",
    "institution_type",
    "state",
)

def _backup_write(path: Path, data) -> None:
    if path.exists() and not path.with_suffix(path.suffix + ".bak").exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent or Path('.'), delete=False) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        name = tmp.name
    Path(name).replace(path)

def _extract_terms(text: str, doc: dict) -> dict:
    heading = next((ln.strip().lstrip('#').strip() for ln in text.splitlines() if ln.strip().startswith('#')), None)
    # Metadata is only populated from explicit document metadata or literal text evidence.
    patterns = {
        "program_name": r"(?i)\b(?:program|initiative)\s+(?:called\s+|named\s+)?[\"']?([A-Z][A-Za-z0-9& -]{2,50})",
        "policy_name": r'(?i)\b([A-Z][A-Za-z0-9& -]{2,50}\s+(?:Act|Policy|æ³•))\b',
        "scholarship_name": r'(?i)\b([A-Z][A-Za-z0-9& -]{2,50}\s+Scholarship)\b',
        "academic_year": r'\b(20\d{2}\s*[-â€“/]\s*(?:20)?\d{2})\b',
        "effective_date": r'(?i)\b(?:effective|effective date|takes effect)\s*(?:on|:)?\s*((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|\d{1,2})[^.\n]{0,25})',
        "applicant_type": r'(?i)\b(undocumented students|DACA recipients|transfer students|first-year students|international students|California residents)\b',
    }
    result = {field: doc.get(field) for field in CHUNK_FIELDS}
    result["section_heading"] = heading or doc.get("page_title")
    result["topic"] = result["section_heading"]
    for key, pattern in patterns.items():
        found = re.search(pattern, text)
        if found:
            result[key] = result.get(key) or found.group(1).strip()
    return result

# =========================
# Section-aware splitting
# =========================
def split_by_sections(text: str):
    """
    Split text by markdown-style headings.
    Keeps semantic blocks intact.
    """
    sections = []
    current = []

    for line in text.splitlines():
        if line.strip().startswith(("#", "##", "###")):
            if current:
                sections.append("\n".join(current))
                current = []
        current.append(line)

    if current:
        sections.append("\n".join(current))

    return sections

# =========================
# Token-based chunking (LLM tokenizer)
# =========================
def chunk_text(text: str):
    tokens = tokenizer.encode(text)

    if len(tokens) < MIN_TOKENS:
        return []

    if len(tokens) <= CHUNK_SIZE:
        return [text]

    chunks = []
    stride = max(CHUNK_SIZE - OVERLAP, CHUNK_SIZE // 2)

    for i in range(0, len(tokens), stride):
        chunk_tokens = tokens[i:i + CHUNK_SIZE]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)

        if i + CHUNK_SIZE >= len(tokens):
            break

    return chunks

# =========================
# Main chunking pipeline
# =========================
def chunk_new_docs():
    if not CLEANED_METADATA_FILE.exists():
        logger.warning("No cleaned metadata found at %s", CLEANED_METADATA_FILE)
        return

    with open(CLEANED_METADATA_FILE, "r", encoding="utf-8") as f:
        cleaned_docs = json.load(f)

    chunk_metadata = []
    seen_chunks = set()  # ðŸ”¹ Step 7: deduplication
    global_chunk_counter = 0

    for doc in cleaned_docs:
        doc_id = doc["doc_id"]
        path = Path(doc["cleaned_path"])

        if not path.exists():
            continue

        text = path.read_text(encoding="utf-8")

        # Step 1: section-aware split
        sections = split_by_sections(text)

        heading = None
        for section in sections:
            for line in section.splitlines():
                if line.strip().startswith('#'):
                    heading = line.strip().lstrip('#').strip()
                    break
            chunks = chunk_text(section)
            total_chunks = len(chunks)

            for i, chunk_content in enumerate(chunks):
                # ðŸ”¹ Dedup near-identical chunks (overlap artifacts)
                dedup_key = hash(chunk_content[:200])
                if dedup_key in seen_chunks:
                    continue
                seen_chunks.add(dedup_key)

                chunk_metadata.append({
                    "chunk_id": f"{doc_id}_chunk_{global_chunk_counter}",
                    "doc_id": doc_id,
                    "chunk_index": i,
                    "total_chunks": total_chunks,
                    "url": doc.get("url", ""),
                    "source": doc.get("source", ""),
                    "source_url": doc.get("source_url") or doc.get("canonical_url") or doc.get("url"),
                    "canonical_url": doc.get("canonical_url") or doc.get("url"),
                    "parent_doc_id": doc_id,
                    **_extract_terms(chunk_content, doc),
                    "text": chunk_content
                })

                global_chunk_counter += 1

    _backup_write(CHUNK_METADATA_FILE, chunk_metadata)

    logger.info(
        "Generated %d chunks from %d docs into %s",
        len(chunk_metadata),
        len(cleaned_docs),
        CHUNK_METADATA_FILE,
    )

# =========================
# Entry point
# =========================
if __name__ == "__main__":
    chunk_new_docs()


