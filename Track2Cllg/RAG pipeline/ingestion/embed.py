import json
import gc
import logging
import os
import uuid
from pathlib import Path
import sys
import torch

logger = logging.getLogger(__name__)

# Add parent directory to path to import load_model if needed, 
# but usually run_pipeline.py runs from root so imports work.
# We will assume this is run from the project root.
PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
from source_filters import institution_key_from_url

def embed_new_chunks():
    try:
        from qdrant_client import QdrantClient, models
    except ImportError:
        logger.error("qdrant-client is not installed")
        return

    CHUNK_METADATA_FILE = Path(__file__).resolve().parents[1] / "chunk_metadata.json"
    QDRANT_URL = os.getenv("QDRANT_URL", "")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
    COLLECTION_NAME = "track2college_docs"

    if not CHUNK_METADATA_FILE.exists():
        logger.warning("No chunk metadata found at %s", CHUNK_METADATA_FILE)
        return

    logger.info("Loading embedding model sentence-transformers/multi-qa-mpnet-base-cos-v1")
    from transformers import AutoTokenizer, AutoModel
    
    model_id = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    
    # Move model to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    logger.info("Connecting to Qdrant at %s", QDRANT_URL or "http://localhost:6333")
    try:
        client_kwargs = {"url": QDRANT_URL or "http://localhost:6333"}
        if QDRANT_API_KEY:
            client_kwargs["api_key"] = QDRANT_API_KEY
        client = QdrantClient(**client_kwargs)
    except Exception as e:
        logger.exception("Failed to connect to Qdrant")
        return

    with open(CHUNK_METADATA_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    logger.info("Processing %d chunks", len(chunks))

    # Keep model batches small while sending larger batches to Qdrant.
    EMBED_BATCH_SIZE = 16
    UPSERT_BATCH_SIZE = 128
    DELETE_BATCH_SIZE = 256
    import torch.nn.functional as F
    from dotenv import load_dotenv

    load_dotenv()

    total_upserted = 0
    collection_ready = False
    doc_id_index_ready = False
    pending_points = []

    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _ensure_doc_id_index() -> None:
        nonlocal doc_id_index_ready

        if doc_id_index_ready:
            return

        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="doc_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        except Exception as index_err:
            message = str(index_err).lower()
            if "already exists" not in message and "duplicate" not in message:
                logger.warning("Failed to create doc_id payload index: %s", index_err)
            else:
                doc_id_index_ready = True
                return

        doc_id_index_ready = True

    if client.collection_exists(COLLECTION_NAME):
        _ensure_doc_id_index()
        doc_ids = sorted({chunk["doc_id"] for chunk in chunks})
        if doc_ids:
            logger.info("Removing previous vectors for %d documents", len(doc_ids))
        for start in range(0, len(doc_ids), DELETE_BATCH_SIZE):
            doc_ids_to_clean = doc_ids[start : start + DELETE_BATCH_SIZE]
            try:
                client.delete(
                    collection_name=COLLECTION_NAME,
                    points_selector=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchAny(any=doc_ids_to_clean),
                            )
                        ]
                    ),
                    wait=True,
                )
            except Exception as del_err:
                if "doesn't exist" not in str(del_err).lower():
                    logger.warning("Failed to delete old document vectors: %s", del_err)

    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i : i + EMBED_BATCH_SIZE]
        batch_texts = [c['text'] for c in batch]
        batch_ids = [c['chunk_id'] for c in batch]
        batch_metadatas = [
            {
                "doc_id": chunk["doc_id"],
                "url": chunk.get("url") or "",
                "source": chunk.get("source") or "",
                "institution_name": chunk.get("institution_name") or "",
                "institution_key": chunk.get("institution_key")
                or institution_key_from_url(chunk.get("url") or ""),
                "institution_type": chunk.get("institution_type") or "",
                "state": chunk.get("state") or "",
            }
            for chunk in batch
        ]

        # Tokenize and embed
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            token_embeddings = outputs.last_hidden_state
            attention_mask = inputs['attention_mask']

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask
            mean_embeddings = F.normalize(mean_embeddings, p=2, dim=1)

            # Move to CPU immediately and free GPU memory
            batch_embeddings = mean_embeddings.cpu().tolist()

        # Free GPU tensors right away
        del inputs, outputs, token_embeddings, attention_mask
        del input_mask_expanded, sum_embeddings, sum_mask, mean_embeddings
        if device == "cuda":
            torch.cuda.empty_cache()

        if not collection_ready:
            vector_size = len(batch_embeddings[0]) if batch_embeddings else 0
            if vector_size == 0:
                logger.warning("Empty embedding batch; skipping")
                continue
            if not client.collection_exists(COLLECTION_NAME):
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                doc_id_index_ready = False
            collection_ready = True
            _ensure_doc_id_index()

        # Buffer points so each Qdrant request carries more than one embed batch.
        points = []
        for cid, emb, meta, text in zip(batch_ids, batch_embeddings, batch_metadatas, batch_texts):
            payload = {
                "chunk_id": cid,
                "doc_id": meta["doc_id"],
                "url": meta["url"],
                "source": meta["source"],
                "institution_name": meta["institution_name"],
                "institution_key": meta["institution_key"],
                "institution_type": meta["institution_type"],
                "state": meta["state"],
                "text": text,
            }
            points.append(
                models.PointStruct(
                    id=_point_id(cid),
                    vector=emb,
                    payload=payload,
                )
            )

        pending_points.extend(points)
        del points

        # Release temporary lists while retaining points for the next upload.
        del batch_embeddings, batch_texts, batch_ids, batch_metadatas, batch

        if len(pending_points) >= UPSERT_BATCH_SIZE:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=pending_points,
                wait=True,
            )
            total_upserted += len(pending_points)
            pending_points.clear()
            gc.collect()

        if (i // EMBED_BATCH_SIZE) % 10 == 0:
            logger.info("Upserted %d / %d chunks", total_upserted, len(chunks))

    if pending_points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=pending_points,
            wait=True,
        )
        total_upserted += len(pending_points)
        pending_points.clear()
        gc.collect()

    logger.info(
        "Successfully embedded %d chunks into Qdrant collection %r",
        total_upserted,
        COLLECTION_NAME,
    )

if __name__ == "__main__":
    embed_new_chunks()
