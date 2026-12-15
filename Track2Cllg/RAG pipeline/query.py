import re
import time
import sys
import torch
import requests
import os
import json
import logging
from functools import lru_cache
from collections import deque
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from pathlib import Path
from typing import Iterator, Optional

from followup_refs import resolve_followup_query as _resolve_followup_query
from safety_guardrail import CRISIS_RESOURCE_URLS, CRISIS_RESPONSE, is_crisis_message
from source_filters import (
    filter_sources_for_query,
    should_omit_sources_section,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment / Config
# ---------------------------------------------------------------------------
RAG_PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = RAG_PIPELINE_DIR.parent
load_dotenv(PROJECT_DIR / ".env")
RUNPOD_API_KEY      = os.environ.get("RunPod_API_Key", "") or os.environ.get("RUNPOD_API_KEY", "")
RUNPOD_ENDPOINT_URL = os.environ.get("RUNPOD_ENDPOINT_URL", "")

if not RUNPOD_API_KEY or not RUNPOD_ENDPOINT_URL:
    logger.warning("Runpod API key or endpoint URL is not configured")

# RunPod expects /runsync for synchronous calls
_RUNPOD_SYNC_URL = (
    RUNPOD_ENDPOINT_URL.rstrip("/").rsplit("/run", 1)[0] + "/runsync"
    if RUNPOD_ENDPOINT_URL.endswith("/run")
    else RUNPOD_ENDPOINT_URL
)

# ---------------------------------------------------------------------------
# Qdrant / Embedding config
# ---------------------------------------------------------------------------
QDRANT_URL      = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY  = os.environ.get("QDRANT_API_KEY", "")
COLLECTION_NAME = "track2college_docs"
EMBED_MODEL_ID  = "sentence-transformers/multi-qa-mpnet-base-cos-v1"
TOP_K           = 6

# Cosine similarity threshold: documents with score < this are considered
# too dissimilar from the query and treated as out-of-scope.
RELEVANCE_THRESHOLD = 0.35
RUNPOD_CONNECT_TIMEOUT_SECONDS = 10
RUNPOD_STREAM_READ_TIMEOUT_SECONDS = 300

# ---------------------------------------------------------------------------
# Load embedding model once at startup
# ---------------------------------------------------------------------------
embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
embed_model     = AutoModel.from_pretrained(EMBED_MODEL_ID)
device          = "cuda" if torch.cuda.is_available() else "cpu"
embed_model.to(device)

_qdrant_kwargs = {"url": QDRANT_URL or "http://localhost:6333"}
if QDRANT_API_KEY:
    _qdrant_kwargs["api_key"] = QDRANT_API_KEY
client = QdrantClient(**_qdrant_kwargs)


def search_collection(query_emb: list[float], n_results: int) -> dict:
    """Query Qdrant and return a Chroma-compatible result shape."""
    try:
        points = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_emb,
            limit=n_results,
            with_payload=True,
            with_vectors=False,
        ).points
    except Exception as exc:
        logger.exception("Qdrant query failed")
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    documents: list[str] = []
    metadatas: list[dict] = []
    distances: list[float] = []

    for p in points:
        payload = p.payload or {}
        documents.append(str(payload.get("text", "")))
        metadatas.append({
            "chunk_id": payload.get("chunk_id", ""),
            "doc_id": payload.get("doc_id", ""),
            "url": str(payload.get("url") or ""),
            "source": payload.get("source", ""),
            "institution_name": payload.get("institution_name", ""),
            "institution_key": payload.get("institution_key", ""),
            "institution_type": payload.get("institution_type", ""),
            "state": payload.get("state", ""),
        })
        score = float(getattr(p, "score", 0.0) or 0.0)
        # Keep downstream sorting semantics (lower is closer) by converting
        # cosine similarity score to a pseudo-distance.
        distances.append(1.0 - score)

    return {"documents": [documents], "metadatas": [metadatas], "distances": [distances]}


def _retrieve_context(query: str) -> dict:
    query_embedding = get_query_embedding(query)
    return search_collection(query_embedding, TOP_K)


# ---------------------------------------------------------------------------
# Out-of-scope fallback response
# ---------------------------------------------------------------------------
OUT_OF_SCOPE_RESPONSE = (
    "I’m here to help you explore bachelor’s programs and majors offered by "
    "U.S. universities, understand their admission requirements, and explore "
    "government-provided resources for students, including scholarships, "
    "financial aid, education benefits, and other relevant assistance "
    "programs, based on the information available in my database."
)


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------
def get_query_embedding(query_text: str) -> list:
    """Mean-pooled, normalised embedding — same logic as ingestion."""
    inputs = embed_tokenizer(
        [query_text],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        token_embeddings = embed_model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        mean_emb = torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        mean_emb = F.normalize(mean_emb, p=2, dim=1)

    return mean_emb[0].tolist()


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------
def format_context(results: dict) -> tuple[str, list[str]]:
    """Build a readable context string and deduplicated source URL list."""
    context_parts = []
    seen_urls: set[str] = set()
    sources: list[str] = []

    docs   = results["documents"][0]
    metas  = results["metadatas"][0]

    for i, (doc, meta) in enumerate(zip(docs, metas)):
        url = str(meta.get("url") or "").strip()
        context_parts.append(f"--- Passage {i + 1} ---\n{doc}\n")
        if url:
            key = url.lower().rstrip("/")
            if key not in seen_urls:
                seen_urls.add(key)
                sources.append(url)

    return "\n".join(context_parts), sources


def _top_sources_from_results(results: dict, n: int = 3) -> list[str]:
    """
    Return source URLs from only the n closest (most relevant) retrieved
    passages, sorted by ascending cosine distance.

    This is used as the fallback source list when the LLM either produces
    no URLs or produces hallucinated ones that fail the allowlist check.
    Using only the top-n closest passages (instead of all TOP_K) avoids
    surfacing topically-adjacent but irrelevant links (e.g. financial-aid
    pages appearing as sources for a university-admissions question).
    """
    distances = results.get("distances", [[]])[0]
    metas     = results.get("metadatas",  [[]])[0]

    if not distances or not metas:
        return []

    # Pair each passage with its distance and sort closest-first
    ranked = sorted(zip(distances, metas), key=lambda x: x[0])

    seen: set[str] = set()
    top_urls: list[str] = []
    for _dist, meta in ranked[:n]:
        url = str(meta.get("url") or "").strip()
        if url:
            key = url.lower().rstrip("/")
            if key not in seen:
                seen.add(key)
                top_urls.append(url)

    return top_urls


def _is_out_of_scope(results: dict) -> bool:
    """
    Return True if retrieved similarity is too low, meaning the question is
    outside the dataset's scope.

    search_collection() stores pseudo-distance = 1 - cosine_similarity in
    results['distances'][0] so existing downstream logic can stay unchanged.
    """
    raw = results.get("distances")
    if not raw or not isinstance(raw, list) or not raw[0]:
        return True
    distances = raw[0]
    best_distance = min(distances)
    best_similarity = 1.0 - best_distance
    logger.debug(
        "Best cosine similarity %.4f (threshold=%.2f)",
        best_similarity,
        RELEVANCE_THRESHOLD,
    )
    return best_similarity < RELEVANCE_THRESHOLD


# ---------------------------------------------------------------------------
# Conversation history formatting
# ---------------------------------------------------------------------------
def _format_conversation_history(history: list | None) -> str:
    """Format up to the last 4 turns as a compact block for the prompt.
    Returns an empty string when there is no history so the caller can
    skip the section header entirely and save tokens.
    """
    if not history:
        return ""
    turns = []
    for idx, turn in enumerate(history, start=1):
        user_q = str(turn.get("user", "")).strip()
        bot_a  = str(turn.get("bot", "")).strip()
        if user_q or bot_a:
            turns.append(f"Turn {idx}:\nUser: {user_q}\nAssistant: {bot_a}")
    return "\n\n".join(turns)


# ---------------------------------------------------------------------------
# RunPod vLLM call
# ---------------------------------------------------------------------------
def _call_runpod(prompt: str, max_tokens: int = 600) -> str:
    """
    Send the fully-assembled RAG prompt to the RunPod vLLM serverless worker
    and return ONLY the new generated text (completion, not the echoed prompt).

    IMPORTANT: RunPod worker-vllm reads generation parameters directly from
    the top level of the "input" dict.  Nesting them inside "sampling_params"
    is silently ignored by the current worker, causing it to fall back to its
    hardcoded default of 100 tokens — which is why responses were truncated
    even after setting the DEFAULT_MAX_TOKENS env variable on RunPod.
    We also send "sampling_params" as a secondary key for forward-compat with
    any future worker build that switches to that schema.

    RunPod vLLM worker response formats:
      Newer: {"output": {"choices": [{"text": "<prompt+completion>", ...}]}}
      Older: {"output": [{"choices": [{"text": "<prompt+completion>"}]}]}
    vLLM always echoes the full prompt in the text field, so we strip it.
    """
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "input": {
            "prompt": prompt,
            # ── Primary: top-level keys read by worker-vllm ──────────────────
            "max_tokens": max_tokens,
            "max_new_tokens": max_tokens,
            "temperature": 0.1,
            "top_p": 0.9,
            # ── Secondary: sampling_params for forward-compat ────────────────
            "sampling_params": {
                "max_tokens": max_tokens,
                "temperature": 0.1,
                "top_p": 0.9,
            },
        }
    }

    try:
        resp = requests.post(_RUNPOD_SYNC_URL, json=payload, headers=headers, timeout=120)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.exception("Runpod request failed")
        return ""

    # Top-level error
    if isinstance(data, dict) and data.get("error"):
        logger.error("Runpod endpoint returned an error: %s", data["error"])
        return ""

    # ── Handle async / cold-start: runsync may return IN_QUEUE or IN_PROGRESS
    #    instead of the completed result when the worker is cold-starting or
    #    the job takes longer than RunPod's runsync timeout.
    #    In that case, poll /status/{job_id} until COMPLETED.
    status = str(data.get("status", "")).upper()
    job_id = data.get("id", "")

    if status in ("IN_QUEUE", "IN_PROGRESS") and job_id:
        # Derive the base endpoint URL (strip /runsync or /run suffix)
        base_url = _RUNPOD_SYNC_URL.rstrip("/")
        for suffix in ("/runsync", "/run"):
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
                break

        logger.info("Runpod job queued; polling for completion")
        deadline = time.time() + 300  # wait up to 5 minutes
        while time.time() < deadline:
            time.sleep(3)
            try:
                poll_resp = requests.get(
                    f"{base_url}/status/{job_id}",
                    headers=headers,
                    timeout=30,
                )
                poll_resp.raise_for_status()
                data = poll_resp.json()
            except Exception:
                logger.exception("Runpod job status polling failed")
                return ""

            poll_status = str(data.get("status", "")).upper()
            logger.debug("Runpod job status: %s", poll_status)

            if poll_status == "COMPLETED":
                break
            if poll_status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                logger.error("Runpod job ended with status: %s", poll_status)
                return ""
        else:
            logger.error("Timed out waiting for Runpod job completion")
            return ""

    output = data.get("output", data)

    full_text = _extract_vllm_text(output)
    if not full_text:
        logger.error("Runpod returned an unexpected output structure")
        return ""

    # vLLM echoes the full prompt — strip it so we get only the completion.
    if full_text.startswith(prompt):
        completion = full_text[len(prompt):]
    else:
        # Prompt echo not found at start (shouldn't normally happen).
        # Return as-is; generate_answer() will still prepend "Answer:\n".
        completion = full_text

    return completion.strip()


def _runpod_base_url() -> str:
    base_url = _RUNPOD_SYNC_URL.rstrip("/")
    for suffix in ("/runsync", "/run"):
        if base_url.endswith(suffix):
            return base_url[: -len(suffix)]
    return base_url


def _runpod_openai_base_url() -> str:
    endpoint_url = RUNPOD_ENDPOINT_URL.rstrip("/")
    if not endpoint_url:
        endpoint_id = os.getenv("RUNPOD_ENDPOINT_ID", "").strip()
        if not endpoint_id:
            raise RuntimeError("Runpod endpoint URL or ID is not configured")
        endpoint_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    for suffix in ("/openai/v1/chat/completions", "/openai/v1/completions", "/openai/v1/models"):
        if endpoint_url.endswith(suffix):
            return endpoint_url[: -len(suffix)] + "/openai/v1"
    if endpoint_url.endswith("/openai/v1"):
        return endpoint_url
    for suffix in ("/runsync", "/run"):
        if endpoint_url.endswith(suffix):
            endpoint_url = endpoint_url[: -len(suffix)]
            break
    return endpoint_url + "/openai/v1"


@lru_cache(maxsize=1)
def _resolve_runpod_model_name() -> str:
    configured_model = os.getenv("RUNPOD_MODEL_NAME", "").strip()
    if configured_model:
        return configured_model

    try:
        response = requests.get(
            f"{_runpod_openai_base_url()}/models",
            headers={"Authorization": f"Bearer {RUNPOD_API_KEY}"},
            timeout=(
                RUNPOD_CONNECT_TIMEOUT_SECONDS,
                RUNPOD_STREAM_READ_TIMEOUT_SECONDS,
            ),
        )
    except requests.Timeout as error:
        raise TimeoutError(
            "Timed out waiting for the RunPod vLLM model endpoint to start"
        ) from error
    response.raise_for_status()
    model_data = response.json()
    models = model_data.get("data", []) if isinstance(model_data, dict) else []
    model_name = next(
        (
            item.get("id")
            for item in models
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        ),
        None,
    )
    if not model_name:
        raise RuntimeError("Runpod vLLM did not report a served model")
    return model_name


def _call_runpod_openai_stream(prompt: str, max_tokens: int) -> Iterator[str]:
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
    }
    payload = {
        "model": _resolve_runpod_model_name(),
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "top_p": 0.9,
        "stream": True,
    }
    completed = False

    try:
        with requests.post(
            f"{_runpod_openai_base_url()}/completions",
            json=payload,
            headers=headers,
            stream=True,
            timeout=(
                RUNPOD_CONNECT_TIMEOUT_SECONDS,
                RUNPOD_STREAM_READ_TIMEOUT_SECONDS,
            ),
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(chunk_size=1, decode_unicode=False):
                if not raw_line:
                    continue
                if isinstance(raw_line, bytes):
                    raw_line = raw_line.decode("utf-8")
                line = raw_line.strip()
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    completed = True
                    break

                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(f"Invalid JSON in vLLM stream event: {error}") from error
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    raise RuntimeError(f"Runpod vLLM stream returned an error: {event['error']}")

                choices = event.get("choices")
                if isinstance(choices, list) and choices:
                    first_choice = choices[0]
                    if isinstance(first_choice, dict) and first_choice.get("finish_reason"):
                        completed = True
                text = _extract_runpod_stream_text(event)
                if text:
                    yield text
    except requests.Timeout as error:
        raise TimeoutError(
            "Timed out waiting for text from the RunPod vLLM stream"
        ) from error
    except requests.HTTPError:
        raise
    except requests.RequestException as error:
        raise RuntimeError(f"Runpod vLLM response stream failed: {error}") from error

    if not completed:
        raise RuntimeError("Runpod vLLM stream ended before completion")


def _call_runpod_stream(prompt: str, max_tokens: int = 600) -> Iterator[str]:
    """Prefer vLLM's token-level OpenAI SSE stream, with the job-stream API as fallback."""
    try:
        yield from _call_runpod_openai_stream(prompt, max_tokens)
    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response is not None else None
        if status_code not in {404, 405}:
            raise
        logger.warning(
            "Runpod OpenAI stream route is unavailable; using the Serverless job stream"
        )
        yield from _call_runpod_job_stream(prompt, max_tokens)


def _extract_openai_sse_text(raw_text: str) -> Optional[str]:
    if not any(line.lstrip().startswith("data:") for line in raw_text.splitlines()):
        return None

    text_parts = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid JSON in vLLM stream event: {error}") from error
        text_parts.append(_extract_runpod_stream_text(event))
    return "".join(text_parts)


def _extract_runpod_stream_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_extract_runpod_stream_text(item) for item in value)
    if not isinstance(value, dict):
        return ""

    for key in ("delta", "output", "stream"):
        nested = value.get(key)
        if nested is not None:
            text = _extract_runpod_stream_text(nested)
            if text:
                return text

    choices = value.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        delta = choice.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            return delta["content"]
        for key in ("tokens", "text", "content"):
            text = choice.get(key)
            if isinstance(text, list):
                return "".join(str(token) for token in text)
            if isinstance(text, str):
                return text

    for key in ("token", "text", "content", "generated_text"):
        text = value.get(key)
        if isinstance(text, list):
            return "".join(
                _extract_runpod_stream_text(item) if isinstance(item, (dict, list)) else str(item)
                for item in text
            )
        if isinstance(text, str):
            return text
    return ""


def _extract_runpod_stream_sequence(value):
    if isinstance(value, list):
        for item in value:
            sequence = _extract_runpod_stream_sequence(item)
            if sequence is not None:
                return sequence
        return None
    if not isinstance(value, dict):
        return None

    for key in ("sequence", "seq", "event_id"):
        if value.get(key) is not None:
            return value[key]
    metrics = value.get("metrics")
    if isinstance(metrics, dict) and metrics.get("stream_index") is not None:
        return metrics["stream_index"]
    for key in ("output", "stream"):
        sequence = _extract_runpod_stream_sequence(value.get(key))
        if sequence is not None:
            return sequence
    return None


def _iter_answer_text_chunks(chunks: Iterator[str]) -> Iterator[str]:
    buffer = ""
    started = False
    marker = re.compile(r"\n\s*(?:Sources:|Follow-up Questions\b)", re.IGNORECASE)
    marker_prefixes = ("\nSources:", "\nFollow-up Questions")

    for chunk in chunks:
        buffer += chunk
        if not started:
            leading = buffer.lstrip()
            answer_prefix = "Answer:"
            if len(leading) < len(answer_prefix) and answer_prefix.lower().startswith(leading.lower()):
                continue
            prefix_match = re.match(r"^\s*Answer:", buffer, re.IGNORECASE)
            if prefix_match:
                prefix_end = prefix_match.end()
                if buffer.startswith("\r\n", prefix_end):
                    prefix_end += 2
                elif buffer[prefix_end:prefix_end + 1] in {"\r", "\n", " "}:
                    prefix_end += 1
                buffer = buffer[prefix_end:]
            started = True

        match = marker.search(buffer)
        if match:
            if buffer[:match.start()]:
                yield buffer[:match.start()]
            return

        lowered = buffer.lower()
        held_length = 0
        for marker_prefix in marker_prefixes:
            for length in range(1, min(len(marker_prefix), len(buffer)) + 1):
                if lowered.endswith(marker_prefix[:length].lower()):
                    held_length = max(held_length, length)

        safe_length = len(buffer) - held_length
        if safe_length > 0:
            yield buffer[:safe_length]
            buffer = buffer[safe_length:]

    if buffer:
        yield buffer


def _call_runpod_job_stream(prompt: str, max_tokens: int = 600) -> Iterator[str]:
    """Submit a Serverless job and yield its Runpod /stream output."""
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json",
    }
    sampling_params = {
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "top_p": 0.9,
    }
    payload = {
        "input": {
            "prompt": prompt,
            **sampling_params,
            "max_new_tokens": max_tokens,
            "sampling_params": sampling_params,
            "stream": True,
        }
    }
    base_url = _runpod_base_url()

    try:
        response = requests.post(
            f"{base_url}/run",
            json=payload,
            headers=headers,
            timeout=(10, 30),
        )
        response.raise_for_status()
        job = response.json()
    except requests.RequestException as error:
        raise RuntimeError(f"Runpod streaming job submission failed: {error}") from error

    if not isinstance(job, dict) or job.get("error"):
        raise RuntimeError(f"Runpod streaming job submission failed: {job}")
    job_id = job.get("id")
    if not job_id:
        raise RuntimeError("Runpod streaming job did not return a job id")

    stream_url = f"{base_url}/stream/{job_id}"
    emitted_text = ""
    seen_sequences = set()
    deadline = time.monotonic() + 300
    try:
        with requests.get(
            stream_url,
            headers={
                **headers,
                "Accept": "text/event-stream",
                "Accept-Encoding": "identity",
            },
            stream=True,
            timeout=(
                RUNPOD_CONNECT_TIMEOUT_SECONDS,
                RUNPOD_STREAM_READ_TIMEOUT_SECONDS,
            ),
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(chunk_size=1, decode_unicode=False):
                if time.monotonic() > deadline:
                    raise TimeoutError("Runpod stream exceeded the 5-minute response deadline")
                if not raw_line:
                    continue
                if isinstance(raw_line, bytes):
                    raw_line = raw_line.decode("utf-8")
                line = raw_line.strip()
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break

                event = json.loads(line)
                parent = event if isinstance(event, dict) else {}
                parent_status = str(parent.get("status", "")).upper()
                if parent_status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
                    raise RuntimeError(
                        f"Runpod streaming job ended with status {parent_status}: "
                        f"{parent.get('error', '')}"
                    )
                stream_events = (
                    event if isinstance(event, list)
                    else parent.get("stream") if isinstance(parent.get("stream"), list)
                    else [event]
                )

                for stream_event in stream_events:
                    stream_event = (
                        stream_event if isinstance(stream_event, dict)
                        else {"output": stream_event}
                    )
                    status = str(stream_event.get("status", parent_status)).upper()
                    if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
                        error_detail = stream_event.get("error", parent.get("error", ""))
                        raise RuntimeError(
                            f"Runpod streaming job ended with status {status}: {error_detail}"
                        )
                    sequence = _extract_runpod_stream_sequence(stream_event)
                    if sequence is not None:
                        sequence_key = str(sequence)
                        if sequence_key in seen_sequences:
                            continue
                        seen_sequences.add(sequence_key)

                    text = _extract_runpod_stream_text(stream_event)
                    if not text:
                        continue
                    sse_text = _extract_openai_sse_text(text)
                    if sse_text is not None:
                        text = sse_text
                    if not text:
                        continue
                    if text.startswith(prompt):
                        text = text[len(prompt):]
                    delta = text
                    if delta:
                        emitted_text += delta
                        yield delta

    except requests.RequestException as error:
        raise RuntimeError(f"Runpod response stream failed: {error}") from error

    while time.monotonic() < deadline:
        try:
            status_response = requests.get(
                f"{base_url}/status/{job_id}",
                headers=headers,
                timeout=(10, 30),
            )
            status_response.raise_for_status()
            job_status = status_response.json()
        except requests.RequestException as error:
            raise RuntimeError(f"Runpod job status check failed: {error}") from error

        if not isinstance(job_status, dict):
            raise RuntimeError("Runpod job status response was not a JSON object")
        status = str(job_status.get("status", "")).upper()
        if status == "COMPLETED":
            final_text = _extract_vllm_text(job_status.get("output", job_status))
            if final_text.startswith(prompt):
                final_text = final_text[len(prompt):]
            if final_text.startswith(emitted_text):
                delta = final_text[len(emitted_text):]
                if delta:
                    yield delta
            elif final_text and emitted_text:
                raise RuntimeError(
                    "Runpod streamed text does not match the completed job output"
                )
            elif final_text:
                yield final_text
            return
        if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
            raise RuntimeError(
                f"Runpod streaming job ended with status {status}: {job_status.get('error', '')}"
            )
        time.sleep(0.1)
    raise TimeoutError("Runpod streaming job did not complete before the 5-minute deadline")


def _extract_vllm_text(output) -> str:
    """
    Extract generated text from completion, aggregated stream, or OpenAI SSE output.
    """
    if isinstance(output, str):
        sse_text = _extract_openai_sse_text(output)
        return sse_text if sse_text is not None else output

    if isinstance(output, list):
        if all(isinstance(item, str) for item in output):
            combined = "".join(output)
            sse_text = _extract_openai_sse_text(combined)
            return sse_text if sse_text is not None else combined
        return "".join(_extract_vllm_text(item) for item in output)

    def _from_choice(choice: dict) -> str:
        delta = choice.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            return delta["content"]
        # "text" key — plain string (newer worker builds)
        text = choice.get("text")
        if text and isinstance(text, str):
            sse_text = _extract_openai_sse_text(text)
            return sse_text if sse_text is not None else text
        # "tokens" key — list of strings (current RunPod vLLM worker)
        tokens = choice.get("tokens")
        if isinstance(tokens, list) and tokens:
            return "".join(str(t) for t in tokens)
        return ""

    if isinstance(output, dict):
        choices = output.get("choices")
        if isinstance(choices, list) and choices:
            txt = _from_choice(choices[0] if isinstance(choices[0], dict) else {})
            if txt:
                return txt
        for key in ("text", "generated_text", "response", "content"):
            val = output.get(key)
            if val:
                if isinstance(val, list):
                    return _extract_vllm_text(val)
                if isinstance(val, str):
                    sse_text = _extract_openai_sse_text(val)
                    return sse_text if sse_text is not None else val
        nested_output = output.get("output")
        if nested_output is not None:
            return _extract_vllm_text(nested_output)

    return ""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
def _parse_llm_output(
    raw_text: str,
    fallback_sources: list[str],
    context_urls: set[str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """
    Parse the LLM completion into (answer_text, source_urls, followup_questions).

    context_urls: normalised set of URLs extracted from the retrieved context
    passages.  Any URL the LLM emits that is NOT in this set is silently
    dropped — this prevents hallucinated or training-data links from leaking
    into the response regardless of what the model outputs.
    """
    text = raw_text.strip()

    # ── Answer ──
    answer_match = re.search(
        r"Answer:\s*(.*?)(?:\n\s*Sources:|\n\s*Follow-up Questions|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    answer_text = answer_match.group(1).strip() if answer_match else text

    # ── Sources ──
    sources_match = re.search(
        r"Sources:\s*(.*?)(?:\n\s*Follow-up Questions|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    raw_urls: list[str] = []
    if sources_match:
        block = sources_match.group(1)
        raw_urls = re.findall(r"https?://[^\s)\]>\"]+", block)
        if not raw_urls:
            for line in block.splitlines():
                line = line.strip().lstrip("-•* ").strip()
                if line:
                    raw_urls.append(line)

    # ── Allowlist filter ──────────────────────────────────────────────────
    # Keep only URLs that literally appeared in the retrieved context passages.
    # This is the hard enforcement layer — the system prompt alone is not
    # sufficient because models can still hallucinate URLs.
    if context_urls is not None:
        allowed_urls = {url.lower().rstrip("/") for url in context_urls}
        allowed_urls.update(url.lower().rstrip("/") for url in CRISIS_RESOURCE_URLS)
        source_urls = [
            u for u in raw_urls
            if u.lower().rstrip("/") in allowed_urls
        ]
        if not source_urls and raw_urls:
            logger.warning(
                "Discarded %d LLM-provided source URL(s) not present in retrieved context",
                len(raw_urls),
            )
    else:
        source_urls = raw_urls

    # Fall back to vector-store-derived URLs if nothing valid remains
    if not source_urls:
        source_urls = fallback_sources

    # ── Follow-up questions ──
    fup_match = re.search(
        r"Follow-up Questions.*?:\s*(.*)$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    followups: list[str] = []
    if fup_match:
        fup_block = fup_match.group(1)
        for line in fup_block.splitlines():
            line = re.sub(r"^[-•*Q\d.]+\s*", "", line.strip()).strip()
            if line:
                followups.append(line)

    return answer_text, source_urls, followups


# ---------------------------------------------------------------------------
# Context-phrase sanitisation
# ---------------------------------------------------------------------------
_CONTEXT_PHRASES = re.compile(
    r"\b(in the provided context|based on the (provided )?context|"
    r"(as |as per |according to the )?(provided |given )?context|"
    r"mentioned in the context|not mentioned in the context|"
    r"the context (does not|doesn't) (mention|contain|include|provide))\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_SIGNALS = re.compile(
    r"\b(I (don't|do not|cannot|can't) (find|have|provide|answer|help with|address)|"
    r"not (in|within|part of|covered by) (my|the) (knowledge|context|database|scope)|"
    r"outside (my|the) (knowledge|scope|context)|"
    r"no information (about|on|regarding)|"
    r"I('m| am) not (able|designed|trained|equipped))\b",
    re.IGNORECASE,
)


def _sanitize_answer(text: str) -> str:
    """Remove context-reference phrases and trim whitespace."""
    text = _CONTEXT_PHRASES.sub("", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def _answer_is_out_of_scope(answer_text: str) -> bool:
    """Return True if the LLM itself signalled it had no relevant answer."""
    return (
        answer_text.strip() == OUT_OF_SCOPE_RESPONSE.strip()
        or bool(_OUT_OF_SCOPE_SIGNALS.search(answer_text))
    )


# ---------------------------------------------------------------------------
# Response assembly
# ---------------------------------------------------------------------------
def _build_response(
    answer_text: str,
    source_urls: list[str],
    followups: list[str],
    include_sources: bool = True,
) -> str:
    """
    Assemble the final 3-section response with the exact format:

        Answer:
        <text>

        Sources:
        - <url>

        Follow-up Questions you might have:
        Q1. <question>
        Q2. <question>
        Q3. <question>
    """
    # Deduplicate sources
    seen: set[str] = set()
    clean_sources: list[str] = []
    for s in source_urls:
        key = s.strip().lower().rstrip("/")
        if key and key not in seen:
            seen.add(key)
            clean_sources.append(s.strip())
    if not clean_sources and include_sources:
        clean_sources = ["No relevant source available"]

    # Deduplicate & cap follow-ups
    seen_fup: set[str] = set()
    clean_fups: list[str] = []
    for q in followups:
        q = q.strip()
        if q and q.lower() not in seen_fup:
            seen_fup.add(q.lower())
            clean_fups.append(q)
        if len(clean_fups) == 3:
            break

    # Default follow-ups if LLM produced none — kept intentionally vague so
    # they don't mislead; the real fix is the system-prompt rule that forces
    # the LLM to always generate on-topic questions.
    if not clean_fups:
        clean_fups = [
            "Can you tell me more about this topic?",
            "Where can I find more detailed information about this?",
            "Who should I contact if I have more questions about this?",
        ]

    fups_block    = "\n".join(f"Q{i}. {q}" for i, q in enumerate(clean_fups, 1))

    clean_answer = _sanitize_answer(answer_text)
    if not clean_answer:
        return OUT_OF_SCOPE_RESPONSE

    response = f"Answer:\n{clean_answer}\n\n"
    if include_sources:
        sources_block = "\n".join(f"- {s}" for s in clean_sources)
        response += f"Sources:\n{sources_block}\n\n"
    response += f"Follow-up Questions you might have:\n{fups_block}"
    return response


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def _build_rag_prompt(
    query: str,
    context_str: str,
    conversation_history: list | None,
) -> str:
    history_text = _format_conversation_history(conversation_history)
    history_section = (
        f"=== Conversation History ===\n{history_text}\n\n"
        if history_text else ""
    )
    system_prompt = f"""\
You are a college-planning assistant for the Track2College platform.

STRICT RULES — follow every rule without exception:
1. Use ONLY information from the CONTEXT PASSAGES below for factual claims. Do NOT use your own knowledge.
2. Do NOT invent facts, statistics, or URLs.
3. Conversation history is only for resolving follow-up references; it is not evidence for factual claims.
4. If the question cannot be answered from the context, write exactly:
{OUT_OF_SCOPE_RESPONSE}
5. Do NOT say "based on the context", "the context mentions", or similar phrases.
6. Write in plain, friendly language a high school student can understand.
7. Use bullet points (•) or numbered steps when listing multiple items in the answer.
8. SOURCES — obey every sub-rule:
   a. List ONLY URLs that literally appear in the CONTEXT PASSAGES provided below.
   b. Do NOT fabricate, guess, or paraphrase any URL.
   c. Do NOT include any URL from your training data or general knowledge.
   d. If a URL was NOT shown in the context passages, you MUST omit it entirely.
   e. Only include a source if it is directly relevant to the specific answer you gave.
9. Follow-up questions rules (follow ALL of these):
   a. Each follow-up MUST be directly related to the user's current question and the specific
      topic of your answer — do NOT suggest unrelated college topics.
   b. Do NOT include any question that is already answered (fully or partially) in your Answer
      section. Only ask things the student still doesn't know after reading your answer.
   c. Aim for 1–3 questions. It is perfectly fine to write only 1 or 2 if fewer genuinely
      unanswered follow-ups exist. Never exceed 5.
   d. Each follow-up should be a natural next question a student would ask after reading your answer.

REQUIRED OUTPUT FORMAT — copy these exact headers, in this exact order.
Each follow-up question MUST be on its own separate line:

Answer:
<clear, well-structured answer with bullet points where helpful>

Sources:
- <url from context>
- <url from context>

Follow-up Questions you might have:
Q1. <unanswered follow-up — same topic as current question>
Q2. <unanswered follow-up — same topic as current question>  (omit if nothing genuine remains)
Q3. <unanswered follow-up — same topic as current question>  (omit if nothing genuine remains)
EXAMPLE of correct format (content is fictional — note how all 3 follow-ups stay on-topic):
Answer:
To apply for financial aid you need to:
• Complete the FAFSA at studentaid.gov before your state's deadline.
• Gather your family's tax returns and Social Security numbers beforehand.
• Submit the form separately to every college on your list.

Sources:
- https://studentaid.gov/apply-for-aid/fafsa/filling-out

Follow-up Questions you might have:
Q1. What is the FAFSA deadline for my state?
Q2. Do I need to reapply for financial aid every year?
Q3. What happens if my family's income changed since filing taxes?
"""
    user_message = (
        f"{history_section}"
        f"=== Context Passages ===\n{context_str}\n"
        f"=== Current Question ===\n{query}"
    )
    return f"<s>[INST] {system_prompt}\n\n{user_message} [/INST] Answer:\n"


def _finish_rag_response(
    query: str,
    raw_completion: str,
    results: dict,
    sources: list[str],
) -> tuple[str, list[str]]:
    if not raw_completion:
        logger.warning("Runpod returned an empty completion; using the fallback response")
        return OUT_OF_SCOPE_RESPONSE, sources

    llm_output = "Answer:\n" + raw_completion
    context_url_allowlist = {url.lower().rstrip("/") for url in sources}
    top_sources = _top_sources_from_results(results, n=3)
    answer_text, llm_sources, followups = _parse_llm_output(
        llm_output, top_sources, context_urls=context_url_allowlist
    )

    if _answer_is_out_of_scope(answer_text):
        logger.debug("LLM classified query as out of scope")
        return OUT_OF_SCOPE_RESPONSE, sources

    base_sources = llm_sources if llm_sources else top_sources
    final_sources = filter_sources_for_query(query, base_sources)
    include_sources = not should_omit_sources_section(query, base_sources)
    if not final_sources and not include_sources:
        final_sources = []
    elif not final_sources:
        final_sources = base_sources

    return _build_response(answer_text, final_sources, followups, include_sources), final_sources


def generate_answer(
    query: str,
    return_context: bool = False,
    conversation_history: list | None = None,
) -> tuple:
    """
    Full RAG pipeline:
      1. Embed query locally
    2. Retrieve top-K passages from Qdrant
      3. Check relevance threshold → return out-of-scope if needed
      4. Assemble strict prompt
      5. Call RunPod vLLM for completion
      6. Parse & format 3-section response
    """

    if is_crisis_message(query, conversation_history):
        if return_context:
            return CRISIS_RESPONSE, [], []
        return CRISIS_RESPONSE, []

    # ── 1. Embed & Retrieve ──────────────────────────────────────────────────
    results = _retrieve_context(query)

    # ── 2. Out-of-scope check (distance-based) ───────────────────────────────
    if _is_out_of_scope(results):
        distances = results.get("distances", [[]])[0]
        best_similarity = 1.0 - min(distances) if distances else 0.0
        logger.info("Query is out of scope (best similarity=%.3f)", best_similarity)
        if return_context:
            return OUT_OF_SCOPE_RESPONSE, [], []
        return OUT_OF_SCOPE_RESPONSE, []

    context_str, sources = format_context(results)

    if not context_str.strip():
        if return_context:
            return OUT_OF_SCOPE_RESPONSE, [], []
        return OUT_OF_SCOPE_RESPONSE, []

    # ── 3. Build prompt using Mistral [INST] chat template ───────────────────
    full_prompt = _build_rag_prompt(query, context_str, conversation_history)

    # ── 4. Call RunPod vLLM ──────────────────────────────────────────────────
    raw_completion = _call_runpod(full_prompt, max_tokens=1000)

    if not raw_completion:
        logger.warning("Runpod returned an empty completion; using the fallback response")
        if return_context:
            return OUT_OF_SCOPE_RESPONSE, sources, results["documents"][0]
        return OUT_OF_SCOPE_RESPONSE, sources

    response, final_sources = _finish_rag_response(query, raw_completion, results, sources)

    if return_context:
        return response, final_sources, results["documents"][0]
    return response, final_sources


def generate_answer_stream(
    query: str,
    conversation_history: list | None = None,
) -> Iterator[tuple[str, object]]:
    """Yield answer-text deltas followed by the validated final response."""
    if is_crisis_message(query, conversation_history):
        yield "token", CRISIS_RESPONSE
        yield "complete", (CRISIS_RESPONSE, [])
        return

    results = _retrieve_context(query)

    if _is_out_of_scope(results):
        distances = results.get("distances", [[]])[0]
        best_similarity = 1.0 - min(distances) if distances else 0.0
        logger.info("Query is out of scope (best similarity=%.3f)", best_similarity)
        yield "complete", (OUT_OF_SCOPE_RESPONSE, [])
        return

    context_str, sources = format_context(results)
    if not context_str.strip():
        yield "complete", (OUT_OF_SCOPE_RESPONSE, [])
        return

    full_prompt = _build_rag_prompt(query, context_str, conversation_history)
    completion_parts = []

    def collect_completion() -> Iterator[str]:
        for chunk in _call_runpod_stream(full_prompt, max_tokens=1000):
            completion_parts.append(chunk)
            yield chunk

    for chunk in _iter_answer_text_chunks(collect_completion()):
        if chunk:
            yield "token", chunk

    raw_completion = "".join(completion_parts).strip()
    response, final_sources = _finish_rag_response(
        query, raw_completion, results, sources
    )
    yield "complete", (response, final_sources)


# ---------------------------------------------------------------------------
# Convenience wrapper used by api.py
# ---------------------------------------------------------------------------
def get_answer(question: str) -> str:
    response, _ = generate_answer(question)
    return response


# ---------------------------------------------------------------------------
# CLI for quick testing
# ---------------------------------------------------------------------------
def _answer_text_only(full_response: str) -> str:
    """Extract just the Answer section text for compact memory storage.
    Storing only the answer (not Sources/Follow-ups) keeps history turns
    concise so they don't consume the model's limited context window.
    """
    match = re.search(
        r"Answer:\s*(.*?)(?:\n\s*Sources:|\n\s*Follow-up Questions|\Z)",
        full_response,
        re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else full_response.strip()


def _extract_followup_questions(full_response: str) -> list[str]:
    """Parse the Follow-up Questions block from a formatted response.
    Returns a list of question strings (without the Q1./Q2. prefix).
    """
    match = re.search(
        r"Follow-up Questions.*?:\s*(.*)$",
        full_response,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return []
    questions: list[str] = []
    for line in match.group(1).splitlines():
        line = re.sub(r"^[-•*Q\d.]+\s*", "", line.strip()).strip()
        if line:
            questions.append(line)
    return questions


if __name__ == "__main__":
    conversation_memory: deque = deque(maxlen=4)

    print("Track2College chatbot — type 'quit' to exit.")
    print("Conversation memory: last 4 turns")
    print("Tip: type 'Q1', 'q1', or 'question 1' to ask a follow-up question from the previous answer.\n")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"): 
            break
        if not user_input:
            continue

        try:
            memory_snapshot = list(conversation_memory)

            # Resolve shorthand follow-up references (Q1/Q2/Q3, "first one", etc.)
            resolved_input = _resolve_followup_query(user_input, memory_snapshot)

            streamed_answer = False
            answer = ""
            answer_sources = []
            for event, value in generate_answer_stream(
                resolved_input,
                conversation_history=memory_snapshot,
            ):
                if event == "token":
                    if not streamed_answer:
                        print("\nAnswer:\n", end="", flush=True)
                    print(value, end="", flush=True)
                    streamed_answer = True
                elif event == "complete":
                    answer, answer_sources = value

            if streamed_answer:
                metadata = re.search(
                    r"\n\n(?:Sources:|Follow-up Questions\b)",
                    answer,
                    re.IGNORECASE,
                )
                if metadata:
                    print("\n\n" + answer[metadata.start() + 2:])
                else:
                    print()
            else:
                print("\n" + answer)

            # Store: compact answer text + the extracted follow-up questions so
            # the next turn can resolve Q1/Q2/Q3 references correctly.
            conversation_memory.append({
                "user": resolved_input,
                "bot": _answer_text_only(answer),
                "followups": _extract_followup_questions(answer),
            })
        except Exception as exc:
            logger.exception("Chatbot CLI generation failed")
            print("Sorry, I couldn't generate a response. Please try again.")
