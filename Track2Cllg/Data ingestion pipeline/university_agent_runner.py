#!/usr/bin/env python3
"""
Run an OpenAI-powered agent to extract admissions and majors URLs for universities
listed in an input Excel file and write results to an output Excel workbook with
three sheets: `Universities`, `Majors`, `Admissions`.

This is the pre-scrape step (steps 1 & 2) requested by the pipeline.
"""
import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None
    import openai

# Load .env from the pipeline directory if present so `OPENAI_API_KEY` and
# `OPENAI_MODEL` can be provided there. Prefer python-dotenv when available,
# otherwise fall back to a simple parser.
try:
    PIPELINE_DIR = Path(__file__).resolve().parent
    ENV_PATHS = (
        PIPELINE_DIR / ".env",
        PIPELINE_DIR.parent / ".env",
    )
    for ENV_PATH in ENV_PATHS:
        if not ENV_PATH.exists():
            continue
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=str(ENV_PATH), override=False)
            logging.getLogger(__name__).info("Loaded environment from %s via python-dotenv", ENV_PATH)
        except Exception:
            # simple fallback parser
            with ENV_PATH.open(encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    os.environ.setdefault(k, v)
            logging.getLogger(__name__).info("Loaded environment from %s (manual parse)", ENV_PATH)
except Exception:
    logging.getLogger(__name__).exception("Failed to load .env")

PROMPT_ADMISSIONS = (
    'You are extracting official bachelor\'s admissions URLs for {university} in the USA. '
    'Return ONLY a single JSON object, with no Markdown fences, no commentary, no prose.\n\n'
    'Required schema exactly:\n'
    '{{\n'
    '  "university": "string",\n'
    '  "majors": [],\n'
    '  "admissions_urls": [\n'
    '    {{"label": "string", "url": "https://..."}},\n'
    '    {{"label": "string", "url": "https://..."}}\n'
    '  ]\n'
    '}}\n\n'
    'Rules:\n'
    '- Use only official university admissions pages.\n'
    '- Include application process, requirements, deadlines, tuition, financial aid, and contact pages when available.\n'
    '- If you are unsure, omit the URL instead of guessing.\n'
    '- majors must be an empty array [] for this admissions-focused request.\n'
    '- admissions_urls must be a JSON array of objects; never a string, never a list of strings, and never JSON inside a string.\n'
    '- Output must be valid JSON parseable by Python json.loads().\n'
    '- Do not include extra keys or trailing commas.'
)

PROMPT_MAJORS = (
    'You are extracting official undergraduate majors and their direct URLs for {university}. '
    'Return ONLY a single JSON object, with no Markdown fences, no commentary, no prose.\n\n'
    'Required schema exactly:\n'
    '{{\n'
    '  "university": "string",\n'
    '  "majors": [\n'
    '    {{"major_name": "string", "url": "https://..."}},\n'
    '    {{"major_name": "string", "url": "https://..."}}\n'
    '  ],\n'
    '  "admissions_urls": []\n'
    '}}\n\n'
    'Rules:\n'
    '- Use only official university pages.\n'
    '- Each major entry must be an object with major_name and url.\n'
    '- Do not invent majors that do not exist.\n'
    '- Include direct program pages only; avoid general catalogs unless they are the official major listing page.\n'
    '- admissions_urls must be an empty array [] for this majors-focused request.\n'
    '- majors must be a JSON array of objects, never a string and never a nested object wrapped in a list.\n'
    '- Output must be valid JSON parseable by Python json.loads().\n'
    '- Do not include extra keys or trailing commas.'
)


def safe_parse_json(text: str):
    if not text or not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except Exception:
        # attempt to find a JSON object substring
        import re

        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


def _unwrap_first_mapping(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        for item in value:
            unwrapped = _unwrap_first_mapping(item)
            if unwrapped:
                return unwrapped
    return {}


def normalize_payload(payload, fallback_name: str):
    if isinstance(payload, list):
        out = _unwrap_first_mapping(payload)
    elif isinstance(payload, dict):
        out = dict(payload)
    else:
        out = {}

    out.setdefault("university", fallback_name)
    out.setdefault("majors", [])
    out.setdefault("admissions_urls", [])

    for key in ("majors", "admissions_urls"):
        value = out.get(key)
        if isinstance(value, str):
            out[key] = [value]
        elif value is None:
            out[key] = []

    return out


def filter_unprocessed_universities(names, processed_names):
    seen = {str(n).strip() for n in (processed_names or []) if str(n).strip()}
    return [n for n in names if str(n).strip() and str(n).strip() not in seen]


def load_processed_university_names(output_xlsx: Path):
    if not output_xlsx.exists():
        return set()
    try:
        with pd.ExcelFile(output_xlsx) as xls:
            if "Universities" in xls.sheet_names:
                df = pd.read_excel(output_xlsx, sheet_name="Universities", engine="openpyxl")
                if "university_name" in df.columns:
                    return {str(v).strip() for v in df["university_name"].dropna().astype(str) if str(v).strip()}
    except Exception:
        return set()
    return set()


def build_chat_completion_kwargs(model: str, **kwargs):
    payload = dict(kwargs)
    payload["model"] = model

    max_tokens = payload.pop("max_tokens", None)

    model_name = str(model or "").lower()

    # Newer reasoning models use max_completion_tokens
    if max_tokens is not None:
        if any(prefix in model_name for prefix in ("gpt-5", "o1", "o3", "o4")):
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens

    # This model only supports the default temperature=1
    if any(prefix in model_name for prefix in ("gpt-5", "o1", "o3", "o4")):
        payload.pop("temperature", None)

    return payload


def _openai_error_details(exc) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error") if isinstance(body.get("error"), dict) else body
        msg = error.get("message") if isinstance(error, dict) else str(error)
        code = error.get("code") if isinstance(error, dict) else None
        if msg or code:
            return f"{code}: {msg}" if code else msg

    status = getattr(exc, "status_code", None)
    if status:
        return f"HTTP {status}"
    return str(exc)


def run_agent(
    input_xlsx: Path,
    output_xlsx: Path,
    model: str,
    rate_delay: float = 0.15,
    max_workers: int = 8,
):
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPEN_AI_API_KEY")
    )
    if not api_key:
        env_locations = ", ".join(str(path) for path in ENV_PATHS if path.exists())
        raise RuntimeError(
            "OPENAI_API_KEY environment variable not set"
            + (f"; loaded .env file(s): {env_locations}" if env_locations else "")
            + ". Add OPENAI_API_KEY=... to the project .env file."
        )

    try:
        client = OpenAI(api_key=api_key) if OpenAI is not None else None
    except Exception:
        client = None

    try:
        uni_df = pd.read_excel(input_xlsx, sheet_name=0, usecols=[0], header=0, engine="openpyxl")
    except Exception:
        raise FileNotFoundError(f"Unable to read input workbook: {input_xlsx}")

    names = uni_df.iloc[:, 0].dropna().astype(str).map(str.strip).replace("", pd.NA).dropna().tolist()

    processed_names = load_processed_university_names(output_xlsx)
    names = filter_unprocessed_universities(names, processed_names)

    universities_rows = []
    majors_rows = []
    admissions_rows = []

    if output_xlsx.exists():
        try:
            with pd.ExcelFile(output_xlsx) as xls:
                for sheet_name in ("Universities", "Majors", "Admissions"):
                    if sheet_name in xls.sheet_names:
                        df = pd.read_excel(output_xlsx, sheet_name=sheet_name, engine="openpyxl")
                        if sheet_name == "Universities":
                            universities_rows.extend(df.to_dict("records"))
                        elif sheet_name == "Majors":
                            majors_rows.extend(df.to_dict("records"))
                        elif sheet_name == "Admissions":
                            admissions_rows.extend(df.to_dict("records"))
        except Exception:
            universities_rows = []
            majors_rows = []
            admissions_rows = []

    def ask(prompt: str):
        last_error = None
        for attempt in range(3):
            try:
                base_kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "Return only valid JSON matching the schema exactly. No explanations, no markdown, no commentary."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0,
                    "max_tokens": 4000,
                }
                request_kwargs = build_chat_completion_kwargs(**base_kwargs)

                if client is not None:
                    resp = client.chat.completions.create(**request_kwargs)
                    content = resp.choices[0].message.content if resp.choices else None
                    return content

                openai.api_key = api_key
                resp = openai.ChatCompletion.create(**request_kwargs)
                if hasattr(resp, "choices") and resp.choices:
                    first = resp.choices[0]
                    if hasattr(first, "message") and first.message is not None:
                        return first.message.get("content") if isinstance(first.message, dict) else getattr(first.message, "content", None)
                    return getattr(first, "text", None)
                return None
            except Exception as exc:
                last_error = exc
                details = _openai_error_details(exc)
                lowered = (details or str(exc)).lower()
                if "credit_balance_exhausted" in lowered or "insufficient_quota" in lowered or "no credits remaining" in lowered:
                    logging.error("OpenAI billing quota exhausted. Details: %s", details)
                    return None
                if attempt < 2:
                    delay = rate_delay * (attempt + 1) * 2
                    logging.warning("LLM retry %d/3 after error: %s", attempt + 1, details)
                    time.sleep(delay)
                else:
                    logging.exception("LLM call failed after 3 attempts: %s", exc)
        return None

    def write_workbook():
        with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
            pd.DataFrame(universities_rows, columns=["university_name"]).to_excel(writer, index=False, sheet_name="Universities")
            pd.DataFrame(majors_rows, columns=["university_name", "major_name", "major_url"]).to_excel(writer, index=False, sheet_name="Majors")
            pd.DataFrame(admissions_rows, columns=["university_name", "label", "admissions_url"]).to_excel(writer, index=False, sheet_name="Admissions")

    def process_university(name: str):
        logging.info("Querying LLM for university: %s", name)
        adm_prompt = PROMPT_ADMISSIONS.format(university=name)
        maj_prompt = PROMPT_MAJORS.format(university=name)

        with ThreadPoolExecutor(max_workers=2) as prompt_executor:
            adm_future = prompt_executor.submit(ask, adm_prompt)
            maj_future = prompt_executor.submit(ask, maj_prompt)
            adm_text = adm_future.result()
            maj_text = maj_future.result()

        adm_parsed = normalize_payload(safe_parse_json(adm_text or "") or {}, name)
        maj_parsed = normalize_payload(safe_parse_json(maj_text or "") or {}, name)

        payload = {
            "university": adm_parsed.get("university") or maj_parsed.get("university") or name,
            "majors": maj_parsed.get("majors") or adm_parsed.get("majors") or [],
            "admissions_urls": adm_parsed.get("admissions_urls") or maj_parsed.get("admissions_urls") or [],
        }

        if not payload["majors"] and not payload["admissions_urls"]:
            for text in (adm_text, maj_text):
                if text:
                    parsed = safe_parse_json(text)
                    if parsed is not None:
                        payload = normalize_payload(parsed, name)
                        break

        university_rows = [{"university_name": name}]
        major_rows = []
        admission_rows = []

        for major in payload.get("majors", []) or []:
            if isinstance(major, str):
                major_rows.append({"university_name": name, "major_name": str(major).strip(), "major_url": ""})
            elif isinstance(major, dict):
                major_name = major.get("major_name") or major.get("name") or major.get("title") or ""
                major_rows.append({"university_name": name, "major_name": str(major_name).strip(), "major_url": str(major.get("url") or "").strip()})

        for admission in payload.get("admissions_urls", []) or []:
            if isinstance(admission, str):
                admission_rows.append({"university_name": name, "label": "", "admissions_url": str(admission).strip()})
            elif isinstance(admission, dict):
                admission_rows.append({"university_name": name, "label": str(admission.get("label") or "").strip(), "admissions_url": str(admission.get("url") or "").strip()})

        return university_rows, major_rows, admission_rows

    max_workers = max(1, min(max_workers, len(names) or 1))
    logging.info("Running with %d university workers; each university uses 2 concurrent prompts", max_workers)

    with ThreadPoolExecutor(max_workers=max_workers) as university_executor:
        futures = {university_executor.submit(process_university, name): name for name in names}
        completed = 0
        for future in as_completed(futures):
            name = futures[future]
            try:
                university_rows, major_rows, admission_rows = future.result()
                universities_rows.extend(university_rows)
                majors_rows.extend(major_rows)
                admissions_rows.extend(admission_rows)
            except Exception:
                logging.exception("Unexpected failure while processing university: %s", name)
            completed += 1
            if completed % max_workers == 0:
                write_workbook()
                logging.info("Saved incremental progress: %d/%d universities", completed, len(names))

    write_workbook()

    logging.info("Wrote output workbook: %s", output_xlsx)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="UniversityNames.xlsx", help="Input Excel with university names")
    p.add_argument("--output", default="University_Output1.xlsx", help="Output Excel workbook path")
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.6-luna"), help="Model name")
    p.add_argument("--workers", type=int, default=8, help="Concurrent universities (default: 8)")
    p.add_argument("--rate-delay", type=float, default=0.15, help="Retry backoff base in seconds (default: 0.15)")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_agent(
        Path(args.input),
        Path(args.output),
        args.model,
        rate_delay=args.rate_delay,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
