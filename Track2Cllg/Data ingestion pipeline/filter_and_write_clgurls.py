#!/usr/bin/env python3
"""
Read the output Excel (Universities/Majors/Admissions), validate reachability,
and write a structured `clgUrls.txt` with only working URLs.

This is the step 3 script in the requested pre-scrape pipeline.
"""
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests


def _is_http_url(value: str) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _looks_like_error_page(text: str) -> bool:
    if not isinstance(text, str) or not text:
        return True
    lowered = text.lower()
    patterns = [
        "page not found",
        "404 not found",
        "requested url was not found",
        "the page you were looking for",
        "we can't find",
        "this page could not be found",
        "error page",
        "<title>404",
        "<title>error",
        "not found",
    ]
    return any(p in lowered for p in patterns)


def _is_reachable(session: requests.Session, url: str, timeout: int = 10) -> tuple[bool, str]:
    if not _is_http_url(url):
        return False, "invalid URL"
    try:
        resp = session.get(url, allow_redirects=True, timeout=timeout)
        final_url = resp.url if hasattr(resp, "url") else url
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}"
        if _looks_like_error_page(resp.text):
            return False, f"HTTP {resp.status_code} error page"
        if str(final_url).rstrip("/") != url.rstrip("/"):
            return True, f"HTTP {resp.status_code} (redirected)"
        return True, f"HTTP {resp.status_code}"
    except requests.Timeout:
        return False, "timeout"
    except requests.RequestException as exc:
        return False, f"request error: {exc.__class__.__name__}"


def run(input_xlsx: Path, out_txt: Path, timeout: int = 5):
    try:
        admissions = pd.read_excel(input_xlsx, sheet_name="Admissions", engine="openpyxl")
    except Exception:
        admissions = pd.DataFrame(columns=["university_name", "label", "admissions_url"])

    try:
        majors = pd.read_excel(input_xlsx, sheet_name="Majors", engine="openpyxl")
    except Exception:
        majors = pd.DataFrame(columns=["university_name", "major_name", "major_url"])

    # Normalize columns
    for df, cols in ((admissions, ["university_name", "label", "admissions_url"]), (majors, ["university_name", "major_name", "major_url"])):
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df[cols] = df[cols].fillna("")

    # list of universities
    unis = pd.concat([admissions["university_name"], majors["university_name"]]).astype(str).str.strip()
    unis = [u for u in unis.unique() if u]

    unique_by_uni = {}
    unique_urls = []
    seen_urls = set()
    for uni in unis:
        uni_adm = admissions[admissions["university_name"] == uni]
        uni_maj = majors[majors["university_name"] == uni]

        adm_urls = [
            str(url).strip().rstrip("/")
            for url in uni_adm["admissions_url"].tolist()
            if str(url).strip()
        ]
        major_urls = [
            str(url).strip().rstrip("/")
            for url in uni_maj["major_url"].tolist()
            if str(url).strip()
        ]

        unique_by_uni[uni] = {
            "admissions": list(dict.fromkeys(adm_urls)),
            "majors": list(dict.fromkeys(major_urls)),
        }

        for u in unique_by_uni[uni]["admissions"] + unique_by_uni[uni]["majors"]:
            if u not in seen_urls:
                seen_urls.add(u)
                unique_urls.append(u)

    url_cache = {}
    progress_lock = threading.Lock()
    completed_count = 0

    def validate_url(url: str) -> bool:
        nonlocal completed_count
        logging.info("Validating URL: %s", url)
        session = requests.Session()
        session.headers.update({"User-Agent": "URLScrapePipeline/1.0"})
        try:
            result, status = _is_reachable(session, url, timeout=timeout)
        finally:
            session.close()

        if not result:
            logging.warning("Skipping unreachable or soft-dead URL %s (%s)", url, status)

        url_cache[url] = result

        with progress_lock:
            completed_count += 1
            current = completed_count
            total = len(unique_urls)
        logging.info(
            "URL result [%d/%d] %s: %s",
            current,
            total,
            "valid" if result else "invalid",
            url,
        )
        logging.info("Status [%d/%d]: %s", current, total, status)
        return result

    if unique_urls:
        logging.info("Starting URL validation: %d URLs", len(unique_urls))
        max_workers = min(16, len(unique_urls))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(validate_url, url): url for url in unique_urls}
            for future in as_completed(futures):
                url = futures[future]
                try:
                    url_cache[url] = future.result()
                except Exception as exc:
                    url_cache[url] = False
                    logging.exception("Unexpected validation failure for %s: %s", url, exc)
        logging.info(
            "URL validation complete: %d valid, %d removed",
            sum(1 for url in unique_urls if url_cache.get(url, False)),
            sum(1 for url in unique_urls if not url_cache.get(url, False)),
        )

    lines = []
    for uni in unis:
        adm_urls = list(dict.fromkeys(
            u for u in unique_by_uni[uni]["admissions"]
            if url_cache.get(u, False)
        ))
        major_urls = list(dict.fromkeys(
            u for u in unique_by_uni[uni]["majors"]
            if url_cache.get(u, False)
        ))

        if not adm_urls and not major_urls:
            continue

        # Header
        lines.append(f"# {uni} - Majors/Admission requirements")

        if major_urls:
            lines.append("Majors:")
            for u in major_urls:
                lines.append(u)

        if adm_urls:
            lines.append("")
            lines.append("Admission requirements:")
            for u in adm_urls:
                lines.append(u)

        lines.append("")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Wrote clgUrls file: %s (entries: %d)", out_txt, len(lines))


def parse_args():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--input", default="University_Output1.xlsx")
    p.add_argument("--out", default="clgUrls.txt")
    p.add_argument("--timeout", type=int, default=5)
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run(Path(args.input), Path(args.out), timeout=args.timeout)


if __name__ == "__main__":
    main()
