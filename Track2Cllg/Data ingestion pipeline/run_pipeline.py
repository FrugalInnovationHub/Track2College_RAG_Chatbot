#!/usr/bin/env python3
"""Discover university URLs, validate, scrape, and ingest them into RAG."""
import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PIPELINE_DIR.parent
logger = logging.getLogger(__name__)


def run(command: list[str], cwd: Path, label: str) -> None:
    logger.info("Starting pipeline step: %s", label)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PIPELINE_DIR / "UniversityNames.xlsx")
    parser.add_argument("--output", type=Path, default=PIPELINE_DIR / "University_Output1.xlsx")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rate-delay", type=float, default=0.15)
    parser.add_argument("--timeout", type=int, default=5)
    args = parser.parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    if not input_path.is_file():
        parser.error(f"University workbook not found: {input_path}")

    env_path = PROJECT_DIR / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
        except ImportError:
            pass

    agent = [sys.executable, str(PIPELINE_DIR / "university_agent_runner.py"),
             "--input", str(input_path), "--output", str(output_path)]
    if args.model:
        agent += ["--model", args.model]
    agent += ["--workers", str(args.workers), "--rate-delay", str(args.rate_delay)]
    run(agent, PIPELINE_DIR, "Discover admissions and undergraduate majors URLs")

    urls_file = PIPELINE_DIR / "clgUrls.txt"
    run([sys.executable, str(PIPELINE_DIR / "filter_and_write_clgurls.py"),
         "--input", str(output_path), "--out", str(urls_file), "--timeout", str(args.timeout)],
        PIPELINE_DIR, "Validate and filter URLs")
    if not urls_file.exists() or not urls_file.read_text(encoding="utf-8").strip():
        raise SystemExit(f"No valid URLs written to {urls_file}; stopping before scrape.")

    run([
        sys.executable,
        str(PIPELINE_DIR / "scrap.py"),
        "--output-dir",
        str(PROJECT_DIR / "outputs_aiohttp"),
    ], PIPELINE_DIR, "Scrape college pages")
    raw_dir = PROJECT_DIR / "outputs_aiohttp"
    if not any(raw_dir.glob("*.txt")):
        raise SystemExit(f"No scraped text files found in {raw_dir}; stopping before RAG ingestion.")

    run([sys.executable, str(PROJECT_DIR / "RAG pipeline" / "run_rag_pipeline.py")], PROJECT_DIR, "Ingest into RAG and Qdrant")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
