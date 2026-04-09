from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from .gemini_client import GeminiRateLimitError
from .service import build_services


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs into VNA RAG index")
    parser.add_argument("pdfs", nargs="+", help="PDF file paths")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    paths = [Path(p).resolve() for p in args.pdfs]
    services = build_services()
    try:
        result = services.ingest_files(paths)
    except GeminiRateLimitError as exc:
        print(f"Ingest error: {exc}")
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
