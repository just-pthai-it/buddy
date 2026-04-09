from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from .gemini_client import GeminiRateLimitError
from .service import build_services


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VNA multi-agent CLI")
    parser.add_argument("--session-id", default="cli-session")
    parser.add_argument("--query", help="Run one query and exit")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    services = build_services()

    if args.query:
        try:
            resp = services.orchestrator.chat(args.session_id, args.query)
        except GeminiRateLimitError as exc:
            print(f"Agent: {exc}")
            return
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return

    print("Interactive mode. Type 'exit' to quit.")
    while True:
        msg = input("\nYou: ").strip()
        if not msg:
            continue
        if msg.lower() in {"exit", "quit"}:
            break
        try:
            resp = services.orchestrator.chat(args.session_id, msg)
        except GeminiRateLimitError as exc:
            print(f"Agent: {exc}")
            continue
        print(f"Agent: {resp['answer_text']}")
        if resp["citations"]:
            print("Citations:")
            for c in resp["citations"]:
                print(f" - {c['source_file']} | {c['page_or_section']} | {c['chunk_id']}")
