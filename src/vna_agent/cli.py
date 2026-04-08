from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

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
        resp = services.orchestrator.chat(args.session_id, args.query)
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return

    print("Interactive mode. Type 'exit' to quit.")
    while True:
        msg = input("\nYou: ").strip()
        if not msg:
            continue
        if msg.lower() in {"exit", "quit"}:
            break
        resp = services.orchestrator.chat(args.session_id, msg)
        print(f"Agent: {resp['answer_text']}")
        if resp["citations"]:
            print("Citations:")
            for c in resp["citations"]:
                print(f" - {c['source_file']} | {c['page_or_section']} | {c['chunk_id']}")
