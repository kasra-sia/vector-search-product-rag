from __future__ import annotations

import argparse
import json
import uuid

from .agent import AgenticRAGService
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Agentic RAG CLI")
    parser.add_argument("--chat-id", default=str(uuid.uuid4()))
    parser.add_argument("--message", "-m", default="")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    service = AgenticRAGService(load_config(args.config))
    chat_id = args.chat_id

    if args.message:
        result = service.chat(chat_id, [{"type": "text", "content": args.message}])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"chat_id={chat_id}")
    print("Type /exit to quit.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text in {"/exit", "exit", "quit"}:
            break
        if not text:
            continue
        result = service.chat(chat_id, [{"type": "text", "content": text}])
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

