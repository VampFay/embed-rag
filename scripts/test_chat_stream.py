#!/usr/bin/env python3
"""
EmbedRAG CLI Stream Tester
Streams real-time SSE responses from the EmbedRAG API directly in the terminal.
Usage:
    python -m scripts.test_chat_stream "What are your pricing tiers?"
"""

import asyncio
import json
import logging
import sys

import httpx

API_BASE = "http://127.0.0.1:8000"

# ANSI Colors
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


async def stream_query(question: str):
    print(f"\n{BOLD}{CYAN}=== EmbedRAG Real-Time Terminal Stream ==={RESET}\n")
    print(f"{BOLD}User Query:{RESET} {question}\n")
    print(f"{DIM}Connecting to {API_BASE}/api/v1/chat ...{RESET}\n")

    payload = {
        "message": question,
        "visitor_id": "cli_tester"
    }

    try:
        async with (
            httpx.AsyncClient(timeout=30.0) as client,
            client.stream("POST", f"{API_BASE}/api/v1/chat", json=payload) as response,
        ):
                if response.status_code != 200:
                    print(f"\nError: Server returned HTTP {response.status_code}")
                    return

                print(f"{BOLD}Assistant Reply:{RESET} ", end="", flush=True)

                meta_data = None
                async for line in response.aiter_lines():
                    line = line.strip()
                    if line.startswith("data: "):
                        try:
                            event = json.loads(line[6:])
                            if event.get("type") == "token":
                                print(event["content"], end="", flush=True)
                            elif event.get("type") == "meta":
                                meta_data = event
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                            logging.getLogger(__name__).debug("Ignored malformed SSE line: %s", exc)

                print("\n")

                if meta_data:
                    print(f"{BOLD}{GREEN}---------------- Telemetry Summary ----------------{RESET}")
                    print(f"Session ID : {meta_data.get('session_id')}")
                    print(f"Latency    : {YELLOW}{meta_data.get('latency_ms')} ms{RESET}")
                    print(f"Tokens Used: {YELLOW}{meta_data.get('tokens')} tokens{RESET}")
                    sources = meta_data.get("sources", [])
                    if sources:
                        print(f"{BOLD}Sources Cited:{RESET}")
                        for s in sources:
                            print(f"  - {s.get('title')} ({s.get('url')})")
                    else:
                        print(f"{DIM}No sources cited (out-of-scope fallback / greeting){RESET}")
                    print(f"{GREEN}---------------------------------------------------{RESET}\n")

    except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
        print(f"\nConnection error: {exc}")
        print(f"{DIM}Make sure the server is running on {API_BASE} (run 'make run'){RESET}\n")


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What are your pricing tiers?"
    asyncio.run(stream_query(query))

