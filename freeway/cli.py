"""Command-line interface for freeway-llm."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from freeway.config import load_config
from freeway.db import StatsDB
from freeway.server import create_app


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `freeway`."""
    parser = argparse.ArgumentParser(
        prog="freeway",
        description="Local OpenAI-compatible AI router with automatic 429 failover.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    start_cmd = sub.add_parser("start", help="Start the local proxy server.")
    start_cmd.add_argument("--config", help="Path to freeway.json config file.")
    start_cmd.add_argument("--host", default="127.0.0.1")
    start_cmd.add_argument("--port", type=int, default=8000)

    stats_cmd = sub.add_parser("stats", help="Print routed request stats from SQLite.")
    stats_cmd.add_argument("--db", default="freeway.db")

    args = parser.parse_args(argv)

    if args.command == "start":
        cfg = load_config(args.config)
        if not cfg.providers:
            print(
                "No providers configured. Set GROQ_API_KEY / GEMINI_API_KEY / "
                "OPENROUTER_API_KEY / OLLAMA_BASE_URL or create freeway.json.",
                file=sys.stderr,
            )
            return 1
        app = create_app(cfg)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "stats":
        db = StatsDB(args.db)
        print(json.dumps(db.get_stats(), indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
