"""CLI entrypoint: `python demo.py ingest` to build the vector store, `python demo.py chat` to launch the Streamlit UI."""
from __future__ import annotations

import argparse
import sys


def _cmd_ingest(args: argparse.Namespace) -> int:
    from src.ingestion.pipeline import run_ingest
    return run_ingest(rebuild=args.rebuild)


def _cmd_chat(_: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path
    app = Path(__file__).parent / "src" / "ui" / "app.py"
    return subprocess.call(["streamlit", "run", str(app)])


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="demo.py",
        description="Agentic multimodal RAG chatbot — ingest docs and launch the chat UI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Load/chunk/embed files from data_source/ into vector_db/.")
    p_ingest.add_argument("--rebuild", action="store_true", help="Wipe vector_db/ before ingesting.")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_chat = sub.add_parser("chat", help="Launch the Streamlit chat UI.")
    p_chat.set_defaults(func=_cmd_chat)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
