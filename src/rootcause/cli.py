"""Command-line entry point: `rootcause ask "your question"`."""

import argparse
import sys
from collections.abc import Sequence

from rootcause import __version__
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.llm import build_chat_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rootcause", description="RootCause incident-response assistant")
    parser.add_argument("--version", action="version", version=f"rootcause {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="ask the model one question")
    ask.add_argument("question", help="the question to ask")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()

    try:
        model = build_chat_model(settings)
    except MissingAPIKeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    reply = model.invoke(args.question)
    print(reply.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
