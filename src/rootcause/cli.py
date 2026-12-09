"""Command-line entry point.

rootcause ask "your question"                          one question to the model
rootcause investigate [--agent logs|metrics|deploys] [--scenario NAME] [--show-steps]
    run one specialist agent on an incident (the supervisor that combines them comes in step 06)
"""

import argparse
import sys
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage

from rootcause import __version__
from rootcause.agents import Investigation, analyze_logs, analyze_metrics, review_deploys
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.llm import build_chat_model
from rootcause.scenarios import available_scenarios, load_scenario

DEFAULT_SCENARIO = "checkout_db_pool"
SPECIALISTS = ("logs", "metrics", "deploys")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rootcause", description="RootCause incident-response assistant")
    parser.add_argument("--version", action="version", version=f"rootcause {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="ask the model one question")
    ask.add_argument("question", help="the question to ask")

    run = commands.add_parser("investigate", help="run one specialist agent on a synthetic incident")
    run.add_argument(
        "--agent", default="logs", choices=SPECIALISTS, help="which specialist investigates (default: logs)"
    )
    run.add_argument(
        "--scenario", default=DEFAULT_SCENARIO, choices=available_scenarios(), help="incident to investigate"
    )
    run.add_argument("--show-steps", action="store_true", help="print every tool call and tool result")
    return parser


def print_steps(investigation: Investigation) -> None:
    """Print what the agent did: each tool call (name + arguments) and the tool's result."""
    for message in investigation.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"→ tool call: {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            print("← tool result:")
            for line in message.text.splitlines():
                print(f"    {line}")
    print()


def run_investigation(model: BaseChatModel, scenario_name: str, *, agent: str, show_steps: bool) -> int:
    scenario = load_scenario(scenario_name)
    print(f"Investigating: {scenario.alert.title}  (agent: {agent})\n")
    if agent == "metrics":
        result = analyze_metrics(model, scenario.metrics, scenario.alert)
    elif agent == "deploys":
        result = review_deploys(model, scenario.deploys, scenario.alert)
    else:
        result = analyze_logs(model, scenario.logs, scenario.alert)
    if show_steps:
        print_steps(result)
    print(result.answer)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()

    try:
        model = build_chat_model(settings)
    except MissingAPIKeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.command == "investigate":
        return run_investigation(model, args.scenario, agent=args.agent, show_steps=args.show_steps)

    reply = model.invoke(args.question)
    print(reply.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
