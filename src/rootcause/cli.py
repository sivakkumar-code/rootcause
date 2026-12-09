"""Command-line entry point.

rootcause ask "your question"                          one question to the model
rootcause investigate [--agent commander|logs|metrics|deploys] [--scenario NAME] [--show-steps]
    investigate an incident: the Incident Commander (default) asks the specialists; or run one specialist alone
"""

import argparse
import sys
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolCall, ToolMessage

from rootcause import __version__
from rootcause.agents import Investigation, analyze_logs, analyze_metrics, investigate_incident, review_deploys
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.llm import build_chat_model
from rootcause.scenarios import available_scenarios, load_scenario

DEFAULT_SCENARIO = "checkout_db_pool"
AGENTS = ("commander", "logs", "metrics", "deploys")
REPORT_TOOL = "IncidentReport"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rootcause", description="RootCause incident-response assistant")
    parser.add_argument("--version", action="version", version=f"rootcause {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="ask the model one question")
    ask.add_argument("question", help="the question to ask")

    run = commands.add_parser("investigate", help="investigate a synthetic incident")
    run.add_argument(
        "--agent",
        default="commander",
        choices=AGENTS,
        help="who investigates: the Incident Commander (default), or one specialist alone",
    )
    run.add_argument(
        "--scenario", default=DEFAULT_SCENARIO, choices=available_scenarios(), help="incident to investigate"
    )
    run.add_argument("--show-steps", action="store_true", help="print every tool call and tool result")
    run.add_argument("--json", action="store_true", help="print the Incident Commander's report as JSON")
    return parser


def print_steps(investigation: Investigation, indent: str = "") -> None:
    """Print what the agent did: each tool call and its result.

    For the Incident Commander, each specialist's own steps are printed (indented) under the call that ran it.
    """
    calls: dict[str | None, ToolCall] = {}
    unused = list(investigation.specialist_runs)
    for message in investigation.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = call
                if call["name"] == REPORT_TOOL:  # the report itself is printed at the end
                    print(f"{indent}→ submitted {REPORT_TOOL}")
                else:
                    print(f"{indent}→ tool call: {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            if message.name == REPORT_TOOL:
                if message.status == "error" or message.text.startswith("Error"):  # a rejected report: show why
                    print(f"{indent}← {REPORT_TOOL} rejected:")
                    for line in message.text.splitlines():
                        print(f"{indent}    {line}")
                continue
            asked = calls.get(message.tool_call_id)
            run = next(
                (
                    r
                    for r in unused
                    if asked is not None
                    and r.specialist == asked["name"]
                    and r.question == asked["args"].get("question")
                ),
                None,
            )
            if run is not None:
                unused.remove(run)
                finished = run.investigation is not None
                print(f"{indent}    ┌ inside {run.specialist}:" + ("" if finished else " (did not finish)"))
                if run.investigation is not None:
                    print_steps(run.investigation, indent + "    │ ")
            print(f"{indent}← tool result:")
            for line in message.text.splitlines():
                print(f"{indent}    {line}")
    if not indent:
        print()


def run_investigation(
    model: BaseChatModel, scenario_name: str, *, agent: str, show_steps: bool, as_json: bool = False
) -> int:
    scenario = load_scenario(scenario_name)
    print(f"Investigating: {scenario.alert.title}  (agent: {agent})\n")
    if agent == "commander":
        result = investigate_incident(
            model, scenario.alert, logs=scenario.logs, metrics=scenario.metrics, deploys=scenario.deploys
        )
    elif agent == "metrics":
        result = analyze_metrics(model, scenario.metrics, scenario.alert)
    elif agent == "deploys":
        result = review_deploys(model, scenario.deploys, scenario.alert)
    else:
        result = analyze_logs(model, scenario.logs, scenario.alert)
    if show_steps:
        print_steps(result)
    if agent == "commander" and result.report is None:
        print(result.answer)
        return 1  # the investigation produced no report: scripts and CI can tell
    if as_json and result.report is not None:
        print(result.report.model_dump_json(indent=2))
    else:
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
        return run_investigation(model, args.scenario, agent=args.agent, show_steps=args.show_steps, as_json=args.json)

    reply = model.invoke(args.question)
    print(reply.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
