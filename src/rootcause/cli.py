"""Command-line entry point.

rootcause ask "your question"                          one question to the model
rootcause investigate [--agent commander|logs|metrics|deploys|runbooks] [--scenario NAME] [--show-steps]
    investigate an incident: the Incident Commander (default) asks the specialists; or run one specialist alone
"""

import argparse
import sys
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolCall, ToolMessage

from rootcause import __version__
from rootcause.agents import (
    Investigation,
    analyze_logs,
    analyze_metrics,
    consult_runbooks,
    investigate_incident,
    review_deploys,
)
from rootcause.agents.resilience import DEFAULT_RESILIENCE, Resilience, describe_error
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.llm import build_chat_model, build_embeddings
from rootcause.logs import configure_logging, get_logger
from rootcause.scenarios import available_scenarios, load_scenario
from rootcause.tracing import configure_tracing, flush_traces

DEFAULT_SCENARIO = "checkout_db_pool"
AGENTS = ("commander", "logs", "metrics", "deploys", "runbooks")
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
    for sub in (ask, run):
        sub.add_argument(
            "--log-level",
            choices=["OFF", "DEBUG", "INFO", "WARNING", "ERROR"],
            help="JSON logs on stderr from this level up (default: ROOTCAUSE_LOG_LEVEL, or OFF)",
        )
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


EXIT_OK, EXIT_NO_REPORT, EXIT_FAILED = 0, 1, 2

_TITLES = {
    "ask_log_analyst": "Log Analyst",
    "ask_metrics_analyst": "Metrics Analyst",
    "ask_deploy_historian": "Deploy Historian",
    "ask_runbook_expert": "Runbook Expert",
}


def print_partial_results(investigation: Investigation) -> None:
    """After a failed or incomplete investigation, show what the specialists did manage to report."""
    if not investigation.specialist_runs:
        return
    print("\nPartial results (specialist reports received before it stopped):")
    for run in investigation.specialist_runs:
        title = _TITLES.get(run.specialist, run.specialist)
        if run.investigation is None:
            print(f"\n## {title}: no report ({run.error})")
        else:
            print(f"\n## {title} (asked: {run.question})")
            print(run.investigation.answer)


def run_investigation(
    model: BaseChatModel,
    scenario_name: str,
    *,
    embeddings: Embeddings,
    agent: str,
    show_steps: bool,
    as_json: bool = False,
    resilience: Resilience = DEFAULT_RESILIENCE,
    trace_project: str | None = None,
) -> int:
    """Run one investigation and print it. Returns the exit code: 0 report, 1 no report, 2 failed.

    With `trace_project` (tracing on), the Incident Commander's trace id is printed on stderr.
    """
    scenario = load_scenario(scenario_name)
    runbooks = EmbeddingRunbookSource(scenario.runbooks, embeddings)
    print(f"Investigating: {scenario.alert.title}  (agent: {agent})\n")
    if agent == "commander":
        result = investigate_incident(
            model,
            scenario.alert,
            logs=scenario.logs,
            metrics=scenario.metrics,
            deploys=scenario.deploys,
            runbooks=runbooks,
            resilience=resilience,
        )
        if trace_project:  # stderr, so --json output stays pure JSON
            print(f"LangSmith trace: {result.investigation_id} (project '{trace_project}')", file=sys.stderr)
    else:
        try:
            if agent == "metrics":
                result = analyze_metrics(model, scenario.metrics, scenario.alert, resilience=resilience)
            elif agent == "deploys":
                result = review_deploys(model, scenario.deploys, scenario.alert, resilience=resilience)
            elif agent == "runbooks":
                result = consult_runbooks(model, runbooks, scenario.alert, resilience=resilience)
            else:
                result = analyze_logs(model, scenario.logs, scenario.alert, resilience=resilience)
        except Exception as error:  # a specialist run alone has no commander to report to
            get_logger().error("specialist.failed", extra={"specialist": agent}, exc_info=True)
            print(f"Investigation failed: {describe_error(error)}")
            return EXIT_FAILED
    if show_steps:
        print_steps(result)
    if agent == "commander" and result.report is None:
        print(result.answer)
        print_partial_results(result)
        return EXIT_FAILED if result.error else EXIT_NO_REPORT
    if as_json and result.report is not None:
        print(result.report.model_dump_json(indent=2))
    else:
        print(result.answer)
        if agent == "commander":
            print(specialist_summary(result))
    return EXIT_OK


def specialist_summary(investigation: Investigation) -> str:
    """Which specialists actually answered, from the recorded runs (code facts, not the model's own claims).

    A report can cite "[metrics]" evidence even when the Metrics Analyst failed; this line lets a reader check.
    """
    if not investigation.specialist_runs:
        return "\nSpecialists asked: none"
    parts = [
        f"{_TITLES.get(r.specialist, r.specialist)} ✓"
        if r.investigation is not None
        else f"{_TITLES.get(r.specialist, r.specialist)} ✗ ({r.error})"
        for r in investigation.specialist_runs
    ]
    return "\nSpecialists asked: " + " · ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(args.log_level or settings.log_level)

    try:
        tracing = configure_tracing(settings)
        model = build_chat_model(settings)
        # only investigations search runbooks; building it makes no network call
        embeddings = build_embeddings(settings) if args.command == "investigate" else None
    except MissingAPIKeyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    resilience = Resilience(
        max_retries=settings.model_retries,
        initial_delay=settings.retry_initial_delay_seconds,
        max_delay=settings.retry_max_delay_seconds,
    )
    try:
        if embeddings is not None:  # the investigate command
            return run_investigation(
                model,
                args.scenario,
                embeddings=embeddings,
                agent=args.agent,
                show_steps=args.show_steps,
                as_json=args.json,
                resilience=resilience,
                trace_project=settings.langsmith_project if tracing else None,
            )
        reply = model.invoke(args.question)
        print(reply.text)
        return EXIT_OK
    except Exception as error:  # last resort: a one-line message for people, the details in the log
        get_logger().error("cli.unexpected_error", exc_info=True)
        print(f"error: {describe_error(error)}  (run with --log-level ERROR to see details)", file=sys.stderr)
        return EXIT_FAILED
    finally:
        if tracing:
            flush_traces()  # traces upload in the background; without this the last ones can be lost


if __name__ == "__main__":
    raise SystemExit(main())
