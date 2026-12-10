"""Command-line entry point.

rootcause ask "your question"                          one question to the model
rootcause investigate [--agent commander|logs|metrics|deploys|runbooks] [--scenario NAME] [--show-steps] [--fresh]
    investigate an incident: the Incident Commander (default) asks the specialists; or run one specialist alone.
    The commander's investigation is saved: run it again to resume an unfinished one or see a finished one.
rootcause followup "question" [--scenario NAME]       ask about a finished investigation
"""

import argparse
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage

from rootcause import __version__
from rootcause.agents import (
    Investigation,
    analyze_logs,
    analyze_metrics,
    consult_runbooks,
    investigate_incident,
    review_deploys,
)
from rootcause.agents.commander import (
    TITLES,
    NoInvestigationError,
    answered,
    ask_about_incident,
    report_seen_by_commander,
)
from rootcause.agents.resilience import DEFAULT_RESILIENCE, Resilience, describe_error
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.llm import build_chat_model, build_embeddings
from rootcause.logs import configure_logging, get_logger
from rootcause.persistence import CHECKPOINT_FILE, open_checkpointer
from rootcause.scenarios import available_scenarios, load_scenario
from rootcause.tracing import configure_tracing, flush_traces

DEFAULT_SCENARIO = "checkout_db_pool"
AGENTS = ("commander", "logs", "metrics", "deploys", "runbooks")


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
    run.add_argument(
        "--fresh", action="store_true", help="investigate again, replacing the saved investigation of this incident"
    )

    follow_up = commands.add_parser("followup", help="ask a question about a finished investigation")
    follow_up.add_argument("question", help="the question, e.g. 'Why was the payments-api deploy ruled out?'")
    follow_up.add_argument(
        "--scenario", default=DEFAULT_SCENARIO, choices=available_scenarios(), help="incident the question is about"
    )
    for sub in (ask, run, follow_up):
        sub.add_argument(
            "--log-level",
            choices=["OFF", "DEBUG", "INFO", "WARNING", "ERROR"],
            help="JSON logs on stderr from this level up (default: ROOTCAUSE_LOG_LEVEL, or OFF)",
        )
    return parser


def print_steps(investigation: Investigation, indent: str = "") -> None:
    """Print what a specialist did: each tool call and its result."""
    for message in investigation.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"{indent}→ tool call: {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            print(f"{indent}← tool result:")
            for line in message.text.splitlines():
                print(f"{indent}    {line}")
    if not indent:
        print()


def print_commander_steps(investigation: Investigation) -> None:
    """Print the Incident Commander's investigation round by round: who it asked (with each specialist's own steps,
    indented), what it concluded after each round, and the checks on its report."""
    decisions = list(investigation.decisions)
    for round_number in sorted({r.round for r in investigation.specialist_runs}):
        runs = [r for r in investigation.specialist_runs if r.round == round_number]
        only_runbooks = all(r.specialist == "ask_runbook_expert" for r in runs)
        print("Runbooks:" if only_runbooks else f"Round {round_number}:")
        for run in runs:
            title = TITLES[run.specialist]
            print(f"→ asked {title}: {run.question}")
            print(f"    ┌ inside {title}:" + ("" if run.investigation else " (did not finish)"))
            if run.investigation is not None:
                print_steps(run.investigation, "    │ ")
            print(f"← {title}:")
            for line in report_seen_by_commander(run).splitlines():
                print(f"    {line}")
        prefix = f"Assessment after round {round_number}:"
        for decision in [d for d in decisions if d.startswith(prefix)]:
            print(f"◆ {decision}")
            decisions.remove(decision)
        print()
    for decision in decisions:  # the report checks
        print(f"◆ {decision}")
    if decisions:
        print()


EXIT_OK, EXIT_NO_REPORT, EXIT_FAILED = 0, 1, 2

ORIGIN_NOTES = {
    "resumed": "Resumed the unfinished investigation of {incident}: finished steps were not run again.",
    "stored": "Shown from the saved investigation of {incident} (no model calls). Use --fresh to investigate again.",
}


def print_partial_results(investigation: Investigation) -> None:
    """After a failed or incomplete investigation, show what the specialists did manage to report."""
    if not investigation.specialist_runs:
        return
    print("\nPartial results (specialist reports received before it stopped):")
    for run in investigation.specialist_runs:
        title = TITLES[run.specialist]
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
    checkpoint_path: Path | None = None,
    fresh: bool = False,
) -> int:
    """Run one investigation and print it. Returns the exit code: 0 report, 1 no report, 2 failed.

    With `checkpoint_path`, the Incident Commander's investigation is saved there (resumed if unfinished, shown as
    stored if finished, unless `fresh`). With `trace_project` (tracing on), its trace id is printed on stderr.
    """
    scenario = load_scenario(scenario_name)
    runbooks = EmbeddingRunbookSource(scenario.runbooks, embeddings)
    print(f"Investigating: {scenario.alert.title}  (agent: {agent})\n")
    if agent == "commander":
        with open_checkpointer(checkpoint_path) if checkpoint_path else nullcontext() as checkpointer:
            result = investigate_incident(
                model,
                scenario.alert,
                logs=scenario.logs,
                metrics=scenario.metrics,
                deploys=scenario.deploys,
                runbooks=runbooks,
                resilience=resilience,
                checkpointer=checkpointer,
                fresh=fresh,
            )
        if result.origin != "new":  # stderr, like the trace id, so --json output stays pure JSON
            print(ORIGIN_NOTES[result.origin].format(incident=scenario.alert.id), file=sys.stderr)
        if trace_project and result.origin != "stored":  # stderr, so --json output stays pure JSON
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
        if agent == "commander":
            print_commander_steps(result)
        else:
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
            for warning in result.warnings:
                print(f"Warning (the report still has this problem): {warning}")
    return EXIT_OK


def specialist_summary(investigation: Investigation) -> str:
    """Which specialists actually answered, from the recorded runs (code facts, not the model's own claims)."""
    parts = [
        f"{TITLES[r.specialist]} ✓" if answered(r) else f"{TITLES[r.specialist]} ✗ ({r.error or 'no usable answer'})"
        for r in investigation.specialist_runs
    ]
    return "\nSpecialists asked: " + " · ".join(parts)


def run_follow_up(
    model: BaseChatModel, scenario_name: str, question: str, *, checkpoint_path: Path, resilience: Resilience
) -> int:
    """Answer a follow-up question about the incident's saved investigation. Exit code 1 if there is none."""
    alert = load_scenario(scenario_name).alert
    with open_checkpointer(checkpoint_path) as checkpointer:
        try:
            answered = ask_about_incident(model, alert, question, checkpointer=checkpointer, resilience=resilience)
        except NoInvestigationError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_NO_REPORT
    print(answered.answer)
    return EXIT_OK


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
        checkpoint_path = settings.data_dir / CHECKPOINT_FILE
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
                checkpoint_path=checkpoint_path,
                fresh=args.fresh,
            )
        if args.command == "followup":
            return run_follow_up(
                model, args.scenario, args.question, checkpoint_path=checkpoint_path, resilience=resilience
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
