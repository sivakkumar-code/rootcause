"""Command-line entry point.

rootcause ask "your question"                          one question to the model
rootcause investigate [--agent commander|logs|metrics|deploys|runbooks] [--scenario NAME] [--show-steps] [--fresh]
    investigate an incident: the Incident Commander (default) asks the specialists; or run one specialist alone.
    The commander's investigation is saved: run it again to resume an unfinished one or see a finished one.
rootcause followup "question" [--scenario NAME]       ask about a finished investigation
rootcause serve [--host HOST] [--port PORT]           the HTTP API (see rootcause/api/app.py)
rootcause eval [--scenario NAME] [--repeat N] [--retrieval-only] [--langsmith]   grade the golden incidents
rootcause approve [N …] [--reject N] [--edit N FIELD=VALUE] [--reason TEXT] [--scenario NAME]
    decide on the actions a paused investigation proposed (they run on a simulation, never a real system)
"""

import argparse
import getpass
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import uvicorn
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langsmith import Client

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
    NotReadyError,
    ask_about_incident,
    decide_on_actions,
    report_seen_by_commander,
)
from rootcause.agents.common import TITLES, answered
from rootcause.agents.remediation import InvalidDecisionError
from rootcause.agents.resilience import DEFAULT_RESILIENCE, Resilience, describe_error
from rootcause.api import create_app
from rootcause.api.auth import ApiKeyConfigError
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.connectors.remediation import SimulatedRemediation
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.remediation import Decision
from rootcause.evals.gate import check_gate
from rootcause.evals.golden import golden_scenarios
from rootcause.evals.langsmith_eval import DATASET, run_experiment
from rootcause.evals.retrieval import evaluate_retrieval
from rootcause.evals.runner import CaseResult, run_cases, write_report
from rootcause.llm import build_chat_model, build_embeddings
from rootcause.logs import configure_logging, get_logger
from rootcause.persistence import CHECKPOINT_FILE, open_checkpointer
from rootcause.scenarios import Scenario, available_scenarios, load_scenario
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
    approve = commands.add_parser("approve", help="decide on the proposed actions of a paused investigation")
    approve.add_argument("actions", nargs="*", type=int, metavar="N", help="numbers of the actions to approve")
    approve.add_argument("--reject", action="append", type=int, default=[], metavar="N", help="reject action N")
    approve.add_argument(
        "--edit",
        action="append",
        nargs=2,
        default=[],
        metavar=("N", "FIELD=VALUE"),
        help="approve action N with a change, e.g. --edit 1 to_version=v2.13.2 (fields: to_version, replicas)",
    )
    approve.add_argument("--reason", help="why (kept with the decisions)")
    approve.add_argument(
        "--scenario", default=DEFAULT_SCENARIO, choices=available_scenarios(), help="incident the actions are for"
    )
    serve = commands.add_parser("serve", help="run the HTTP API (needs ROOTCAUSE_API_KEYS)")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this machine only)")
    serve.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
    evals = commands.add_parser("eval", help="investigate the golden incidents and grade the results")
    evals.add_argument(
        "--scenario", action="append", choices=golden_scenarios(), help="only this golden incident (repeatable)"
    )
    evals.add_argument("--repeat", type=int, default=1, help="investigate each incident this many times (default 1)")
    evals.add_argument(
        "--pause", type=float, default=30, help="seconds to wait between investigations (rate limits; default 30)"
    )
    evals.add_argument(
        "--retrieval-only", action="store_true", help="only the runbook retrieval eval (no investigations)"
    )
    evals.add_argument(
        "--langsmith", action="store_true", help="also record a LangSmith experiment (needs a key that can read)"
    )
    evals.add_argument(
        "--gate",
        action="store_true",
        help="exit by the quality bar (pass rates, see rootcause/evals/gate.py) instead of 'every check passed'; "
        "cases hit by a provider error are retried once",
    )
    for sub in (ask, run, follow_up, approve, serve, evals):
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


EXIT_OK, EXIT_NO_REPORT, EXIT_FAILED, EXIT_WAITING = 0, 1, 2, 3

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
                # actions need a saved thread: the investigation pauses until someone decides on them
                remediation=_remediation(scenario) if checkpointer else None,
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
        if result.awaiting_approval:  # stderr, so --json output stays pure JSON
            print("Proposed actions are waiting for approval: run without --json to see them.", file=sys.stderr)
    else:
        print(result.answer)
        if agent == "commander":
            print(specialist_summary(result))
            for warning in result.warnings:
                print(f"Warning (the report still has this problem): {warning}")
            print_actions(result)
    return EXIT_WAITING if result.awaiting_approval else EXIT_OK


def _remediation(scenario: Scenario) -> SimulatedRemediation:
    """Actions run against a simulation of the scenario's services: no real system is ever changed."""
    return scenario.remediation()


STATUS_MARKS = {"executed": "✓", "rejected": "✗", "failed": "!"}


def print_actions(investigation: Investigation) -> None:
    """The proposed actions waiting for approval, or what happened to them; and any proposal that was dropped."""
    for dropped in investigation.dropped_actions:
        print(f"Dropped (failed the checks, never offered): {dropped}")
    if investigation.awaiting_approval:
        print("\nProposed actions (waiting for your approval; nothing has run):")
        for number, action in enumerate(investigation.proposed_actions, start=1):
            runbook = f"  [runbook: {action.runbook}]" if action.runbook else ""
            print(f"  {number}. {action.describe()}\n     why: {action.reason}{runbook}")
        print(
            'Decide with: rootcause approve N … --reject N … --reason "…"  '
            "(approve with a change: --edit N to_version=VERSION or replicas=COUNT)"
        )
    elif investigation.action_results:
        print("\nActions:")
        for result in investigation.action_results:
            mark = STATUS_MARKS[result.status]
            decided = f"{result.decided_by}, {result.decided_at:%Y-%m-%d %H:%M} UTC"
            print(f"  {mark} {result.number}. {result.action.describe()} ({decided}): {result.detail}")
    else:  # only called for an investigation with a report
        print("\nNo remediation actions were proposed.")


def decisions_from_args(args: argparse.Namespace, *, by: str, at: datetime) -> list[Decision]:
    """One decision per action named on the command line. An action given with --edit is approved with the change."""
    numbered = [*args.actions, *args.reject, *(int(n) for n, _ in args.edit if n.isdigit())]
    if any(n < 1 for n in numbered):
        raise InvalidDecisionError("Actions are numbered from 1, as shown under 'Proposed actions'.")
    edits: dict[int, dict[str, str]] = {}
    for number, change in args.edit:
        field_name, _, value = change.partition("=")
        if not number.isdigit() or not value:
            raise InvalidDecisionError(
                "--edit needs an action number and FIELD=VALUE, e.g. --edit 1 to_version=v2.13.2; "
                f"got {number} {change}."
            )
        edits.setdefault(int(number), {})[field_name] = value
    approved = [n for n in args.actions if n not in edits]
    decisions = [Decision(action=n, verdict="approve", reason=args.reason, by=by, at=at) for n in approved]
    decisions += [
        Decision(action=n, verdict="edit", changes=c, reason=args.reason, by=by, at=at) for n, c in edits.items()
    ]
    decisions += [Decision(action=n, verdict="reject", reason=args.reason, by=by, at=at) for n in args.reject]
    return sorted(decisions, key=lambda d: d.action)


def run_approve(
    model: BaseChatModel, args: argparse.Namespace, *, checkpoint_path: Path, resilience: Resilience
) -> int:
    """Resume a paused investigation with the decisions. Exit 0 if nothing failed, 2 if an action failed, 1 if the
    decisions couldn't be applied (nothing ran)."""
    scenario = load_scenario(args.scenario)
    with open_checkpointer(checkpoint_path) as checkpointer:
        try:
            decisions = decisions_from_args(args, by=getpass.getuser(), at=datetime.now(UTC))
            result = decide_on_actions(
                model,
                scenario.alert,
                decisions,
                checkpointer=checkpointer,
                remediation=_remediation(scenario),
                resilience=resilience,
            )
        except (NotReadyError, InvalidDecisionError) as error:
            print(f"error: {error} Nothing was run.", file=sys.stderr)
            return EXIT_NO_REPORT
    print_actions(result)
    return EXIT_FAILED if any(r.status == "failed" for r in result.action_results) else EXIT_OK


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
        except NotReadyError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_NO_REPORT
    print(answered.answer)
    return EXIT_OK


def run_eval(
    settings: Settings,
    model: BaseChatModel,
    embeddings: Embeddings,
    args: argparse.Namespace,
    *,
    resilience: Resilience,
) -> int:
    """Run the evals, print the results, write the report. Exit 0 if every check passed, 1 if any failed."""
    runbooks = EmbeddingRunbookSource(load_scenario(golden_scenarios()[0]).runbooks, embeddings)  # the team's runbooks
    retrieval = evaluate_retrieval(runbooks)
    results: list[CaseResult] = []
    if not args.retrieval_only:
        scenarios = args.scenario or golden_scenarios()
        print(f"Investigating {len(scenarios)} golden incident(s) x {args.repeat}, one at a time…", file=sys.stderr)
        if args.langsmith:
            client = Client(
                api_key=settings.require_langsmith_api_key().get_secret_value(), api_url=settings.langsmith_endpoint
            )
            experiment, results = run_experiment(
                client,
                model,
                embeddings,
                scenarios,
                repeat=args.repeat,
                resilience=resilience,
                model_name=settings.model,
            )
            print(f"LangSmith experiment: {experiment} (dataset '{DATASET}')", file=sys.stderr)
        else:
            results = run_cases(
                model,
                embeddings,
                scenarios,
                repeat=args.repeat,
                resilience=resilience,
                on_case=_print_case,
                pause_seconds=args.pause,
                retry_provider_errors=args.gate,
            )
    gate = check_gate(results, retrieval) if args.gate else None
    json_path, markdown_path = write_report(
        results, retrieval, settings.data_dir / "evals", model=settings.model, gate=gate.lines if gate else None
    )
    print(markdown_path.read_text().rstrip())
    print(f"\nReport: {markdown_path} (and {json_path.name})")
    if gate is not None:
        return EXIT_OK if gate.passed else EXIT_NO_REPORT
    return EXIT_OK if all(r.passed for r in results) and all(r.first for r in retrieval) else EXIT_NO_REPORT


def _print_case(case: CaseResult) -> None:
    failed = [g.name for g in case.grades if not g.passed]
    passed = len(case.grades) - len(failed)
    verdict = "all checks passed" if not failed else f"failed: {', '.join(failed)}"
    print(
        f"  {case.scenario} (run {case.repetition}): {passed}/{len(case.grades)} in {case.seconds:g} s, {verdict}",
        file=sys.stderr,
    )


def run_serve(settings: Settings, model: BaseChatModel, embeddings: Embeddings, *, host: str, port: int) -> int:
    """Run the HTTP API until stopped (Ctrl+C). Exit 1 if the API keys are missing or invalid."""
    try:
        app = create_app(settings, model=model, embeddings=embeddings)
    except ApiKeyConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_NO_REPORT
    print(f"RootCause API on http://{host}:{port} (docs: /docs). Stop with Ctrl+C.", file=sys.stderr)
    # uvicorn's own access log is off: RootCause logs each request as JSON (api.request), with its request id
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(args.log_level or settings.log_level)

    try:
        tracing = configure_tracing(settings)
        model = build_chat_model(settings)
        # only investigations search runbooks; building it makes no network call
        embeddings = build_embeddings(settings) if args.command in ("investigate", "serve", "eval") else None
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
        if args.command == "eval" and embeddings is not None:
            return run_eval(settings, model, embeddings, args, resilience=resilience)
        if args.command == "serve" and embeddings is not None:
            return run_serve(settings, model, embeddings, host=args.host, port=args.port)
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
        if args.command == "approve":
            return run_approve(model, args, checkpoint_path=checkpoint_path, resilience=resilience)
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
