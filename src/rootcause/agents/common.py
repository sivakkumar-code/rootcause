"""Pieces every RootCause agent shares: how an alert is shown to the model, and how a run is returned."""

from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from rootcause.domain.models import Alert
from rootcause.domain.remediation import ActionResult, RemediationAction
from rootcause.domain.report import IncidentReport

MIN_REPORT_CHARS = 20  # shorter specialist answers are treated as "no usable answer"
TITLES = {
    "ask_log_analyst": "Log Analyst",
    "ask_metrics_analyst": "Metrics Analyst",
    "ask_deploy_historian": "Deploy Historian",
    "ask_runbook_expert": "Runbook Expert",
}


@dataclass(frozen=True)
class SpecialistRun:
    """One question the Incident Commander asked a specialist, and what happened.

    `investigation` is None when the specialist didn't finish; `error` then says why. `round` is the commander's
    round of questions it belongs to (1 = the first questions; the Runbook Expert comes after the last round).
    """

    specialist: str
    question: str
    investigation: "Investigation | None"
    error: str | None = None
    round: int = 1


@dataclass(frozen=True)
class QuestionAnswer:
    """A follow-up question about a finished investigation, and the Incident Commander's answer."""

    question: str
    answer: str


@dataclass(frozen=True)
class Investigation:
    """The result of one agent run: the final answer plus every message, for display and tests.

    For the Incident Commander, `specialist_runs` also holds each specialist it asked, with their own messages,
    and `report` holds the validated IncidentReport (None if it didn't submit one).
    """

    answer: str
    messages: list[AnyMessage]
    specialist_runs: list[SpecialistRun] = field(default_factory=list)
    report: IncidentReport | None = None
    error: str | None = None  # set when the investigation failed (e.g. the model provider kept failing)
    # The Incident Commander's run id: the investigation_id in the logs and the trace id in LangSmith
    investigation_id: str = ""
    decisions: list[str] = field(default_factory=list)  # the commander's assessments and report checks, in order
    warnings: list[str] = field(default_factory=list)  # report problems still there after the last attempt
    # "new": investigated now; "resumed": an unfinished investigation was continued; "stored": finished earlier,
    # loaded from the checkpoint store without calling the model
    origin: Literal["new", "resumed", "stored"] = "new"
    follow_ups: list[QuestionAnswer] = field(default_factory=list)  # questions asked after it finished
    proposed_actions: list[RemediationAction] = field(default_factory=list)  # passed the checks; for a person
    awaiting_approval: bool = False  # paused until a person decides on the proposed actions
    dropped_actions: list[str] = field(default_factory=list)  # proposals that failed the checks: never offered
    action_results: list[ActionResult] = field(default_factory=list)  # what happened after the decisions

    @property
    def tool_calls(self) -> list[dict[str, object]]:
        return [dict(call) for m in self.messages if isinstance(m, AIMessage) for call in m.tool_calls]


def alert_to_message(alert: Alert) -> str:
    """The alert written as the first user message (the model only ever sees text)."""
    labels = ", ".join(f"{k}={v}" for k, v in sorted(alert.labels.items()))
    return (
        f"Alert {alert.id} fired at {alert.fired_at:%Y-%m-%d %H:%M} UTC.\n"
        f"Service: {alert.service}\n"
        f"Severity: {alert.severity}\n"
        f"Title: {alert.title}\n"
        f"Description: {alert.description}\n"
        f"Labels: {labels or 'none'}"
    )


def run_agent(
    agent: CompiledStateGraph,  # type: ignore[type-arg]
    alert: Alert,
    *,
    question: str | None = None,
    max_steps: int = 20,
) -> Investigation:
    """Give the alert (and optionally a question about it) to an agent and collect its run.

    `max_steps` stops an agent that never finishes (LangGraph raises GraphRecursionError).
    """
    text = alert_to_message(alert)
    if question:
        text += f"\n\nQuestion from the Incident Commander: {question}"
    result = agent.invoke({"messages": [HumanMessage(text)]}, {"recursion_limit": max_steps})
    messages: list[AnyMessage] = result["messages"]
    return Investigation(answer=messages[-1].text, messages=messages)


def answered(run: SpecialistRun) -> bool:
    """Did the specialist give a usable answer?"""
    return run.investigation is not None and len(run.investigation.answer.strip()) >= MIN_REPORT_CHARS
