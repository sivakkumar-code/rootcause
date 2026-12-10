"""Pieces every RootCause agent shares: how an alert is shown to the model, and how a run is returned."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from uuid import UUID

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from rootcause.domain.models import Alert
from rootcause.domain.report import IncidentReport


@dataclass(frozen=True)
class SpecialistRun:
    """One question the Incident Commander asked a specialist, and what happened.

    `investigation` is None when the specialist didn't finish; `error` then says why.
    """

    specialist: str
    question: str
    investigation: "Investigation | None"
    error: str | None = None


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
    run_id: UUID | None = None,
    metadata: Mapping[str, str] | None = None,
) -> Investigation:
    """Give the alert (and optionally a question about it) to an agent and collect its run.

    `max_steps` stops an agent that never finishes (LangGraph raises GraphRecursionError).
    `run_id` and `metadata` label the run in a LangSmith trace (the run itself is named after the agent).
    """
    text = alert_to_message(alert)
    if question:
        text += f"\n\nQuestion from the Incident Commander: {question}"
    config: RunnableConfig = {"recursion_limit": max_steps, "metadata": dict(metadata or {})}
    if run_id is not None:
        config["run_id"] = run_id
    result = agent.invoke({"messages": [HumanMessage(text)]}, config)
    messages: list[AnyMessage] = result["messages"]
    report = result.get("structured_response")
    return Investigation(
        answer=messages[-1].text,
        messages=messages,
        report=report if isinstance(report, IncidentReport) else None,
    )
