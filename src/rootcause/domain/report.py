"""The Incident Commander's final report, as a validated structure instead of free text.

The commander must submit this object to finish. Pydantic checks every field; if the model sends invalid data,
the validation errors go back to the model and it tries again. A reply like "_" (seen in step 05) can't pass.

The field descriptions are sent to the model as part of the tool definition, so they double as instructions.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["logs", "metrics", "deploys"]
Confidence = Literal["low", "medium", "high"]

_UTC_TIME = r"^\d{2}:\d{2}(:\d{2})?$"


class _ReportPart(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Evidence(_ReportPart):
    source: Source = Field(description="Which specialist's report this evidence comes from.")
    time: str = Field(pattern=_UTC_TIME, description="UTC time of the finding, HH:MM or HH:MM:SS.")
    finding: str = Field(min_length=5, description="What the evidence shows, with the exact values or messages.")


class TimelineEvent(_ReportPart):
    time: str = Field(pattern=_UTC_TIME, description="UTC time, HH:MM or HH:MM:SS.")
    event: str = Field(min_length=3, description="What happened at that time.")


class RuledOut(_ReportPart):
    suspect: str = Field(min_length=3, description="Something that was checked as a possible cause.")
    reason: str = Field(min_length=5, description="Why the evidence says it is not the cause.")


class IncidentReport(_ReportPart):
    """Submit the final incident report. Call this once, when the investigation is complete.
    Base every field only on what the specialists reported."""

    summary: str = Field(min_length=10, max_length=600, description="One or two sentences: what happened and why.")
    root_cause: str = Field(min_length=10, description="What caused the incident, and what triggered it.")
    evidence: list[Evidence] = Field(
        min_length=1, description="The findings that support the root cause, each with its source and time."
    )
    timeline: list[TimelineEvent] = Field(min_length=1, description="The key events in time order.")
    ruled_out: list[RuledOut] = Field(
        default_factory=list, description="Suspects that were checked and are not the cause. Empty if none."
    )
    confidence: Confidence = Field(description="How strongly the evidence supports the root cause.")
    confidence_reason: str = Field(min_length=5, description="Why this confidence level.")
    next_steps: list[str] = Field(min_length=1, description="What a human should do next. You take no actions.")
    runbooks: list[str] = Field(
        default_factory=list,
        description="Ids of the runbooks the next steps follow, as the Runbook Expert gave them. Empty if none.",
    )


def render_report(report: IncidentReport) -> str:
    """The report as readable text (for the terminal, and later for Slack or a postmortem)."""
    lines = [
        f"Summary: {report.summary}",
        f"Root cause: {report.root_cause}",
        "Evidence:",
        *(f"- [{e.source}] {e.time} {e.finding}" for e in report.evidence),
        "Timeline:",
        *(f"- {t.time} {t.event}" for t in report.timeline),
        "Ruled out:",
        *([f"- {r.suspect}: {r.reason}" for r in report.ruled_out] or ["- none"]),
        f"Confidence: {report.confidence} — {report.confidence_reason}",
        "Next steps:",
        *(f"- {step}" for step in report.next_steps),
        f"Runbooks: {', '.join(report.runbooks) or 'none'}",
    ]
    return "\n".join(lines)
