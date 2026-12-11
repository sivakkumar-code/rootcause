"""What the API sends and receives. Responses are built from an Investigation, without the specialists' raw messages
(their tool calls and log lines stay on the server): a client gets each specialist's final answer."""

from typing import Literal

from pydantic import BaseModel, Field

from rootcause.agents.common import TITLES, Investigation
from rootcause.agents.progress import specialist_status
from rootcause.domain.remediation import ActionResult, RemediationAction, Verdict
from rootcause.domain.report import IncidentReport

Status = Literal["report", "no_report", "failed", "awaiting_approval"]


class SpecialistOut(BaseModel):
    specialist: str
    round: int
    question: str
    status: str  # answered, failed, step limit reached, no usable answer
    answer: str | None
    error: str | None


class QuestionAnswerOut(BaseModel):
    question: str
    answer: str


class InvestigationOut(BaseModel):
    incident_id: str
    investigation_id: str  # empty for a stored investigation read without running
    origin: Literal["new", "resumed", "stored"]
    status: Status
    summary: str  # the report as text, or what went wrong
    report: IncidentReport | None
    specialists: list[SpecialistOut]
    decisions: list[str]
    warnings: list[str]
    proposed_actions: list[RemediationAction]
    dropped_actions: list[str]
    action_results: list[ActionResult]
    follow_ups: list[QuestionAnswerOut]

    @classmethod
    def of(cls, investigation: Investigation, incident_id: str) -> "InvestigationOut":
        status: Status
        if investigation.error:
            status = "failed"
        elif investigation.awaiting_approval:
            status = "awaiting_approval"
        else:
            status = "report" if investigation.report is not None else "no_report"
        return cls(
            incident_id=incident_id,
            investigation_id=investigation.investigation_id,
            origin=investigation.origin,
            status=status,
            summary=investigation.answer,
            report=investigation.report,
            specialists=[
                SpecialistOut(
                    specialist=TITLES[r.specialist],
                    round=r.round,
                    question=r.question,
                    status=specialist_status(r),
                    answer=r.investigation.answer if r.investigation else None,
                    error=r.error,
                )
                for r in investigation.specialist_runs
            ],
            decisions=investigation.decisions,
            warnings=investigation.warnings,
            proposed_actions=investigation.proposed_actions,
            dropped_actions=investigation.dropped_actions,
            action_results=investigation.action_results,
            follow_ups=[QuestionAnswerOut(question=qa.question, answer=qa.answer) for qa in investigation.follow_ups],
        )


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class DecisionIn(BaseModel):
    """A decision on one proposed action. Who decided comes from the API key, never from the request."""

    action: int = Field(ge=1)
    verdict: Verdict
    changes: dict[str, str] = Field(default_factory=dict)
    reason: str | None = Field(default=None, max_length=500)


class ApprovalIn(BaseModel):
    decisions: list[DecisionIn] = Field(min_length=1)
