"""Remediation: actions the Incident Commander proposes, the human decisions on them, and what happened.

Nothing here runs anything. A proposed action is only a proposal: it runs after a person approves it (step 13),
and in this project only against a simulated target, never a real system.
"""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ActionKind = Literal["rollback", "scale", "restart"]
EDITABLE_FIELDS = ("to_version", "replicas")


class RemediationAction(BaseModel):
    """One remediation action for a human to approve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ActionKind = Field(description="rollback, scale or restart.")
    service: str = Field(min_length=1, description="The service to act on.")
    to_version: str | None = Field(
        default=None, description="rollback only: an earlier version of the service, from the deploy history."
    )
    replicas: int | None = Field(default=None, ge=1, le=50, description="scale only: the number of instances.")
    reason: str = Field(min_length=10, description="Why this action, based on the evidence.")
    runbook: str | None = Field(default=None, description="The id of the runbook this action follows, if any.")

    def describe(self) -> str:
        """One line, e.g. 'rollback checkout-api to v2.13.2'."""
        if self.kind == "rollback":
            return f"rollback {self.service} to {self.to_version}"
        if self.kind == "scale":
            return f"scale {self.service} to {self.replicas} replicas"
        return f"restart {self.service}"


class ActionPlan(BaseModel):
    """Remediation actions for a human to approve, fastest safe fix first. Empty if no action is warranted."""

    actions: list[RemediationAction] = Field(default_factory=list, max_length=3)


Verdict = Literal["approve", "reject", "edit"]


class Decision(BaseModel):
    """A person's decision on one proposed action (numbered from 1, as shown to them)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: int = Field(ge=1)
    verdict: Verdict
    changes: dict[str, str] = Field(default_factory=dict)  # edit only: to_version and/or replicas
    reason: str | None = None
    by: str = Field(min_length=1)
    at: AwareDatetime


ActionStatus = Literal["executed", "rejected", "failed"]


class ActionResult(BaseModel):
    """What happened to one proposed action after the decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int
    action: RemediationAction  # the action as approved (after any edit), or as proposed if rejected
    status: ActionStatus
    detail: str
    decided_by: str
    decided_at: AwareDatetime
