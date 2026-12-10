"""Remediation policy: what the commander may propose, how decisions are checked, and running approved actions.

The rules are code, not prompt: an action must target a known service, a rollback must go to a version that ran
before (from the deploy history, so an invented version can't be approved by mistake), and only actions a person
approved run. Edited actions are checked again before they run.
"""

from collections.abc import Sequence

from pydantic import ValidationError

from rootcause.agents.resilience import describe_error
from rootcause.connectors.base import RemediationTarget
from rootcause.domain.remediation import EDITABLE_FIELDS, ActionResult, ActionStatus, Decision, RemediationAction
from rootcause.errors import RootCauseError
from rootcause.logs import get_logger

PROPOSE_TASK = """Propose remediation actions for a person to approve, based on the report and the Runbook \
Expert's answer: at most 3, the fastest safe fix first. Allowed actions:
- rollback: service and to_version, an earlier version of that service from the deploy history.
- scale: service and replicas (1-50).
- restart: service.
Give each action its reason and the runbook it follows. Propose none if no action is warranted. You don't run \
anything: a person decides."""


class InvalidDecisionError(RootCauseError):
    """A person's decisions don't fit the proposed actions (missing, duplicated, or an invalid edit)."""


def check_action(action: RemediationAction, target: RemediationTarget) -> list[str]:
    """Problems that make the action unsafe or impossible to run. Empty when there are none."""
    services = target.services()
    if action.service not in services:
        return [f"Unknown service '{action.service}'; actions can target: {', '.join(services)}."]
    problems = []
    if action.kind != "rollback" and action.to_version is not None:
        problems.append("to_version is only for a rollback.")
    if action.kind != "scale" and action.replicas is not None:
        problems.append("replicas is only for a scale action.")
    if action.kind == "rollback":
        problems += _check_rollback(action, target)
    if action.kind == "scale" and action.replicas is None:
        problems.append("A scale action needs replicas (1-50).")
    return problems


def _check_rollback(action: RemediationAction, target: RemediationTarget) -> list[str]:
    earlier = target.earlier_versions(action.service)
    if not earlier:
        return [f"{action.service} has no earlier version in the deploy history, so it can't be rolled back."]
    known = f"Earlier versions of {action.service} in the deploy history (newest first): {', '.join(earlier)}."
    if action.to_version is None:
        return [f"A rollback needs to_version. {known}"]
    if action.to_version == target.current_version(action.service):
        return [f"{action.service} already runs {action.to_version}. {known}"]
    if action.to_version not in earlier:
        return [f"{action.to_version} is not an earlier version of {action.service}. {known}"]
    return []


def apply_edit(action: RemediationAction, changes: dict[str, str]) -> RemediationAction:
    """The action with a person's changes. Raises InvalidDecisionError for unknown fields or invalid values."""
    unknown = sorted(set(changes) - set(EDITABLE_FIELDS))
    if unknown:
        raise InvalidDecisionError(f"Only {', '.join(EDITABLE_FIELDS)} can be edited, not {', '.join(unknown)}.")
    data = action.model_dump()
    for name, value in changes.items():
        if name == "replicas":
            if not value.isdigit():
                raise InvalidDecisionError(f"replicas must be a whole number, not {value!r}.")
            data[name] = int(value)
        else:
            data[name] = value
    try:
        return RemediationAction.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
        raise InvalidDecisionError(f"The edit is invalid: {problems}.") from None


def check_decisions(
    proposed: Sequence[RemediationAction], decisions: Sequence[Decision], target: RemediationTarget
) -> None:
    """Every action decided exactly once, and every edit valid. Raises InvalidDecisionError saying what's wrong."""
    numbers = [d.action for d in decisions]
    for number in numbers:
        if number > len(proposed):
            raise InvalidDecisionError(f"There is no action {number}; the actions are numbered 1 to {len(proposed)}.")
    repeated = sorted({n for n in numbers if numbers.count(n) > 1})
    if repeated:
        raise InvalidDecisionError(f"More than one decision for action {', '.join(map(str, repeated))}.")
    missing = [n for n in range(1, len(proposed) + 1) if n not in numbers]
    if missing:
        raise InvalidDecisionError(
            f"Decide on every action: approve or reject action {', '.join(map(str, missing))} too."
        )
    for decision in decisions:
        if decision.verdict != "edit":
            if decision.changes:
                raise InvalidDecisionError(f"Action {decision.action}: changes are only for an edit.")
            continue
        if not decision.changes:
            raise InvalidDecisionError(f"Action {decision.action}: an edit needs at least one change.")
        edited = apply_edit(proposed[decision.action - 1], decision.changes)
        problems = check_action(edited, target)
        if problems:
            raise InvalidDecisionError(f"Action {decision.action} as edited can't run: {' '.join(problems)}")


def run_actions(
    proposed: Sequence[RemediationAction],
    decisions: Sequence[Decision],
    target: RemediationTarget,
    *,
    investigation_id: str,
) -> list[ActionResult]:
    """Run the approved actions, in order, and record what happened to every action. Never raises: a failure is
    recorded and the next action still gets its turn."""
    log = get_logger()
    by_number = {d.action: d for d in decisions}
    results = []
    for number, proposal in enumerate(proposed, start=1):
        decision = by_number.get(number)
        if decision is None:  # check_decisions makes this impossible; never run an undecided action anyway
            continue
        action, detail = proposal, ""
        status: ActionStatus = "rejected"
        if decision.verdict == "reject":
            detail = "rejected" + (f": {decision.reason}" if decision.reason else "")
        else:
            try:
                action = apply_edit(proposal, decision.changes) if decision.verdict == "edit" else proposal
                problems = check_action(action, target)
                if problems:
                    detail = "not run: " + " ".join(problems)
                else:
                    detail = _run(action, target)
                    status = "executed"
            except Exception as error:  # the target failed (or a bug): record it, carry on with the next action
                status, detail = "failed", f"failed: {describe_error(error)}"
                log.error(
                    "action.failed", extra={"investigation_id": investigation_id, "action": number}, exc_info=True
                )
        log.info(
            "action.decided",
            extra={"investigation_id": investigation_id, "action": number, "kind": action.kind, "status": status},
        )
        results.append(
            ActionResult(
                number=number,
                action=action,
                status=status,
                detail=detail,
                decided_by=decision.by,
                decided_at=decision.at,
            )
        )
    return results


def _run(action: RemediationAction, target: RemediationTarget) -> str:
    if action.kind == "rollback":
        return target.rollback(action.service, action.to_version or "")
    if action.kind == "scale":
        return target.scale(action.service, action.replicas or 0)
    return target.restart(action.service)
