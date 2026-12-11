"""Remediation behind human approval: proposals checked by code, a paused investigation, decisions, results.

Actions only ever run on SimulatedRemediation; nothing in RootCause can change a real system.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from fakes import (
    FAST_RETRIES,
    ROLLBACK,
    TeamChatModel,
    WordEmbeddings,
    actions_call,
    assess_call,
    happy_team,
    plan_call,
    report_call,
)
from rootcause import cli
from rootcause.agents import Investigation
from rootcause.agents.commander import (
    AwaitingApprovalError,
    NothingToApproveError,
    ask_about_incident,
    decide_on_actions,
    investigate_incident,
)
from rootcause.agents.remediation import (
    InvalidDecisionError,
    apply_edit,
    check_action,
    check_decisions,
    run_actions,
)
from rootcause.connectors import UnknownServiceError
from rootcause.connectors.remediation import SimulatedRemediation
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.remediation import Decision, RemediationAction
from rootcause.persistence import CHECKPOINT_FILE, open_checkpointer
from rootcause.scenarios import load_scenario

SCENARIO = load_scenario("checkout_db_pool")
RUNBOOKS = EmbeddingRunbookSource(SCENARIO.runbooks, WordEmbeddings())
NOW = datetime(2026, 11, 18, 15, 30, tzinfo=UTC)
RESTART: dict[str, object] = {
    "kind": "restart",
    "service": "payments-api",
    "reason": "In case payments-api is involved too.",
}


def target() -> SimulatedRemediation:
    return SimulatedRemediation.from_history(SCENARIO.deploys, until=SCENARIO.alert.fired_at)


def action(**fields: object) -> RemediationAction:
    return RemediationAction.model_validate({**ROLLBACK, **fields})


def decide(number: int, verdict: str = "approve", **fields: object) -> Decision:
    return Decision.model_validate({"action": number, "verdict": verdict, "by": "siva", "at": NOW, **fields})


# ---------- the simulated target ----------


def test_the_simulated_target_knows_the_versions_from_the_deploy_history() -> None:
    remediation = target()
    assert remediation.services() == ["checkout-api", "payments-api"]
    assert remediation.current_version("checkout-api") == "v2.14.0"
    assert remediation.earlier_versions("checkout-api") == ["v2.13.2"]  # deployed the day before (d-1039)
    assert remediation.earlier_versions("payments-api") == []
    with pytest.raises(UnknownServiceError, match="unknown service 'nope'"):
        remediation.current_version("nope")


def test_the_simulated_target_records_actions_and_changes_nothing_real() -> None:
    remediation = target()
    assert remediation.rollback("checkout-api", "v2.13.2") == (
        "Simulated: rolled back checkout-api from v2.14.0 to v2.13.2 (no real system was changed)."
    )
    assert remediation.current_version("checkout-api") == "v2.13.2"
    assert remediation.earlier_versions("checkout-api") == ["v2.14.0"]
    assert remediation.scale("checkout-api", 8).startswith("Simulated: scaled checkout-api from 4 to 8 replicas")
    assert remediation.restart("payments-api").startswith("Simulated: restarted payments-api")
    assert remediation.executed == [
        "rolled back checkout-api from v2.14.0 to v2.13.2",
        "scaled checkout-api from 4 to 8 replicas",
        "restarted payments-api",
    ]


def test_actions_describe_themselves_in_one_line() -> None:
    assert action().describe() == "rollback checkout-api to v2.13.2"
    assert action(kind="scale", to_version=None, replicas=8).describe() == "scale checkout-api to 8 replicas"
    assert RemediationAction.model_validate(RESTART).describe() == "restart payments-api"


# ---------- the checks ----------


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"service": "nope"}, "Unknown service 'nope'; actions can target: checkout-api, payments-api."),
        (
            {"to_version": None},
            "A rollback needs to_version. Earlier versions of checkout-api in the deploy "
            "history (newest first): v2.13.2.",
        ),
        (
            {"to_version": "v2.14.0"},
            "checkout-api already runs v2.14.0. Earlier versions of checkout-api in the "
            "deploy history (newest first): v2.13.2.",
        ),
        (
            {"to_version": "v2.13.0"},
            "v2.13.0 is not an earlier version of checkout-api. Earlier versions of "
            "checkout-api in the deploy history (newest first): v2.13.2.",
        ),
        (
            {"service": "payments-api", "to_version": "v5.3.0"},
            "payments-api has no earlier version in the deploy history, so it can't be rolled back.",
        ),
        ({"kind": "restart"}, "to_version is only for a rollback."),
        ({"replicas": 3}, "replicas is only for a scale action."),
        ({"kind": "scale", "to_version": None}, "A scale action needs replicas (1-50)."),
    ],
)
def test_an_unsafe_or_impossible_action_is_explained(fields: dict[str, object], problem: str) -> None:
    assert problem in check_action(action(**fields), target())


def test_valid_actions_have_no_problems() -> None:
    remediation = target()
    assert check_action(action(), remediation) == []
    assert check_action(action(kind="scale", to_version=None, replicas=8), remediation) == []
    assert check_action(RemediationAction.model_validate(RESTART), remediation) == []


def test_an_edit_changes_only_allowed_fields_to_valid_values() -> None:
    assert apply_edit(action(kind="scale", to_version=None, replicas=8), {"replicas": "12"}).replicas == 12
    with pytest.raises(InvalidDecisionError, match="Only to_version, replicas can be edited, not service"):
        apply_edit(action(), {"service": "payments-api"})
    with pytest.raises(InvalidDecisionError, match="replicas must be a whole number, not 'many'"):
        apply_edit(action(), {"replicas": "many"})
    with pytest.raises(InvalidDecisionError, match="The edit is invalid: replicas: Input should be less than or"):
        apply_edit(action(kind="scale", to_version=None, replicas=8), {"replicas": "500"})


@pytest.mark.parametrize(
    ("decisions", "message"),
    [
        ([decide(1), decide(2)], "There is no action 2; the actions are numbered 1 to 1."),
        ([decide(1), decide(1, "reject")], "More than one decision for action 1."),
        ([], "Decide on every action: approve or reject action 1 too."),
        ([decide(1, changes={"to_version": "v2.13.2"})], "Action 1: changes are only for an edit."),
        ([decide(1, "edit")], "Action 1: an edit needs at least one change."),
        ([decide(1, "edit", changes={"to_version": "v9"})], "Action 1 as edited can't run: v9 is not an earlier"),
    ],
)
def test_decisions_must_fit_the_proposed_actions(decisions: list[Decision], message: str) -> None:
    with pytest.raises(InvalidDecisionError, match=message.replace("(", r"\(").replace(")", r"\)")):
        check_decisions([action()], decisions, target())


def test_only_approved_actions_run_and_every_action_gets_a_result() -> None:
    remediation = target()
    proposed = [action(), RemediationAction.model_validate(RESTART), action(kind="scale", to_version=None, replicas=8)]
    decisions = [
        decide(1),
        decide(2, "reject", reason="payments is healthy"),
        decide(3, "edit", changes={"replicas": "6"}),
    ]

    results = run_actions(proposed, decisions, remediation, investigation_id="i1")

    assert [(r.number, r.status, r.detail) for r in results] == [
        (1, "executed", "Simulated: rolled back checkout-api from v2.14.0 to v2.13.2 (no real system was changed)."),
        (2, "rejected", "rejected: payments is healthy"),
        (3, "executed", "Simulated: scaled checkout-api from 4 to 6 replicas (no real system was changed)."),
    ]
    assert results[2].action.replicas == 6  # the action as edited
    assert (results[0].decided_by, results[0].decided_at) == ("siva", NOW)


def test_an_action_that_is_no_longer_valid_is_not_run() -> None:
    remediation = target()
    remediation.rollback("checkout-api", "v2.13.2")  # someone already rolled back

    results = run_actions([action()], [decide(1)], remediation, investigation_id="i1")

    assert results[0].status == "rejected"
    assert results[0].detail.startswith("not run: checkout-api already runs v2.13.2.")


class BrokenTarget(SimulatedRemediation):
    def rollback(self, service: str, to_version: str) -> str:
        raise RuntimeError("deploy pipeline unreachable")


def test_a_failing_action_is_recorded_and_the_next_one_still_runs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    remediation = BrokenTarget.from_history(SCENARIO.deploys, until=SCENARIO.alert.fired_at)
    proposed = [action(), RemediationAction.model_validate(RESTART)]

    results = run_actions(proposed, [decide(1), decide(2)], remediation, investigation_id="i1")

    assert [(r.status, r.detail) for r in results] == [
        ("failed", "failed: RuntimeError: deploy pipeline unreachable"),
        ("executed", "Simulated: restarted payments-api (no real system was changed)."),
    ]
    assert [r.getMessage() for r in caplog.records].count("action.decided") == 2


def test_an_action_without_a_decision_never_runs() -> None:
    remediation = target()
    assert run_actions([action()], [], remediation, investigation_id="i1") == []
    assert remediation.executed == []


# ---------- the paused investigation ----------


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / CHECKPOINT_FILE


def investigate(team: TeamChatModel, db: Path, remediation: SimulatedRemediation) -> Investigation:
    with open_checkpointer(db) as checkpointer:
        return investigate_incident(
            team,
            SCENARIO.alert,
            logs=SCENARIO.logs,
            metrics=SCENARIO.metrics,
            deploys=SCENARIO.deploys,
            runbooks=RUNBOOKS,
            resilience=FAST_RETRIES,
            checkpointer=checkpointer,
            remediation=remediation,
        )


def proposing(*proposals: AIMessage) -> TeamChatModel:
    return happy_team(commander=[plan_call(), assess_call(), report_call(), *proposals])


def test_a_proposal_with_an_invented_version_is_sent_back_with_the_real_versions(
    db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    invented = actions_call({**ROLLBACK, "to_version": "v2.13.0"}, call_id="x1")
    team = proposing(invented, actions_call(ROLLBACK, call_id="x2"))

    result = investigate(team, db, target())

    logged = next(r for r in caplog.records if r.getMessage() == "commander.proposal_problems")
    assert logged.problems == 1  # type: ignore[attr-defined]
    assert "v2.13" not in str(logged.__dict__)  # the log has the count, not the versions

    retry = team.received["commander"][4][1].text
    assert retry.endswith(
        "Your previous proposal had these problems. Fix them, or leave those actions out:\n"
        "- Action 1 (rollback checkout-api to v2.13.0): v2.13.0 is not an earlier version of checkout-api. "
        "Earlier versions of checkout-api in the deploy history (newest first): v2.13.2."
    )
    assert result.awaiting_approval
    assert result.proposed_actions == [action()]
    assert result.dropped_actions == []


def test_a_proposal_still_invalid_after_the_retry_is_dropped_and_never_offered(db: Path) -> None:
    invented = actions_call({**ROLLBACK, "to_version": "v2.13.0"})
    remediation = target()

    result = investigate(proposing(invented, invented), db, remediation)

    assert not result.awaiting_approval  # nothing valid to decide on: the investigation ends with the report
    assert result.proposed_actions == []
    assert result.dropped_actions[0].startswith(
        "Proposed action 'rollback checkout-api to v2.13.0' was dropped: v2.13.0 is not an earlier version"
    )
    assert remediation.executed == []


def test_with_no_actions_proposed_the_investigation_ends_with_the_report(db: Path) -> None:
    result = investigate(proposing(actions_call()), db, target())
    assert not result.awaiting_approval
    assert result.report is not None


def test_approved_actions_run_after_the_decision_and_the_results_are_saved(
    db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    remediation = target()
    paused = investigate(proposing(actions_call(ROLLBACK, RESTART)), db, remediation)
    assert paused.awaiting_approval
    assert remediation.executed == []  # nothing runs before a decision

    with open_checkpointer(db) as checkpointer:
        decided = decide_on_actions(
            TeamChatModel(),  # deciding makes no model call
            SCENARIO.alert,
            [decide(1), decide(2, "reject", reason="payments is healthy")],
            checkpointer=checkpointer,
            remediation=remediation,
        )

    assert remediation.executed == ["rolled back checkout-api from v2.14.0 to v2.13.2"]
    assert [(r.number, r.status) for r in decided.action_results] == [(1, "executed"), (2, "rejected")]
    assert not decided.awaiting_approval
    stored = investigate(TeamChatModel(), db, remediation)
    assert stored.origin == "stored"
    assert stored.action_results == decided.action_results  # saved, including who decided and when
    assert not [r for r in caplog.records if "unregistered type" in r.getMessage() or "Blocked" in r.getMessage()]


def test_invalid_decisions_run_nothing_and_the_actions_keep_waiting(db: Path) -> None:
    remediation = target()
    investigate(proposing(actions_call(ROLLBACK, RESTART)), db, remediation)

    with open_checkpointer(db) as checkpointer, pytest.raises(InvalidDecisionError, match="action 2 too"):
        decide_on_actions(
            TeamChatModel(), SCENARIO.alert, [decide(1)], checkpointer=checkpointer, remediation=remediation
        )

    assert remediation.executed == []
    assert investigate(TeamChatModel(), db, remediation).awaiting_approval


def test_deciding_needs_actions_that_are_waiting(db: Path) -> None:
    investigate(proposing(actions_call()), db, target())
    with open_checkpointer(db) as checkpointer, pytest.raises(NothingToApproveError, match="no actions waiting"):
        decide_on_actions(TeamChatModel(), SCENARIO.alert, [], checkpointer=checkpointer, remediation=target())


def test_a_follow_up_is_refused_while_actions_wait_and_does_not_discard_them(db: Path) -> None:
    """Measured: new input on a paused thread silently discards the pending approval."""
    investigate(proposing(actions_call(ROLLBACK)), db, target())

    with open_checkpointer(db) as checkpointer, pytest.raises(AwaitingApprovalError, match="rootcause approve"):
        ask_about_incident(TeamChatModel(), SCENARIO.alert, "Why?", checkpointer=checkpointer)

    assert investigate(TeamChatModel(), db, target()).awaiting_approval


def test_remediation_needs_a_checkpointer() -> None:
    with pytest.raises(ValueError, match="remediation needs a checkpointer"):
        investigate_incident(
            happy_team(),
            SCENARIO.alert,
            logs=SCENARIO.logs,
            metrics=SCENARIO.metrics,
            deploys=SCENARIO.deploys,
            runbooks=RUNBOOKS,
            remediation=target(),
        )


# ---------- the CLI ----------


def use_team(monkeypatch: pytest.MonkeyPatch, team: TeamChatModel) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: team)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())
    monkeypatch.setattr("getpass.getuser", lambda: "siva")


def test_cli_investigate_shows_the_proposals_and_waits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK, RESTART)))

    assert cli.main(["investigate"]) == cli.EXIT_WAITING

    assert capsys.readouterr().out.split("\n\nProposed actions", 1)[1] == (
        " (waiting for your approval; nothing has run):\n"
        "  1. rollback checkout-api to v2.13.2\n"
        "     why: d-1042 raised workers above the pool size; v2.13.2 ran without errors."
        "  [runbook: rollback-a-deploy]\n"
        "  2. restart payments-api\n"
        "     why: In case payments-api is involved too.\n"
        'Decide with: rootcause approve N … --reject N … --reason "…"  '
        "(approve with a change: --edit N to_version=VERSION or replicas=COUNT)\n"
    )


def test_cli_approve_runs_the_approved_actions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK, RESTART)))
    cli.main(["investigate"])
    capsys.readouterr()

    assert cli.main(["approve", "1", "--reject", "2", "--reason", "payments is healthy"]) == cli.EXIT_OK

    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["", "Actions:"]
    assert lines[2].startswith("  ✓ 1. rollback checkout-api to v2.13.2 (siva, ")
    assert lines[2].endswith(
        "UTC): Simulated: rolled back checkout-api from v2.14.0 to v2.13.2 (no real system was changed)."
    )
    assert lines[3].startswith("  ✗ 2. restart payments-api (siva, ")
    assert lines[3].endswith("UTC): rejected: payments is healthy")

    use_team(monkeypatch, TeamChatModel())
    assert cli.main(["investigate"]) == cli.EXIT_OK  # finished: shown from storage, with the results
    assert "  ✓ 1. rollback checkout-api to v2.13.2 (siva, " in capsys.readouterr().out


def test_cli_approve_with_an_edit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    scale = {**ROLLBACK, "kind": "scale", "to_version": None, "replicas": 8}
    use_team(monkeypatch, proposing(actions_call(scale)))
    cli.main(["investigate"])
    capsys.readouterr()

    assert cli.main(["approve", "--edit", "1", "replicas=6"]) == cli.EXIT_OK

    assert "scale checkout-api to 6 replicas (siva, " in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["approve", "1"], "error: Decide on every action: approve or reject action 2 too. Nothing was run.\n"),
        (["approve", "--edit", "x", "replicas"], "error: --edit needs an action number and FIELD=VALUE"),
        (["approve", "1", "2", "--edit", "1", "to_version=v9"], "error: Action 1 as edited can't run: v9 is not"),
        (["approve", "0", "2"], "error: Actions are numbered from 1, as shown under 'Proposed actions'."),
    ],
)
def test_cli_approve_explains_bad_decisions_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK, RESTART)))
    cli.main(["investigate"])
    capsys.readouterr()

    assert cli.main(args) == cli.EXIT_NO_REPORT

    captured = capsys.readouterr()
    assert captured.err.startswith(message)
    assert captured.err.endswith("Nothing was run.\n")
    assert captured.out == ""


def test_cli_approve_with_nothing_waiting(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_team(monkeypatch, TeamChatModel())
    assert cli.main(["approve", "1"]) == cli.EXIT_NO_REPORT
    assert capsys.readouterr().err == (
        "error: incident alrt-7731 has no actions waiting for approval. Nothing was run.\n"
    )


def test_cli_approve_exits_2_when_an_action_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK)))
    cli.main(["investigate"])
    monkeypatch.setattr(
        cli, "_remediation", lambda scenario: BrokenTarget.from_history(scenario.deploys, until=scenario.alert.fired_at)
    )
    capsys.readouterr()

    assert cli.main(["approve", "1"]) == cli.EXIT_FAILED
    assert "! 1. rollback checkout-api to v2.13.2" in capsys.readouterr().out


def test_cli_json_still_prints_only_json_while_waiting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK)))

    assert cli.main(["investigate", "--json"]) == cli.EXIT_WAITING

    captured = capsys.readouterr()
    assert captured.out.rstrip().endswith("}")
    assert captured.err == "Proposed actions are waiting for approval: run without --json to see them.\n"


def test_cli_shows_dropped_proposals(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    invented = actions_call({**ROLLBACK, "to_version": "v2.13.0"})
    use_team(monkeypatch, proposing(invented, invented))

    assert cli.main(["investigate"]) == cli.EXIT_OK

    assert "Dropped (failed the checks, never offered): Proposed action 'rollback checkout-api to v2.13.0'" in (
        capsys.readouterr().out
    )


def test_cli_followup_while_waiting_says_to_decide_first(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, proposing(actions_call(ROLLBACK)))
    cli.main(["investigate"])
    capsys.readouterr()

    assert cli.main(["followup", "Why?"]) == cli.EXIT_NO_REPORT
    assert capsys.readouterr().err == (
        "error: incident alrt-7731 has actions waiting for approval. Decide on them first with `rootcause approve`.\n"
    )


def test_follow_ups_know_what_was_done(db: Path) -> None:
    """Found in step 14's real run: a follow-up couldn't say which version was rolled back to."""
    remediation = target()
    investigate(proposing(actions_call(ROLLBACK, RESTART)), db, remediation)
    with open_checkpointer(db) as checkpointer:
        decide_on_actions(
            TeamChatModel(),
            SCENARIO.alert,
            [decide(1), decide(2, "reject", reason="payments is healthy")],
            checkpointer=checkpointer,
            remediation=remediation,
        )
        team = TeamChatModel(commander=[AIMessage("To v2.13.2.")])
        ask_about_incident(team, SCENARIO.alert, "Which version did we roll back to?", checkpointer=checkpointer)

    asked = team.received["commander"][0][1].text
    assert (
        "# Actions\n\n"
        "- 1. rollback checkout-api to v2.13.2: executed (decided by siva, 2026-11-18 15:30 UTC): Simulated: rolled "
        "back checkout-api from v2.14.0 to v2.13.2 (no real system was changed).\n"
        "- 2. restart payments-api: rejected (decided by siva, 2026-11-18 15:30 UTC): rejected: payments is healthy"
        "\n\n# Earlier questions"
    ) in asked
