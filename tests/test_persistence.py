"""Saved investigations: one thread per incident in a SQLite checkpointer; resume, stored results, follow-ups."""

import logging
from pathlib import Path

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage

from fakes import (
    FAST_RETRIES,
    LOG_REPORT,
    VALID_REPORT,
    TeamChatModel,
    WordEmbeddings,
    actions_call,
    assess_call,
    happy_team,
    plan_call,
    report_call,
    tool_call,
)
from rootcause import cli
from rootcause.agents import Investigation
from rootcause.agents.commander import FOLLOW_UP_TASK, NoInvestigationError, ask_about_incident, investigate_incident
from rootcause.config import Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.models import Alert
from rootcause.domain.report import IncidentReport
from rootcause.persistence import ALLOWED_TYPES, CHECKPOINT_FILE, open_checkpointer
from rootcause.scenarios import load_scenario

SCENARIO = load_scenario("checkout_db_pool")
RUNBOOKS = EmbeddingRunbookSource(SCENARIO.runbooks, WordEmbeddings())
EXPECTED = IncidentReport.model_validate(VALID_REPORT)
RATE_LIMIT = ModelRateLimitError("429 (fake)")
QUESTION = "Why was the payments-api deploy ruled out?"
ANSWER = "Because d-1041 only changed log verbosity on payments-api, a different service."


def nothing_to_say() -> TeamChatModel:
    """A team with empty scripts: any model call fails, so a test can prove no call was made."""
    return TeamChatModel()


def investigate(
    team: TeamChatModel, path: Path, *, alert: Alert = SCENARIO.alert, fresh: bool = False
) -> Investigation:
    with open_checkpointer(path) as checkpointer:
        return investigate_incident(
            team,
            alert,
            logs=SCENARIO.logs,
            metrics=SCENARIO.metrics,
            deploys=SCENARIO.deploys,
            runbooks=RUNBOOKS,
            resilience=FAST_RETRIES,
            checkpointer=checkpointer,
            fresh=fresh,
        )


def ask(team: TeamChatModel, path: Path, question: str = QUESTION, *, alert: Alert = SCENARIO.alert) -> str:
    with open_checkpointer(path) as checkpointer:
        return ask_about_incident(team, alert, question, checkpointer=checkpointer, resilience=FAST_RETRIES).answer


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "data" / CHECKPOINT_FILE


# ---------- saving and loading every type ----------


def test_a_saved_investigation_loads_back_with_every_type_and_no_unregistered_type(
    db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """If a RootCause type were missing from ALLOWED_TYPES, it would load back as a plain dict (measured)."""
    caplog.set_level(logging.WARNING)
    team = happy_team(
        commander=[
            plan_call(),
            assess_call("a1", follow_ups=[("logs", "When exactly did the pool fill?")]),
            assess_call("a2"),
            report_call(),
        ],
        logs=[tool_call("summarize_logs", "s1", service="checkout-api"), AIMessage(LOG_REPORT), AIMessage(LOG_REPORT)],
    )
    first = investigate(team, db)
    ask(happy_team(commander=[AIMessage(ANSWER)]), db)

    stored = investigate(nothing_to_say(), db)

    assert db.is_file()  # the folder was created
    assert stored.origin == "stored"
    assert stored.report == first.report == EXPECTED
    assert stored.specialist_runs == first.specialist_runs  # dataclasses with LangChain messages inside
    assert stored.decisions == first.decisions
    assert [(qa.question, qa.answer) for qa in stored.follow_ups] == [(QUESTION, ANSWER)]
    messages = [r.getMessage() for r in caplog.records]
    assert not [m for m in messages if "unregistered type" in m or "Blocked deserialization" in m]


def test_the_allowed_types_are_rootcause_types_only() -> None:
    assert all(module.startswith("rootcause.") for module, _ in ALLOWED_TYPES)


# ---------- resume, stored, fresh ----------


def test_an_unfinished_investigation_resumes_without_running_finished_steps_again(db: Path) -> None:
    failed = investigate(happy_team(commander=[plan_call(), RATE_LIMIT, RATE_LIMIT, RATE_LIMIT]), db)
    assert failed.error == "ModelRateLimitError: 429 (fake)"
    assert failed.origin == "new"

    # the evidence specialists get no replies: if they ran again, their runs would come back as failures
    second = happy_team(commander=[assess_call(), report_call()], logs=[], metrics=[], deploys=[])
    resumed = investigate(second, db)

    assert resumed.origin == "resumed"
    assert resumed.report == EXPECTED
    assert [r.specialist for r in resumed.specialist_runs] == [
        "ask_log_analyst",
        "ask_metrics_analyst",
        "ask_deploy_historian",
        "ask_runbook_expert",
    ]
    assert [len(second.received[role]) for role in ("logs", "metrics", "deploys")] == [0, 0, 0]
    assert len(second.received["commander"]) == 2  # assess and report: the plan wasn't made again


def test_a_finished_investigation_is_shown_as_stored_without_model_calls(db: Path) -> None:
    first = investigate(happy_team(), db)

    stored = investigate(nothing_to_say(), db)

    assert stored.origin == "stored"
    assert stored.answer == first.answer
    assert stored.investigation_id != first.investigation_id  # each run has its own id (and trace)


def test_an_investigation_with_no_report_is_finished_too(db: Path) -> None:
    no_report = [plan_call(), assess_call(), AIMessage("The deploy."), AIMessage("The deploy, really.")]
    first = investigate(happy_team(commander=no_report), db)
    assert first.report is None

    stored = investigate(nothing_to_say(), db)

    assert stored.origin == "stored"
    assert stored.answer == "No report: the Incident Commander gave no valid IncidentReport in 2 tries."


def test_fresh_replaces_the_saved_investigation(db: Path) -> None:
    investigate(happy_team(), db)
    ask(happy_team(commander=[AIMessage(ANSWER)]), db)
    team = happy_team()

    again = investigate(team, db, fresh=True)

    assert again.origin == "new"
    assert len(team.received["commander"]) == 3
    assert again.follow_ups == []  # the old thread, with its questions, is gone


def test_each_incident_has_its_own_thread(db: Path) -> None:
    investigate(happy_team(), db)
    other = SCENARIO.alert.model_copy(update={"id": "alrt-9999"})

    result = investigate(happy_team(), db, alert=other)

    assert result.origin == "new"


# ---------- follow-up questions ----------


def test_a_follow_up_is_answered_from_the_record_and_saved(db: Path) -> None:
    investigate(happy_team(), db)
    team = happy_team(commander=[AIMessage(ANSWER)])

    answer = ask(team, db)

    assert answer == ANSWER
    asked = team.received["commander"][0][1].text
    assert "# Specialist reports\n\n## Log Analyst (round 1)" in asked
    assert "# The report\n\nSummary: The 14:55 deploy raised worker concurrency" in asked
    assert "# Earlier questions\n\nNone." in asked
    assert asked.endswith(f"# Question\n\n{QUESTION}\n\n# Your task\n{FOLLOW_UP_TASK}")
    assert [len(team.received[r]) for r in ("logs", "metrics", "deploys", "runbooks")] == [0, 0, 0, 0]


def test_later_follow_ups_see_the_earlier_ones(db: Path) -> None:
    investigate(happy_team(), db)
    ask(happy_team(commander=[AIMessage(ANSWER)]), db)
    team = happy_team(commander=[AIMessage("It was 14:56.")])

    ask(team, db, "When did the pool fill?")

    assert f"# Earlier questions\n\nQ: {QUESTION}\nA: {ANSWER}" in team.received["commander"][0][1].text


def test_a_follow_up_is_retried_on_a_rate_limit(db: Path) -> None:
    investigate(happy_team(), db)
    assert ask(happy_team(commander=[RATE_LIMIT, AIMessage(ANSWER)]), db) == ANSWER


def test_there_must_be_a_finished_investigation_to_ask_about(db: Path) -> None:
    with pytest.raises(NoInvestigationError, match=r"incident alrt-7731 has not been investigated\. Run"):
        ask(nothing_to_say(), db)

    investigate(happy_team(commander=[plan_call(), RATE_LIMIT, RATE_LIMIT, RATE_LIMIT]), db)  # stops halfway
    with pytest.raises(NoInvestigationError, match=r"incident alrt-7731 is unfinished\. Run `rootcause investigate`"):
        ask(nothing_to_say(), db)


# ---------- the CLI ----------


def use_team(monkeypatch: pytest.MonkeyPatch, team: TeamChatModel) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: team)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def test_investigations_are_saved_in_the_data_dir_by_default() -> None:
    assert Settings().data_dir == Path(".rootcause-data")


def test_cli_shows_a_finished_investigation_from_storage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, happy_team())
    assert cli.main(["investigate"]) == cli.EXIT_OK
    first = capsys.readouterr()
    assert Path(".rootcause-data/checkpoints.sqlite").is_file()  # tests run in a temporary folder (conftest)
    use_team(monkeypatch, nothing_to_say())

    assert cli.main(["investigate"]) == cli.EXIT_OK

    second = capsys.readouterr()
    assert second.out == first.out
    assert second.err == (
        "Shown from the saved investigation of alrt-7731 (no model calls). Use --fresh to investigate again.\n"
    )


def test_cli_resumes_an_unfinished_investigation_and_fresh_starts_over(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in {"ROOTCAUSE_MODEL_RETRIES": "0", "ROOTCAUSE_RETRY_INITIAL_DELAY_SECONDS": "0"}.items():
        monkeypatch.setenv(name, value)
    use_team(monkeypatch, happy_team(commander=[plan_call(), RATE_LIMIT]))
    assert cli.main(["investigate"]) == cli.EXIT_FAILED
    resumed = happy_team(commander=[assess_call(), report_call(), actions_call()], logs=[], metrics=[], deploys=[])
    use_team(monkeypatch, resumed)
    capsys.readouterr()

    assert cli.main(["investigate"]) == cli.EXIT_OK
    assert capsys.readouterr().err == (
        "Resumed the unfinished investigation of alrt-7731: finished steps were not run again.\n"
    )

    use_team(monkeypatch, happy_team())
    assert cli.main(["investigate", "--fresh"]) == cli.EXIT_OK
    assert capsys.readouterr().err == ""  # a new investigation: no note


def test_cli_followup_prints_the_answer(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_team(monkeypatch, happy_team())
    assert cli.main(["investigate"]) == cli.EXIT_OK
    use_team(monkeypatch, happy_team(commander=[AIMessage(ANSWER)]))
    capsys.readouterr()

    assert cli.main(["followup", QUESTION]) == cli.EXIT_OK
    assert capsys.readouterr().out == ANSWER + "\n"


def test_cli_followup_without_an_investigation_says_how_to_fix_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, nothing_to_say())

    assert cli.main(["followup", QUESTION]) == cli.EXIT_NO_REPORT

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "error: incident alrt-7731 has not been investigated. "
        "Run `rootcause investigate` first, then ask follow-up questions.\n"
    )
