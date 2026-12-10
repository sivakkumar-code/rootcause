"""Every failure from steps 03-11, simulated with fake models: no network, no key, no waiting.

Retries use FAST_RETRIES (2 retries, no delay), so a call that always fails is attempted 3 times.
"""

import json
import logging
from collections import Counter

import pytest
from langchain_core.exceptions import ModelAuthenticationError, ModelConnectionError, ModelRateLimitError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage

from fakes import (
    FAST_RETRIES,
    LOG_REPORT,
    PLAN,
    VALID_REPORT,
    ScriptedChatModel,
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
from rootcause.agents import Investigation, analyze_logs, investigate_incident
from rootcause.agents.resilience import describe_error, should_retry
from rootcause.config import Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.models import LogSearchResult, LogSummary
from rootcause.domain.report import IncidentReport
from rootcause.llm import build_chat_model
from rootcause.scenarios import load_scenario

RATE_LIMIT = "429 RESOURCE_EXHAUSTED (fake)"


def rate_limited() -> ModelRateLimitError:
    return ModelRateLimitError(RATE_LIMIT)


def investigate(team: TeamChatModel) -> Investigation:
    scenario = load_scenario("checkout_db_pool")
    return investigate_incident(
        team,
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        runbooks=EmbeddingRunbookSource(scenario.runbooks, WordEmbeddings()),
        resilience=FAST_RETRIES,
    )


def events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "rootcause"]


# ---------- retries ----------


def test_retry_rule_follows_the_providers_classification() -> None:
    assert should_retry(ModelRateLimitError("429"))
    assert should_retry(ModelConnectionError("network down"))
    assert not should_retry(ModelAuthenticationError("invalid API key"))
    assert should_retry(RuntimeError("unknown failure"))


def test_a_rate_limited_commander_stage_is_retried_and_the_investigation_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    team = happy_team(commander=[rate_limited(), plan_call(), assess_call(), report_call()])

    result = investigate(team)

    assert len(team.received["commander"]) == 4  # the plan stage ran twice
    assert result.report == IncidentReport.model_validate(VALID_REPORT)
    failed = next(r for r in events(caplog) if r.getMessage() == "model.call_failed")
    assert (failed.agent, failed.error, failed.will_retry) == (  # type: ignore[attr-defined]
        "incident_commander.plan",
        "ModelRateLimitError",
        True,
    )


def test_retries_give_up_and_the_investigation_fails_cleanly(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    team = happy_team(commander=[rate_limited(), rate_limited(), rate_limited()])

    result = investigate(team)

    assert len(team.received["commander"]) == 3  # first attempt + 2 retries
    assert result.report is None
    assert result.error == f"ModelRateLimitError: {RATE_LIMIT}"
    assert result.answer == f"Investigation failed: ModelRateLimitError: {RATE_LIMIT}"
    finished = next(r for r in events(caplog) if r.getMessage() == "investigation.finished")
    assert finished.outcome == "failed"  # type: ignore[attr-defined]
    assert finished.investigation_id == result.investigation_id  # type: ignore[attr-defined]


def test_errors_that_are_not_retryable_are_not_retried() -> None:
    team = happy_team(commander=[ModelAuthenticationError("invalid API key"), plan_call()])

    result = investigate(team)

    assert len(team.received["commander"]) == 1
    assert result.error == "ModelAuthenticationError: invalid API key"


def test_a_bug_in_our_own_code_is_not_retried() -> None:
    """A graph retry re-runs the whole stage; a bug would only fail the same way again, after waiting."""
    team = happy_team(commander=[RuntimeError("a bug"), plan_call()])

    result = investigate(team)

    assert len(team.received["commander"]) == 1
    assert result.error == "RuntimeError: a bug"


def test_a_failure_after_the_first_round_keeps_the_specialist_runs() -> None:
    team = happy_team(commander=[plan_call(), ModelAuthenticationError("key revoked")])

    result = investigate(team)

    assert result.error == "ModelAuthenticationError: key revoked"
    assert [r.specialist for r in result.specialist_runs] == [
        "ask_log_analyst",
        "ask_metrics_analyst",
        "ask_deploy_historian",
    ]


# ---------- failures inside a specialist ----------


class BrokenLogSource:
    """A log source with a bug: every call raises (not a ConnectorError, so the tools don't expect it)."""

    def search(self, *args: object, **kwargs: object) -> LogSearchResult:
        raise RuntimeError("database disconnected")

    def summarize(self, *args: object, **kwargs: object) -> LogSummary:
        raise RuntimeError("database disconnected")


def test_a_bug_inside_a_tool_goes_back_to_the_model_as_an_error() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("summarize_logs", "t1", service="checkout-api"), AIMessage("Summary: n/a")])

    result = analyze_logs(model, BrokenLogSource(), scenario.alert, resilience=FAST_RETRIES)

    error = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert error.text == (
        "Error: the summarize_logs tool failed unexpectedly (RuntimeError: database disconnected). "
        "Try different arguments or another tool."
    )
    assert result.answer == "Summary: n/a"  # the agent carried on


# ---------- the CLI: exit codes, partial results, no tracebacks ----------


def fast_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROOTCAUSE_MODEL_RETRIES", "2")
    monkeypatch.setenv("ROOTCAUSE_RETRY_INITIAL_DELAY_SECONDS", "0")
    monkeypatch.setenv("ROOTCAUSE_RETRY_MAX_DELAY_SECONDS", "0")


def use_model(monkeypatch: pytest.MonkeyPatch, model: BaseChatModel) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: model)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def test_failed_investigation_shows_partial_results_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_settings(monkeypatch)
    use_model(monkeypatch, happy_team(commander=[plan_call(), rate_limited(), rate_limited(), rate_limited()]))

    assert cli.main(["investigate"]) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert f"Investigation failed: ModelRateLimitError: {RATE_LIMIT}" in out
    assert "Partial results (specialist reports received before it stopped):" in out
    assert f"## Log Analyst (asked: {PLAN['logs']})\n{LOG_REPORT}" in out


def test_a_failed_specialist_is_listed_in_the_partial_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_settings(monkeypatch)
    team = happy_team(commander=[plan_call(), *[rate_limited()] * 3], logs=[rate_limited()] * 3)
    use_model(monkeypatch, team)

    assert cli.main(["investigate"]) == cli.EXIT_FAILED
    assert f"## Log Analyst: no report (ModelRateLimitError: {RATE_LIMIT})" in capsys.readouterr().out


def test_a_specialist_run_alone_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_settings(monkeypatch)
    use_model(monkeypatch, ScriptedChatModel([rate_limited(), rate_limited(), rate_limited()]))

    assert cli.main(["investigate", "--agent", "metrics"]) == cli.EXIT_FAILED
    assert f"Investigation failed: ModelRateLimitError: {RATE_LIMIT}" in capsys.readouterr().out


def test_unexpected_errors_become_one_line_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the default settings (logs OFF), the terminal gets exactly one line, and no traceback anywhere."""
    use_model(monkeypatch, ScriptedChatModel([ModelConnectionError("network down")]))

    assert cli.main(["ask", "hello"]) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert captured.err == "error: ModelConnectionError: network down  (run with --log-level ERROR to see details)\n"
    assert "Traceback" not in captured.out + captured.err


# ---------- logs ----------


def test_logs_are_json_lines_with_the_investigation_id_and_no_incident_data(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(monkeypatch, happy_team())

    assert cli.main(["investigate", "--log-level", "INFO"]) == cli.EXIT_OK
    lines = capsys.readouterr().err.splitlines()
    logged = [json.loads(line) for line in lines]
    names = [e["event"] for e in logged]
    assert (names[0], names[-1]) == ("investigation.started", "investigation.finished")
    assert Counter(names) == {  # the three evidence specialists run in parallel, so their order varies
        "investigation.started": 1,
        "specialist.started": 4,
        "specialist.finished": 4,
        "commander.assessed": 1,
        "commander.proposed": 1,
        "investigation.finished": 1,
    }
    assert len({e["investigation_id"] for e in logged}) == 1  # one id ties the run together
    assert logged[-1]["outcome"] == "report"
    assert {"time", "level", "event"} <= set(logged[0])
    text = "\n".join(lines)
    assert "checkout-api 5xx" not in text  # the alert title isn't logged
    assert "v2.14.0" not in text  # nor the specialists' findings


# ---------- settings and the model client ----------


def test_the_gemini_client_gets_a_timeout_and_a_single_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("ROOTCAUSE_MODEL_TIMEOUT_SECONDS", "45")
    model = build_chat_model(Settings())
    assert model.timeout == 45  # type: ignore[attr-defined]
    assert model.max_retries == 1  # type: ignore[attr-defined]  # retries are done by the middleware instead


def test_resilience_settings_have_safe_defaults() -> None:
    settings = Settings()
    assert (settings.model_timeout_seconds, settings.model_retries) == (60, 3)
    assert (settings.retry_initial_delay_seconds, settings.retry_max_delay_seconds) == (5, 30)
    assert settings.log_level == "OFF"


def test_describe_error_is_one_short_line() -> None:
    assert describe_error(RuntimeError("first line\nsecond line")) == "RuntimeError: first line"
    assert describe_error(RuntimeError()) == "RuntimeError: "
    assert len(describe_error(RuntimeError("x" * 1000))) < 260


def test_with_logs_on_the_traceback_goes_to_the_json_log_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(monkeypatch, ScriptedChatModel([ModelConnectionError("network down")]))

    assert cli.main(["ask", "hello", "--log-level", "ERROR"]) == cli.EXIT_FAILED
    err_lines = capsys.readouterr().err.splitlines()
    logged = json.loads(err_lines[0])
    assert logged["event"] == "cli.unexpected_error"
    assert "Traceback (most recent call last)" in logged["exception"]  # the details, inside one JSON line
    assert err_lines[1] == "error: ModelConnectionError: network down  (run with --log-level ERROR to see details)"


def test_the_report_is_followed_by_which_specialists_actually_answered(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Facts from the recorded runs, not the model's own claims about who it asked."""
    fast_settings(monkeypatch)
    report = IncidentReport.model_validate(VALID_REPORT)
    without_metrics = [e.model_dump() for e in report.evidence if e.source != "metrics"]
    team = happy_team(
        commander=[plan_call(), assess_call(), report_call(evidence=without_metrics), actions_call()],
        metrics=[rate_limited()] * 3,
    )
    use_model(monkeypatch, team)

    assert cli.main(["investigate"]) == cli.EXIT_OK
    assert capsys.readouterr().out.splitlines()[-3] == (
        f"Specialists asked: Log Analyst ✓ · Metrics Analyst ✗ (ModelRateLimitError: {RATE_LIMIT}) · "
        "Deploy Historian ✓ · Runbook Expert ✓"
    )


def test_report_problems_left_after_the_last_attempt_are_printed_as_warnings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = report_call(runbooks=["disk-full"])
    use_model(monkeypatch, happy_team(commander=[plan_call(), assess_call(), bad, bad, actions_call()]))

    assert cli.main(["investigate"]) == cli.EXIT_OK
    assert capsys.readouterr().out.splitlines()[-3] == (
        "Warning (the report still has this problem): "
        "Runbook 'disk-full' was not cited by the Runbook Expert. List only runbooks it cited."
    )
