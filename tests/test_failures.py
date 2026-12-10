"""Every failure from steps 03-07, simulated with fake models: no network, no key, no waiting.

Retries use FAST_RETRIES (2 retries, no delay), so a call that always fails is attempted 3 times.
"""

import json
import logging

import pytest
from langchain_core.exceptions import ModelAuthenticationError, ModelConnectionError, ModelRateLimitError
from langchain_core.messages import AIMessage, ToolMessage

from fakes import FAST_RETRIES, VALID_REPORT, ScriptedChatModel, WordEmbeddings, report_call, tool_call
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
LOG_REPORT = "Summary: v2.14.0 started at 14:55 with workers=32 and db_pool_size=20; the pool filled at 14:56."


def rate_limited() -> ModelRateLimitError:
    return ModelRateLimitError(RATE_LIMIT)


def investigate(commander: ScriptedChatModel, specialists: ScriptedChatModel) -> Investigation:
    scenario = load_scenario("checkout_db_pool")
    return investigate_incident(
        commander,
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        runbooks=EmbeddingRunbookSource(scenario.runbooks, WordEmbeddings()),
        specialist_model=specialists,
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


def test_a_rate_limited_call_is_retried_and_the_investigation_succeeds(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    commander = ScriptedChatModel([rate_limited(), report_call()])

    result = investigate(commander, ScriptedChatModel([]))

    assert commander.calls == 2
    assert result.report == IncidentReport.model_validate(VALID_REPORT)
    failed = next(r for r in events(caplog) if r.getMessage() == "model.call_failed")
    assert (failed.agent, failed.error, failed.will_retry) == ("incident_commander", "ModelRateLimitError", True)  # type: ignore[attr-defined]


def test_retries_give_up_and_the_investigation_fails_cleanly(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    commander = ScriptedChatModel([rate_limited(), rate_limited(), rate_limited()])

    result = investigate(commander, ScriptedChatModel([]))

    assert commander.calls == 3  # first attempt + 2 retries
    assert result.report is None
    assert result.error == f"ModelRateLimitError: {RATE_LIMIT}"
    assert result.answer == f"Investigation failed: ModelRateLimitError: {RATE_LIMIT}"
    finished = next(r for r in events(caplog) if r.getMessage() == "investigation.finished")
    assert finished.outcome == "failed"  # type: ignore[attr-defined]
    assert finished.investigation_id == result.investigation_id  # type: ignore[attr-defined]


def test_errors_that_are_not_retryable_are_not_retried() -> None:
    commander = ScriptedChatModel([ModelAuthenticationError("invalid API key"), report_call()])

    result = investigate(commander, ScriptedChatModel([]))

    assert commander.calls == 1
    assert result.error == "ModelAuthenticationError: invalid API key"


# ---------- failures inside a specialist ----------


def test_a_failing_specialist_is_reported_and_the_investigation_continues() -> None:
    commander = ScriptedChatModel(
        [tool_call("ask_metrics_analyst", "c1", question="When did the pool fill up?"), report_call()]
    )
    specialists = ScriptedChatModel([rate_limited(), rate_limited(), rate_limited()])

    result = investigate(commander, specialists)

    told = next(m.text for m in result.messages if isinstance(m, ToolMessage) and m.name == "ask_metrics_analyst")
    assert told == (
        f"The Metrics Analyst failed (ModelRateLimitError: {RATE_LIMIT}). "
        "Rely on the other specialists, or ask again later."
    )
    assert result.specialist_runs[0].investigation is None
    assert result.specialist_runs[0].error == f"ModelRateLimitError: {RATE_LIMIT}"
    assert result.report is not None  # the commander still finished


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


def use_model(monkeypatch: pytest.MonkeyPatch, model: ScriptedChatModel) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: model)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def test_failed_investigation_shows_partial_results_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_settings(monkeypatch)
    # one model for both roles, in call order: commander asks → Log Analyst answers → commander fails 3 times
    script = [tool_call("ask_log_analyst", "c1", question="What happened before the errors?"), AIMessage(LOG_REPORT)]
    use_model(monkeypatch, ScriptedChatModel([*script, rate_limited(), rate_limited(), rate_limited()]))

    assert cli.main(["investigate"]) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert f"Investigation failed: ModelRateLimitError: {RATE_LIMIT}" in out
    assert "Partial results (specialist reports received before it stopped):" in out
    assert f"## Log Analyst (asked: What happened before the errors?)\n{LOG_REPORT}" in out


def test_a_failed_specialist_is_listed_in_the_partial_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fast_settings(monkeypatch)
    script: list[AIMessage | Exception] = [
        tool_call("ask_log_analyst", "c1", question="What happened before the errors?"),
        *[rate_limited()] * 6,
    ]
    use_model(monkeypatch, ScriptedChatModel(script))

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
    script = [tool_call("ask_log_analyst", "c1", question="What happened before the errors?"), AIMessage(LOG_REPORT)]
    use_model(monkeypatch, ScriptedChatModel([*script, report_call()]))

    assert cli.main(["investigate", "--log-level", "INFO"]) == cli.EXIT_OK
    lines = capsys.readouterr().err.splitlines()
    logged = [json.loads(line) for line in lines]
    assert [e["event"] for e in logged] == [
        "investigation.started",
        "specialist.started",
        "specialist.finished",
        "investigation.finished",
    ]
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
    """A report can cite [metrics] evidence even if the Metrics Analyst failed; this line shows the facts."""
    fast_settings(monkeypatch)
    script: list[AIMessage | Exception] = [
        tool_call("ask_metrics_analyst", "c1", question="When did the pool fill up?"),
        rate_limited(),
        rate_limited(),
        rate_limited(),
        tool_call("ask_log_analyst", "c2", question="What happened before the errors?"),
        AIMessage(LOG_REPORT),
        report_call(),
    ]
    use_model(monkeypatch, ScriptedChatModel(script))

    assert cli.main(["investigate"]) == cli.EXIT_OK
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"Specialists asked: Metrics Analyst ✗ (ModelRateLimitError: {RATE_LIMIT}) · Log Analyst ✓"
    )
