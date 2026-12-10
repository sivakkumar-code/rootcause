"""LangSmith tracing: settings → environment, and the shape of one investigation's trace.

The trace tests use LangSmith's real tracer with a mock `Client`, so they check what would be sent to LangSmith
without any network call: which runs, under which parent, in which project, with which metadata.
"""

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client
from langsmith.run_helpers import tracing_context

from fakes import FAST_RETRIES, ScriptedChatModel, WordEmbeddings, report_call, tool_call
from rootcause import cli
from rootcause.agents import Investigation, investigate_incident
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.scenarios import load_scenario
from rootcause.tracing import configure_tracing, flush_traces

# --- settings → environment ---------------------------------------------------------------------------------------


def test_tracing_is_off_by_default_and_changes_nothing() -> None:
    environ: dict[str, str] = {}
    assert configure_tracing(Settings(), environ) is False
    assert environ == {}


def test_tracing_on_exports_the_settings_langchain_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    environ: dict[str, str] = {}

    assert configure_tracing(Settings(), environ) is True

    assert environ == {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-key", "LANGSMITH_PROJECT": "rootcause"}


def test_project_and_endpoint_can_be_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "rootcause-dev")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    environ: dict[str, str] = {}

    configure_tracing(Settings(), environ)

    assert environ["LANGSMITH_PROJECT"] == "rootcause-dev"
    assert environ["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"


def test_tracing_on_without_a_key_fails_and_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    environ: dict[str, str] = {}

    with pytest.raises(MissingAPIKeyError, match="LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set"):
        configure_tracing(Settings(), environ)

    assert environ == {}


def test_the_langsmith_key_is_hidden_when_settings_are_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    assert "test-key" not in repr(Settings())


# --- the trace of one investigation --------------------------------------------------------------------------------


def investigate_with_one_specialist() -> Investigation:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel(
        [tool_call("ask_log_analyst", "c1", question="What happened before the errors?"), report_call()]
    )
    specialists = ScriptedChatModel(
        [
            tool_call("summarize_logs", "s1", service="checkout-api"),
            AIMessage("Summary: the pool was full at 14:56, right after v2.14.0 started."),
        ]
    )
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


def traced_runs(client: MagicMock) -> dict[str, dict[str, Any]]:
    """Every run the tracer sent to the (mock) LangSmith client, by run id."""
    wait_for_all_tracers()
    return {str(call.kwargs["id"]): call.kwargs for call in client.create_run.call_args_list}


def parent_names(run: dict[str, Any], runs: dict[str, dict[str, Any]]) -> list[str]:
    """Names of the runs above this one, nearest first."""
    names = []
    while run.get("parent_run_id"):
        run = runs[str(run["parent_run_id"])]
        names.append(run["name"])
    return names


def test_one_investigation_is_one_trace_rooted_at_the_commander() -> None:
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client, project_name="test-project"):
        result = investigate_with_one_specialist()

    runs = traced_runs(client)
    roots = [r for r in runs.values() if not r.get("parent_run_id")]
    assert [r["name"] for r in roots] == ["incident_commander"]
    assert str(roots[0]["id"]) == result.investigation_id  # the id in the logs is the trace id
    assert {str(r["trace_id"]) for r in runs.values()} == {result.investigation_id}
    assert {r["session_name"] for r in runs.values()} == {"test-project"}


def test_a_specialist_is_nested_under_the_tool_call_that_asked_it() -> None:
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client, project_name="test-project"):
        investigate_with_one_specialist()

    runs = traced_runs(client)
    log_analyst = next(r for r in runs.values() if r["name"] == "log_analyst")
    # the resilience middleware that wraps every tool call shows up as its own run
    commander_side = ["ask_log_analyst", "tool_errors_as_messages.wrap_tool_call", "tools", "incident_commander"]
    assert parent_names(log_analyst, runs) == commander_side
    summarize = next(r for r in runs.values() if r["name"] == "summarize_logs")
    assert parent_names(summarize, runs)[-5:] == ["log_analyst", *commander_side]


def test_every_run_carries_the_investigation_metadata() -> None:
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client, project_name="test-project"):
        result = investigate_with_one_specialist()

    expected = {"investigation_id": result.investigation_id, "alert_id": "alrt-7731", "service": "checkout-api"}
    for run in traced_runs(client).values():
        metadata = run["extra"]["metadata"]
        assert {k: metadata.get(k) for k in expected} == expected, run["name"]


def test_flush_traces_waits_for_the_tracers(monkeypatch: pytest.MonkeyPatch) -> None:
    waited: list[bool] = []
    monkeypatch.setattr("rootcause.tracing.wait_for_all_tracers", lambda: waited.append(True))
    flush_traces()
    assert waited == [True]


# --- the CLI -------------------------------------------------------------------------------------------------------


def test_cli_with_tracing_prints_the_trace_id_on_stderr_and_flushes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-key", "LANGSMITH_PROJECT": "p"}.items():
        monkeypatch.setenv(name, value)  # set through monkeypatch, so configure_tracing's writes are undone
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: ScriptedChatModel([report_call()]))
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())
    flushed: list[bool] = []
    monkeypatch.setattr(cli, "flush_traces", lambda: flushed.append(True))
    client = MagicMock(spec=Client)

    with tracing_context(enabled=True, client=client):
        assert cli.main(["investigate", "--json"]) == 0

    captured = capsys.readouterr()
    root = next(r for r in traced_runs(client).values() if not r.get("parent_run_id"))
    assert captured.err == f"LangSmith trace: {root['id']} (project 'p')\n"
    assert root["session_name"] == "p"
    assert flushed == [True]


def test_cli_with_tracing_but_no_key_fails_before_running(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # and no LANGSMITH_API_KEY (conftest removed it)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    assert cli.main(["investigate"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set.")
