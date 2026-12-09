"""The search_logs tool on its own (no agent, no model)."""

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from rootcause.connectors.fixtures import FixtureLogSource
from rootcause.domain.models import LogLevel, LogLine
from rootcause.tools import make_search_logs_tool

ALERT = datetime(2026, 11, 18, 15, 2, tzinfo=UTC)


def at(minutes_before_alert: int) -> datetime:
    return ALERT - timedelta(minutes=minutes_before_alert)


@pytest.fixture
def search_logs() -> BaseTool:
    logs = FixtureLogSource(
        [
            LogLine(timestamp=at(60), service="api", level=LogLevel.ERROR, message="old error, outside the window"),
            LogLine(timestamp=at(10), service="api", level=LogLevel.INFO, message="POST /orders 201"),
            LogLine(timestamp=at(5), service="api", level=LogLevel.WARNING, message="pool saturated"),
            LogLine(timestamp=at(4), service="api", level=LogLevel.ERROR, message="Timeout acquiring DB connection"),
            LogLine(timestamp=at(3), service="db", level=LogLevel.INFO, message="checkpoint"),
        ]
    )
    return make_search_logs_tool(logs, alert_time=ALERT)


def test_default_window_is_30_minutes_before_to_5_after(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api"}) == (
        "3 log line(s) (api, 14:32-15:07 UTC):\n"
        "14:52:00 INFO     POST /orders 201\n"
        "14:57:00 WARNING  pool saturated\n"
        "14:58:00 ERROR    Timeout acquiring DB connection"
    )


def test_filters_by_level_and_text(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api", "min_level": "warning", "contains": "timeout"}) == (
        "1 log line(s) (api, 14:32-15:07 UTC, level >= warning, containing 'timeout'):\n"
        "14:58:00 ERROR    Timeout acquiring DB connection"
    )


def test_says_when_the_limit_was_reached(search_logs: BaseTool) -> None:
    result = search_logs.invoke({"service": "api", "limit": 2})
    assert result.endswith("(limit of 2 reached: narrow the search to see more)")
    assert result.count("\n") == 3  # header + 2 lines + footer


def test_no_matches_is_a_clear_message(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api", "contains": "kafka"}) == (
        "No log lines matched (api, 14:32-15:07 UTC, containing 'kafka')."
    )


def test_unknown_service_is_returned_as_text_not_raised(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "checkout"}) == ("Error: unknown service 'checkout'; known services: api, db")


@pytest.mark.parametrize(
    "bad_args",
    [
        {"service": "api", "limit": 0},
        {"service": "api", "limit": 500},
        {"service": "api", "minutes_before_alert": 0},
        {"service": "api", "min_level": "fatal"},
        {"min_level": "error"},  # service missing
    ],
)
def test_invalid_arguments_are_rejected_before_the_tool_runs(
    search_logs: BaseTool, bad_args: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        search_logs.invoke(bad_args)


def test_the_model_sees_a_name_description_and_argument_schema(search_logs: BaseTool) -> None:
    assert search_logs.name == "search_logs"
    assert search_logs.description.startswith("Search the log lines of one service")
    schema = search_logs.args
    assert set(schema) == {"service", "minutes_before_alert", "minutes_after_alert", "min_level", "contains", "limit"}
    assert schema["limit"]["maximum"] == 200
