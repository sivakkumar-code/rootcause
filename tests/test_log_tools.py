"""The two log tools on their own (no agent, no model)."""

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from rootcause.connectors.fixtures import FixtureLogSource
from rootcause.domain.models import LogLevel, LogLine
from rootcause.tools import make_search_logs_tool, make_summarize_logs_tool, shorten

ALERT = datetime(2026, 11, 18, 15, 2, tzinfo=UTC)


def at(minutes_before_alert: int) -> datetime:
    return ALERT - timedelta(minutes=minutes_before_alert)


def line(minutes_before_alert: int, level: LogLevel, message: str, service: str = "api") -> LogLine:
    return LogLine(timestamp=at(minutes_before_alert), service=service, level=level, message=message)


LOGS = FixtureLogSource(
    [
        line(90, LogLevel.ERROR, "old error, outside every default window"),
        line(45, LogLevel.INFO, "Starting api v2.14.0 (workers=32, db_pool_size=20)"),
        line(10, LogLevel.INFO, "POST /orders 201"),
        line(5, LogLevel.WARNING, "pool saturated"),
        line(4, LogLevel.ERROR, "Timeout acquiring DB connection (waiting=4)"),
        line(3, LogLevel.ERROR, "Timeout acquiring DB connection (waiting=8)"),
        line(3, LogLevel.INFO, "checkpoint", service="db"),
    ]
)


@pytest.fixture
def search_logs() -> BaseTool:
    return make_search_logs_tool(LOGS, alert_time=ALERT)


@pytest.fixture
def summarize_logs() -> BaseTool:
    return make_summarize_logs_tool(LOGS, alert_time=ALERT)


# ---------- summarize_logs ----------


def test_summary_default_window_is_60_minutes_and_reads_like_a_timeline(summarize_logs: BaseTool) -> None:
    assert summarize_logs.invoke({"service": "api"}) == (
        "5 log line(s) in 4 groups (api, 14:02-15:07 UTC):\n"
        "   1x INFO     14:17:00             Starting api v2.14.0 (workers=32, db_pool_size=20)\n"
        "   1x INFO     14:52:00             POST /orders 201\n"
        "   1x WARNING  14:57:00             pool saturated\n"
        "   2x ERROR    14:58:00 → 14:59:00  Timeout acquiring DB connection (waiting=4)"
    )


def test_summary_says_when_only_the_largest_groups_are_shown(summarize_logs: BaseTool) -> None:
    result = summarize_logs.invoke({"service": "api", "top": 1})
    assert result.splitlines() == [
        "5 log line(s) in 1 of 4 groups (api, 14:02-15:07 UTC):",
        "   2x ERROR    14:58:00 → 14:59:00  Timeout acquiring DB connection (waiting=4)",
        "(only the largest groups are shown: filter by level or text to see the others)",
    ]


def test_summary_no_match_and_unknown_service(summarize_logs: BaseTool) -> None:
    assert summarize_logs.invoke({"service": "api", "contains": "kafka"}) == (
        "No log lines matched (api, 14:02-15:07 UTC, containing 'kafka')."
    )
    assert (
        summarize_logs.invoke({"service": "checkout"}) == "Error: unknown service 'checkout'; known services: api, db"
    )


# ---------- search_logs ----------


def test_search_default_window_is_30_minutes_before_to_5_after(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api", "min_level": "warning"}) == (
        "3 log line(s) (api, 14:32-15:07 UTC, level >= warning):\n"
        "14:57:00 WARNING  pool saturated\n"
        "14:58:00 ERROR    Timeout acquiring DB connection (waiting=4)\n"
        "14:59:00 ERROR    Timeout acquiring DB connection (waiting=8)"
    )


def test_search_keeps_the_most_recent_lines_and_reports_the_total(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api", "limit": 2}).splitlines() == [
        "Showing the 2 most recent of 4 matching log lines (api, 14:32-15:07 UTC). "
        "Narrow the search, or use summarize_logs, to see the rest:",
        "14:58:00 ERROR    Timeout acquiring DB connection (waiting=4)",
        "14:59:00 ERROR    Timeout acquiring DB connection (waiting=8)",
    ]


def test_search_no_match_and_unknown_service(search_logs: BaseTool) -> None:
    assert search_logs.invoke({"service": "api", "contains": "kafka"}) == (
        "No log lines matched (api, 14:32-15:07 UTC, containing 'kafka')."
    )
    assert search_logs.invoke({"service": "checkout"}) == "Error: unknown service 'checkout'; known services: api, db"


# ---------- shared ----------


def test_long_messages_are_shortened_in_both_tools() -> None:
    long_logs = FixtureLogSource([line(1, LogLevel.ERROR, "Traceback " + "x" * 990)])  # 1000 characters
    for make in (make_search_logs_tool, make_summarize_logs_tool):
        text = make(long_logs, alert_time=ALERT).invoke({"service": "api"})
        assert text.endswith("x…[+700 chars]")
        assert len(text.splitlines()[1]) < 400
    assert shorten("short") == "short"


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
def test_search_rejects_invalid_arguments(search_logs: BaseTool, bad_args: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        search_logs.invoke(bad_args)


@pytest.mark.parametrize("bad_args", [{"service": "api", "top": 0}, {"service": "api", "minutes_after_alert": 61}])
def test_summary_rejects_invalid_arguments(summarize_logs: BaseTool, bad_args: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        summarize_logs.invoke(bad_args)


def test_the_model_sees_names_descriptions_and_argument_schemas(
    search_logs: BaseTool, summarize_logs: BaseTool
) -> None:
    assert summarize_logs.name == "summarize_logs"
    assert summarize_logs.description.startswith("Summarize ALL log lines of one service")
    assert set(summarize_logs.args) == {
        "service",
        "minutes_before_alert",
        "minutes_after_alert",
        "min_level",
        "contains",
        "top",
    }
    assert search_logs.name == "search_logs"
    assert set(search_logs.args) == {
        "service",
        "minutes_before_alert",
        "minutes_after_alert",
        "min_level",
        "contains",
        "limit",
    }
    assert search_logs.args["limit"]["maximum"] == 200
