"""Log tools for agents: `summarize_logs` (the big picture) and `search_logs` (the exact lines).

Design choices:
- Both tools are built *from* a LogSource (fixture in tests, a real system later), so agents never know which.
- Time is given relative to the alert ("60 minutes before"), so the model never has to write timestamps.
- Results are plain text, kept small: summaries group repeated lines, searches report how many lines matched in
  total, and very long messages are shortened.
- Connector errors (e.g. an unknown service) are returned as text, not raised: the model reads the message
  (which lists the valid names) and can retry. An exception would stop the whole agent.
"""

from datetime import datetime, timedelta
from typing import Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from rootcause.connectors.base import ConnectorError, LogSource
from rootcause.domain.models import LogLevel, LogLine, TimeRange

LevelName = Literal["debug", "info", "warning", "error", "critical"]
MAX_MESSAGE_CHARS = 300


class _LogQuery(BaseModel):
    """Arguments shared by both log tools. Pydantic rejects anything else before a tool runs."""

    service: str = Field(description="Service name exactly as it appears in the alert, e.g. 'checkout-api'.")
    minutes_after_alert: int = Field(
        default=5, ge=0, le=60, description="End of the window, in minutes after the alert."
    )
    min_level: LevelName | None = Field(
        default=None, description="Only this level and above, e.g. 'warning'. Leave empty to see every level."
    )
    contains: str | None = Field(
        default=None, max_length=200, description="Only lines whose message contains this text (any case)."
    )


class SummarizeLogsInput(_LogQuery):
    minutes_before_alert: int = Field(
        default=60, ge=1, le=240, description="Start of the window, in minutes before the alert."
    )
    top: int = Field(default=30, ge=1, le=100, description="Maximum number of message groups to show.")


class SearchLogsInput(_LogQuery):
    minutes_before_alert: int = Field(
        default=30, ge=1, le=240, description="Start of the window, in minutes before the alert."
    )
    limit: int = Field(default=50, ge=1, le=200, description="Maximum number of lines to return.")


def shorten(text: str, max_chars: int = MAX_MESSAGE_CHARS) -> str:
    """Cut very long messages (stack traces, JSON dumps) so one line can't flood the model's context."""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}…[+{len(text) - max_chars} chars]"


def _window(alert_time: datetime, before: int, after: int) -> TimeRange:
    return TimeRange(start=alert_time - timedelta(minutes=before), end=alert_time + timedelta(minutes=after))


def _criteria(service: str, window: TimeRange, level: LogLevel | None, contains: str | None) -> str:
    text = f"{service}, {window.start:%H:%M}-{window.end:%H:%M} UTC"
    if level:
        text += f", level >= {level}"
    if contains:
        text += f", containing {contains!r}"
    return text


def _format_line(line: LogLine) -> str:
    return f"{line.timestamp:%H:%M:%S} {line.level.upper():8} {shorten(line.message)}"


def make_summarize_logs_tool(logs: LogSource, *, alert_time: datetime) -> BaseTool:
    """Build the summarize_logs tool for one investigation."""

    @tool(args_schema=SummarizeLogsInput)
    def summarize_logs(
        service: str,
        minutes_before_alert: int = 60,
        minutes_after_alert: int = 5,
        min_level: LevelName | None = None,
        contains: str | None = None,
        top: int = 30,
    ) -> str:
        """Summarize ALL log lines of one service around the alert, grouped by message (times in UTC).

        Lines that differ only in numbers are grouped. Each group shows: count, level, first and last time, and
        one example message. Groups are in time order, so the list reads like a timeline. Use this first to see
        what happened and when, including what changed before errors started; then use search_logs for details.
        """
        window = _window(alert_time, minutes_before_alert, minutes_after_alert)
        level = LogLevel(min_level) if min_level else None
        try:
            summary = logs.summarize(service, window, min_level=level, contains=contains, top=top)
        except ConnectorError as error:
            return f"Error: {error}"

        criteria = _criteria(service, window, level, contains)
        if summary.total_lines == 0:
            return f"No log lines matched ({criteria})."
        shown = (
            f"{len(summary.groups)} of {summary.total_groups} groups"
            if summary.total_groups > len(summary.groups)
            else f"{summary.total_groups} groups"
        )
        rows = [
            f"{g.count:>4}x {g.level.upper():8} {g.first_seen:%H:%M:%S}"
            + (f" → {g.last_seen:%H:%M:%S}" if g.count > 1 else "           ")
            + f"  {shorten(g.example)}"
            for g in summary.groups
        ]
        header = f"{summary.total_lines} log line(s) in {shown} ({criteria}):"
        footer = (
            ["(only the largest groups are shown: filter by level or text to see the others)"]
            if summary.total_groups > len(summary.groups)
            else []
        )
        return "\n".join([header, *rows, *footer])

    return summarize_logs


def make_search_logs_tool(logs: LogSource, *, alert_time: datetime) -> BaseTool:
    """Build the search_logs tool for one investigation."""

    @tool(args_schema=SearchLogsInput)
    def search_logs(
        service: str,
        minutes_before_alert: int = 30,
        minutes_after_alert: int = 5,
        min_level: LevelName | None = None,
        contains: str | None = None,
        limit: int = 50,
    ) -> str:
        """Return the exact log lines of one service in a time window around the alert (times in UTC).

        One line per log entry: time, level, message. If more lines match than `limit`, the most recent ones
        (nearest the alert) are returned and the header says how many matched in total.
        """
        window = _window(alert_time, minutes_before_alert, minutes_after_alert)
        level = LogLevel(min_level) if min_level else None
        try:
            result = logs.search(service, window, min_level=level, contains=contains, limit=limit)
        except ConnectorError as error:
            return f"Error: {error}"

        criteria = _criteria(service, window, level, contains)
        if result.total_matches == 0:
            return f"No log lines matched ({criteria})."
        if result.truncated:
            header = (
                f"Showing the {len(result.lines)} most recent of {result.total_matches} matching log lines "
                f"({criteria}). Narrow the search, or use summarize_logs, to see the rest:"
            )
        else:
            header = f"{result.total_matches} log line(s) ({criteria}):"
        return "\n".join([header, *map(_format_line, result.lines)])

    return search_logs
