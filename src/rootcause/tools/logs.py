"""The `search_logs` tool: lets an agent read one service's logs around the alert.

Design choices:
- The tool is built *from* a LogSource (fixture in tests, a real system later), so the agent never knows which.
- Time is given relative to the alert ("30 minutes before"), so the model never has to write timestamps.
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


class SearchLogsInput(BaseModel):
    """The arguments the model may send. Pydantic rejects anything else before the tool runs."""

    service: str = Field(description="Service name exactly as it appears in the alert, e.g. 'checkout-api'.")
    minutes_before_alert: int = Field(
        default=30, ge=1, le=240, description="Start of the window, in minutes before the alert."
    )
    minutes_after_alert: int = Field(
        default=5, ge=0, le=60, description="End of the window, in minutes after the alert."
    )
    min_level: LevelName | None = Field(
        default=None, description="Only this level and above, e.g. 'warning' or 'error'."
    )
    contains: str | None = Field(
        default=None, max_length=200, description="Only lines whose message contains this text (any case)."
    )
    limit: int = Field(default=50, ge=1, le=200, description="Maximum number of lines to return.")


def _format_line(line: LogLine) -> str:
    return f"{line.timestamp:%H:%M:%S} {line.level.upper():8} {line.message}"


def make_search_logs_tool(logs: LogSource, *, alert_time: datetime) -> BaseTool:
    """Build the search_logs tool for one investigation: searches `logs` around `alert_time`."""

    @tool(args_schema=SearchLogsInput)
    def search_logs(
        service: str,
        minutes_before_alert: int = 30,
        minutes_after_alert: int = 5,
        min_level: LevelName | None = None,
        contains: str | None = None,
        limit: int = 50,
    ) -> str:
        """Search the log lines of one service in a time window around the alert (times in UTC).

        Returns one line per log entry: time, level, message. Start with min_level='warning' to see problems,
        then use `contains` to look for specific text.
        """
        window = TimeRange(
            start=alert_time - timedelta(minutes=minutes_before_alert),
            end=alert_time + timedelta(minutes=minutes_after_alert),
        )
        level = LogLevel(min_level) if min_level else None
        try:
            lines = logs.search(service, window, min_level=level, contains=contains, limit=limit)
        except ConnectorError as error:
            return f"Error: {error}"

        criteria = f"{service}, {window.start:%H:%M}-{window.end:%H:%M} UTC"
        if level:
            criteria += f", level >= {level}"
        if contains:
            criteria += f", containing {contains!r}"
        if not lines:
            return f"No log lines matched ({criteria})."
        header = f"{len(lines)} log line(s) ({criteria}):"
        footer = [f"(limit of {limit} reached: narrow the search to see more)"] if len(lines) == limit else []
        return "\n".join([header, *map(_format_line, lines), *footer])

    return search_logs
