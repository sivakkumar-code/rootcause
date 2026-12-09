"""Tools: functions an LLM agent can ask to run. Each wraps a connector interface and returns plain text."""

from rootcause.tools.logs import (
    SearchLogsInput,
    SummarizeLogsInput,
    make_search_logs_tool,
    make_summarize_logs_tool,
    shorten,
)

__all__ = [
    "SearchLogsInput",
    "SummarizeLogsInput",
    "make_search_logs_tool",
    "make_summarize_logs_tool",
    "shorten",
]
