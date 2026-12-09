"""Tools: functions an LLM agent can ask to run. Each wraps a connector interface and returns plain text."""

from rootcause.tools.logs import SearchLogsInput, make_search_logs_tool

__all__ = ["SearchLogsInput", "make_search_logs_tool"]
