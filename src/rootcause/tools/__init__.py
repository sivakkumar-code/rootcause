"""Tools: functions an LLM agent can ask to run. Each wraps a connector interface and returns plain text."""

from rootcause.tools.deploys import RecentDeploysInput, make_recent_deploys_tool
from rootcause.tools.logs import (
    SearchLogsInput,
    SummarizeLogsInput,
    make_search_logs_tool,
    make_summarize_logs_tool,
    shorten,
)
from rootcause.tools.metrics import ListMetricsInput, QueryMetricInput, make_list_metrics_tool, make_query_metric_tool
from rootcause.tools.runbooks import (
    ReadRunbookInput,
    SearchRunbooksInput,
    make_read_runbook_tool,
    make_search_runbooks_tool,
)

__all__ = [
    "ListMetricsInput",
    "QueryMetricInput",
    "ReadRunbookInput",
    "RecentDeploysInput",
    "SearchLogsInput",
    "SearchRunbooksInput",
    "SummarizeLogsInput",
    "make_list_metrics_tool",
    "make_query_metric_tool",
    "make_read_runbook_tool",
    "make_recent_deploys_tool",
    "make_search_logs_tool",
    "make_search_runbooks_tool",
    "make_summarize_logs_tool",
    "shorten",
]
