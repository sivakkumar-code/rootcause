"""Fixture connectors, tested with small hand-made data (the full scenario has its own tests)."""

from datetime import UTC, datetime, timedelta

import pytest

from rootcause.connectors import (
    DeploySource,
    LogSource,
    MetricSource,
    RunbookSource,
    UnknownMetricError,
    UnknownRunbookError,
    UnknownServiceError,
)
from rootcause.connectors.fixtures import (
    FixtureDeploySource,
    FixtureLogSource,
    FixtureMetricSource,
    FixtureRunbookSource,
    message_pattern,
    runbook_from_markdown,
)
from rootcause.domain.models import (
    ChangeType,
    Deploy,
    LogLevel,
    LogLine,
    LogSearchResult,
    MetricPoint,
    MetricSeries,
    Runbook,
    TimeRange,
)

T0 = datetime(2026, 11, 18, 14, 0, tzinfo=UTC)


def minute(n: int) -> datetime:
    return T0 + timedelta(minutes=n)


def window(first: int, last: int) -> TimeRange:
    return TimeRange(start=minute(first), end=minute(last))


# ---------- logs ----------


@pytest.fixture
def logs() -> LogSource:  # typed as the interface: mypy checks FixtureLogSource satisfies LogSource
    return FixtureLogSource(
        [
            LogLine(timestamp=minute(3), service="api", level=LogLevel.ERROR, message="DB Timeout"),
            LogLine(timestamp=minute(1), service="api", level=LogLevel.INFO, message="started"),
            LogLine(timestamp=minute(2), service="api", level=LogLevel.WARNING, message="pool almost full"),
            LogLine(timestamp=minute(2), service="db", level=LogLevel.INFO, message="checkpoint"),
        ]
    )


def messages(result: LogSearchResult) -> list[str]:
    return [line.message for line in result.lines]


def test_log_search_returns_one_service_oldest_first(logs: LogSource) -> None:
    result = logs.search("api", window(0, 10))
    assert messages(result) == ["started", "pool almost full", "DB Timeout"]
    assert result.total_matches == 3
    assert not result.truncated


def test_log_search_filters(logs: LogSource) -> None:
    assert messages(logs.search("api", window(0, 10), min_level=LogLevel.WARNING)) == ["pool almost full", "DB Timeout"]
    assert messages(logs.search("api", window(0, 10), contains="timeout")) == ["DB Timeout"]  # any case
    assert messages(logs.search("api", window(2, 10))) == ["pool almost full", "DB Timeout"]


def test_log_search_limit_keeps_latest_by_default_and_reports_the_total(logs: LogSource) -> None:
    latest = logs.search("api", window(0, 10), limit=2)
    assert messages(latest) == ["pool almost full", "DB Timeout"]  # the 2 most recent, still oldest first
    assert (latest.total_matches, latest.truncated) == (3, True)
    assert messages(logs.search("api", window(0, 10), limit=2, keep="earliest")) == ["started", "pool almost full"]


def test_log_search_unknown_service_lists_known_ones(logs: LogSource) -> None:
    with pytest.raises(UnknownServiceError, match="unknown service 'checkout'; known services: api, db"):
        logs.search("checkout", window(0, 10))


def test_log_search_limit_must_be_positive(logs: LogSource) -> None:
    with pytest.raises(ValueError, match="limit must be at least 1"):
        logs.search("api", window(0, 10), limit=0)


# ---------- log summaries ----------


@pytest.fixture
def noisy_logs() -> LogSource:
    def line(at: int, level: LogLevel, message: str) -> LogLine:
        return LogLine(timestamp=minute(at), service="api", level=level, message=message)

    return FixtureLogSource(
        [
            line(1, LogLevel.INFO, "Starting api v2.14.0 (workers=32)"),
            *[line(2 + i, LogLevel.ERROR, f"Timeout after 2000ms (waiting={i})") for i in range(5)],
            *[line(3 + i, LogLevel.INFO, f"GET /health 200 in {10 + i}ms") for i in range(3)],
        ]
    )


def test_message_pattern_replaces_numbers() -> None:
    assert message_pattern("POST /orders 503 in 2001ms (waiting=12)") == "POST /orders # in #ms (waiting=#)"


def test_summarize_groups_lines_that_differ_only_in_numbers(noisy_logs: LogSource) -> None:
    summary = noisy_logs.summarize("api", window(0, 30))
    assert (summary.total_lines, summary.total_groups) == (9, 3)
    assert [(g.count, g.level.value, g.pattern) for g in summary.groups] == [
        (1, "info", "Starting api v#.#.# (workers=#)"),  # in order of first_seen: reads like a timeline
        (5, "error", "Timeout after #ms (waiting=#)"),
        (3, "info", "GET /health # in #ms"),
    ]
    timeout = summary.groups[1]
    assert timeout.example == "Timeout after 2000ms (waiting=0)"  # the first real message, numbers included
    assert (timeout.first_seen, timeout.last_seen) == (minute(2), minute(6))


def test_summarize_top_keeps_the_largest_groups_in_time_order(noisy_logs: LogSource) -> None:
    summary = noisy_logs.summarize("api", window(0, 30), top=2)
    assert [g.count for g in summary.groups] == [5, 3]
    assert (summary.total_lines, summary.total_groups) == (9, 3)  # totals still count everything


def test_summarize_filters_and_errors(noisy_logs: LogSource) -> None:
    assert noisy_logs.summarize("api", window(0, 30), min_level=LogLevel.ERROR).total_lines == 5
    assert noisy_logs.summarize("api", window(0, 30), contains="health").total_groups == 1
    with pytest.raises(UnknownServiceError):
        noisy_logs.summarize("checkout", window(0, 30))
    with pytest.raises(ValueError, match="top must be at least 1"):
        noisy_logs.summarize("api", window(0, 30), top=0)


# ---------- metrics ----------


@pytest.fixture
def metrics() -> MetricSource:
    points = tuple(MetricPoint(timestamp=minute(i), value=float(i)) for i in range(5))
    return FixtureMetricSource(
        [
            MetricSeries(service="api", metric="error_rate", unit="%", points=points),
            MetricSeries(service="api", metric="cpu", unit="%", points=points),
        ]
    )


def test_list_metrics(metrics: MetricSource) -> None:
    assert metrics.list_metrics("api") == ["cpu", "error_rate"]


def test_metric_query_keeps_only_points_in_the_window(metrics: MetricSource) -> None:
    series = metrics.query("api", "error_rate", window(1, 3))
    assert [p.value for p in series.points] == [1.0, 2.0, 3.0]
    assert (series.service, series.metric, series.unit) == ("api", "error_rate", "%")


def test_metric_query_errors(metrics: MetricSource) -> None:
    with pytest.raises(UnknownServiceError):
        metrics.query("payments", "error_rate", window(0, 4))
    with pytest.raises(UnknownMetricError, match="known metrics: cpu, error_rate"):
        metrics.query("api", "latency", window(0, 4))


# ---------- deploys ----------


def deploy(deploy_id: str, service: str, at: int) -> Deploy:
    return Deploy(
        id=deploy_id,
        service=service,
        version="v1",
        deployed_at=minute(at),
        author="dev",
        change_type=ChangeType.CODE,
        summary="change",
    )


def test_deploys_newest_first_and_filtered() -> None:
    source: DeploySource = FixtureDeploySource([deploy("d1", "api", 1), deploy("d2", "db", 2), deploy("d3", "api", 5)])
    assert [d.id for d in source.recent(window(0, 10))] == ["d3", "d2", "d1"]
    assert [d.id for d in source.recent(window(0, 10), service="api")] == ["d3", "d1"]
    assert [d.id for d in source.recent(window(2, 4))] == ["d2"]
    assert source.recent(window(0, 10), service="never-deployed") == []


# ---------- runbooks ----------

POOL_RUNBOOK = """+++
id = "pool"
title = "Connection pool exhaustion"
services = ["api"]
tags = ["database", "timeout"]
+++

# Pool
Requests time out waiting for a connection.
"""


def runbook(runbook_id: str, title: str, tags: tuple[str, ...] = (), body: str = "") -> Runbook:
    return Runbook(id=runbook_id, title=title, services=("api",), tags=tags, body=body)


def test_runbook_from_markdown() -> None:
    parsed = runbook_from_markdown(POOL_RUNBOOK)
    assert parsed.id == "pool"
    assert parsed.services == ("api",)
    assert parsed.tags == ("database", "timeout")
    assert parsed.body.startswith("# Pool")


def test_runbook_without_front_matter_is_rejected() -> None:
    with pytest.raises(ValueError, match="TOML front matter"):
        runbook_from_markdown("# just markdown\n")


def test_runbook_search_ranks_title_and_tags_above_body() -> None:
    source: RunbookSource = FixtureRunbookSource(
        [
            runbook("body-only", "Generic", body="a connection pool can be involved"),
            runbook("pool", "Connection pool exhaustion", tags=("database",)),
            runbook("unrelated", "Disk full", body="clean up logs"),
        ]
    )
    assert [r.id for r in source.search("connection pool")] == ["pool", "body-only"]
    assert [r.id for r in source.search("connection pool", limit=1)] == ["pool"]
    assert source.search("kubernetes") == []


def test_runbook_get() -> None:
    source = FixtureRunbookSource([runbook("pool", "Pool")])
    assert source.get("pool").title == "Pool"
    with pytest.raises(UnknownRunbookError, match="unknown runbook 'nope'"):
        source.get("nope")
    with pytest.raises(ValueError, match="limit must be at least 1"):
        source.search("pool", limit=0)
