"""The metric and deploy tools on their own (no agent, no model). Expected outputs were captured from real runs."""

from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from rootcause.connectors.fixtures import FixtureDeploySource, FixtureMetricSource
from rootcause.domain.models import ChangeType, Deploy, MetricPoint, MetricSeries
from rootcause.tools import make_list_metrics_tool, make_query_metric_tool, make_recent_deploys_tool

ALERT = datetime(2026, 11, 18, 15, 2, tzinfo=UTC)

# 11 points, one per minute 14:52-15:02: flat at 1, then a step up to 9
POINTS = tuple(
    MetricPoint(timestamp=ALERT - timedelta(minutes=10 - i), value=v)
    for i, v in enumerate([1, 1, 1, 1, 1, 5, 9, 9, 9, 9, 9])
)
METRICS = FixtureMetricSource(
    [
        MetricSeries(service="api", metric="errors", unit="%", points=POINTS),
        MetricSeries(service="api", metric="cpu", unit="%", points=POINTS),
    ]
)


@pytest.fixture
def query_metric() -> BaseTool:
    return make_query_metric_tool(METRICS, alert_time=ALERT)


def test_list_metrics() -> None:
    tool = make_list_metrics_tool(METRICS)
    assert tool.invoke({"service": "api"}) == "Metrics for api: cpu, errors"
    assert tool.invoke({"service": "db"}) == "Error: unknown service 'db'; known services: api"


def test_query_metric_lists_stats_changes_and_every_point(query_metric: BaseTool) -> None:
    result = query_metric.invoke(
        {"service": "api", "metric": "errors", "minutes_before_alert": 10, "minutes_after_alert": 0}
    )
    assert result.splitlines() == [
        "api errors (%), 14:52-15:02 UTC, 11 points:",
        "min 1 at 14:52 | max 9 at 14:58 | first 1 | last 9",
        "biggest rise: +4 at 14:57 (1 → 5) | biggest drop: none",
        "14:52 1",
        "14:53 1",
        "14:54 1",
        "14:55 1",
        "14:56 1",
        "14:57 5",
        "14:58 9",
        "14:59 9",
        "15:00 9",
        "15:01 9",
        "15:02 9",
    ]


def test_query_metric_thins_long_series_but_keeps_stats_from_all_points(query_metric: BaseTool) -> None:
    result = query_metric.invoke(
        {"service": "api", "metric": "errors", "minutes_before_alert": 10, "minutes_after_alert": 0, "max_points": 5}
    )
    assert result.splitlines() == [
        "api errors (%), 14:52-15:02 UTC, 11 points, listing 1 of every 3 points and the last:",
        "min 1 at 14:52 | max 9 at 14:58 | first 1 | last 9",
        "biggest rise: +4 at 14:57 (1 → 5) | biggest drop: none",  # 14:57 isn't listed below, but is found here
        "14:52 1",
        "14:55 1",
        "14:58 9",
        "15:01 9",
        "15:02 9",
    ]


def test_query_metric_errors_and_empty_windows(query_metric: BaseTool) -> None:
    assert query_metric.invoke({"service": "api", "metric": "latency"}) == (
        "Error: unknown metric 'latency' for 'api'; known metrics: cpu, errors"
    )
    assert query_metric.invoke({"service": "db", "metric": "cpu"}) == (
        "Error: unknown service 'db'; known services: api"
    )
    after_all_points = make_query_metric_tool(METRICS, alert_time=ALERT + timedelta(hours=2))
    assert after_all_points.invoke({"service": "api", "metric": "errors", "minutes_before_alert": 30}) == (
        "No data points for api errors (%), 16:32-17:07 UTC."
    )


def test_single_point_has_no_changes() -> None:
    one = FixtureMetricSource([MetricSeries(service="api", metric="errors", unit="%", points=POINTS[:1])])
    result = make_query_metric_tool(one, alert_time=ALERT).invoke({"service": "api", "metric": "errors"})
    assert "biggest rise: n/a | biggest drop: n/a" in result


@pytest.mark.parametrize(
    "bad_args",
    [{"service": "api"}, {"service": "api", "metric": "errors", "max_points": 2}, {"metric": "errors"}],
)
def test_query_metric_rejects_invalid_arguments(query_metric: BaseTool, bad_args: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        query_metric.invoke(bad_args)


# ---------- deploys ----------


def deploy(deploy_id: str, service: str, minutes_before_alert: int, change: ChangeType) -> Deploy:
    return Deploy(
        id=deploy_id,
        service=service,
        version="v1",
        deployed_at=ALERT - timedelta(minutes=minutes_before_alert),
        author="dev",
        change_type=change,
        summary=f"change {deploy_id}",
    )


@pytest.fixture
def recent_deploys() -> BaseTool:
    source = FixtureDeploySource(
        [
            deploy("d1", "api", 7, ChangeType.CODE),
            deploy("d2", "db", 42, ChangeType.CONFIG),
            deploy("d3", "api", 600, ChangeType.CODE),
            deploy("d4", "api", -3, ChangeType.INFRA),  # 3 minutes AFTER the alert
        ]
    )
    return make_recent_deploys_tool(source, alert_time=ALERT)


def test_recent_deploys_default_is_three_hours_all_services(recent_deploys: BaseTool) -> None:
    assert recent_deploys.invoke({}).splitlines() == [
        "3 deploy(s) for all services (2026-11-18 12:02 to 2026-11-18 15:07 UTC), newest first:",
        "2026-11-18 15:05 UTC (3 min after the alert)  api v1  [infra]  by dev  (d4)",
        "    change d4",
        "2026-11-18 14:55 UTC (7 min before the alert)  api v1  [code]  by dev  (d1)",
        "    change d1",
        "2026-11-18 14:20 UTC (42 min before the alert)  db v1  [config]  by dev  (d2)",
        "    change d2",
    ]


def test_recent_deploys_one_service_over_a_week(recent_deploys: BaseTool) -> None:
    lines = recent_deploys.invoke({"service": "api", "minutes_before_alert": 10080}).splitlines()
    assert lines[0] == "3 deploy(s) for service 'api' (2026-11-11 15:02 to 2026-11-18 15:07 UTC), newest first:"
    assert lines[5] == "2026-11-18 05:02 UTC (10h 0m before the alert)  api v1  [code]  by dev  (d3)"


def test_recent_deploys_none_found(recent_deploys: BaseTool) -> None:
    assert recent_deploys.invoke({"service": "payments"}) == (
        "No deploys found for service 'payments' (2026-11-18 12:02 to 2026-11-18 15:07 UTC)."
    )


@pytest.mark.parametrize("bad_args", [{"minutes_before_alert": 0}, {"minutes_before_alert": 10081}])
def test_recent_deploys_rejects_invalid_arguments(recent_deploys: BaseTool, bad_args: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        recent_deploys.invoke(bad_args)
