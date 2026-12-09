"""Metric tools for agents: `list_metrics` and `query_metric`.

A 60-minute window holds ~60 points per metric, so `query_metric` sends a stats line (min, max, first, last) and
the points thinned to at most `max_points`, saying exactly how it thinned them. The model can ask for a smaller
window to see every point. Connector errors come back as text, like the log tools.
"""

from datetime import datetime, timedelta
from itertools import pairwise
from math import ceil

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from rootcause.connectors.base import ConnectorError, MetricSource
from rootcause.domain.models import MetricPoint, TimeRange


class ListMetricsInput(BaseModel):
    service: str = Field(description="Service name exactly as it appears in the alert, e.g. 'checkout-api'.")


class QueryMetricInput(BaseModel):
    service: str = Field(description="Service name, e.g. 'checkout-api'.")
    metric: str = Field(description="Metric name exactly as list_metrics returns it, e.g. 'error_rate'.")
    minutes_before_alert: int = Field(
        default=60, ge=1, le=240, description="Start of the window, in minutes before the alert."
    )
    minutes_after_alert: int = Field(
        default=5, ge=0, le=60, description="End of the window, in minutes after the alert."
    )
    max_points: int = Field(
        default=30, ge=5, le=200, description="Maximum number of points to list (more are thinned out)."
    )


def _thin(points: tuple[MetricPoint, ...], max_points: int) -> tuple[list[MetricPoint], int]:
    """Keep every `step`-th point (and always the last one) so at most about `max_points` are listed."""
    step = max(1, ceil(len(points) / max_points))
    kept = list(points[::step])
    if points and kept[-1] is not points[-1]:
        kept.append(points[-1])
    return kept, step


def _biggest_changes(points: tuple[MetricPoint, ...]) -> str:
    """The largest rise and drop between consecutive points, computed over ALL points (not the thinned list)."""
    if len(points) < 2:
        return "biggest rise: n/a | biggest drop: n/a"
    steps = [(b.value - a.value, a, b) for a, b in pairwise(points)]
    rise = max(steps, key=lambda s: s[0])
    drop = min(steps, key=lambda s: s[0])
    parts = []
    for label, (delta, before, after) in (("biggest rise", rise), ("biggest drop", drop)):
        if (label == "biggest rise" and delta > 0) or (label == "biggest drop" and delta < 0):
            parts.append(f"{label}: {delta:+g} at {after.timestamp:%H:%M} ({before.value:g} → {after.value:g})")
        else:
            parts.append(f"{label}: none")
    return " | ".join(parts)


def make_list_metrics_tool(metrics: MetricSource) -> BaseTool:
    @tool(args_schema=ListMetricsInput)
    def list_metrics(service: str) -> str:
        """List the names of the metrics available for one service."""
        try:
            names = metrics.list_metrics(service)
        except ConnectorError as error:
            return f"Error: {error}"
        return f"Metrics for {service}: {', '.join(names)}"

    return list_metrics


def make_query_metric_tool(metrics: MetricSource, *, alert_time: datetime) -> BaseTool:
    @tool(args_schema=QueryMetricInput)
    def query_metric(
        service: str,
        metric: str,
        minutes_before_alert: int = 60,
        minutes_after_alert: int = 5,
        max_points: int = 30,
    ) -> str:
        """Show one metric of one service around the alert (times in UTC): min, max, first and last value, the
        biggest rise and drop between consecutive points, then the values over time. Use it to see WHEN a metric
        started to change and by how much. Long windows list only some of the points: ask for a smaller window
        (e.g. minutes_before_alert=15) to see every point."""
        window = TimeRange(
            start=alert_time - timedelta(minutes=minutes_before_alert),
            end=alert_time + timedelta(minutes=minutes_after_alert),
        )
        try:
            series = metrics.query(service, metric, window)
        except ConnectorError as error:
            return f"Error: {error}"

        name = f"{service} {metric} ({series.unit}), {window.start:%H:%M}-{window.end:%H:%M} UTC"
        if not series.points:
            return f"No data points for {name}."
        points = series.points
        low = min(points, key=lambda p: p.value)
        high = max(points, key=lambda p: p.value)
        kept, step = _thin(points, max_points)
        shown = f"{len(points)} points" + (f", listing 1 of every {step} points and the last" if step > 1 else "")
        return "\n".join(
            [
                f"{name}, {shown}:",
                f"min {low.value:g} at {low.timestamp:%H:%M} | max {high.value:g} at {high.timestamp:%H:%M} | "
                f"first {points[0].value:g} | last {points[-1].value:g}",
                _biggest_changes(points),
                *(f"{p.timestamp:%H:%M} {p.value:g}" for p in kept),
            ]
        )

    return query_metric
