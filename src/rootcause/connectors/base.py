"""Connector interfaces (Protocols) and their errors.

A Protocol describes *what methods a class must have*, not where it comes from. Any class with matching methods
counts as a LogSource, with no inheritance needed, and mypy checks it. That keeps agents independent of the data
backend: the same agent code works with fixture files, Grafana Loki, Datadog, …
"""

from collections.abc import Sequence
from typing import Protocol

from rootcause.domain.models import Deploy, LogLevel, LogLine, MetricSeries, Runbook, TimeRange


class ConnectorError(Exception):
    """Base class for errors a connector reports to its caller (later: to an agent, as a tool result)."""


class UnknownServiceError(ConnectorError):
    def __init__(self, service: str, known: Sequence[str]) -> None:
        super().__init__(f"unknown service {service!r}; known services: {', '.join(sorted(known))}")
        self.service = service


class UnknownMetricError(ConnectorError):
    def __init__(self, service: str, metric: str, known: Sequence[str]) -> None:
        super().__init__(f"unknown metric {metric!r} for {service!r}; known metrics: {', '.join(sorted(known))}")
        self.service = service
        self.metric = metric


class UnknownRunbookError(ConnectorError):
    def __init__(self, runbook_id: str) -> None:
        super().__init__(f"unknown runbook {runbook_id!r}")
        self.runbook_id = runbook_id


class LogSource(Protocol):
    def search(
        self,
        service: str,
        time_range: TimeRange,
        *,
        min_level: LogLevel | None = None,
        contains: str | None = None,
        limit: int = 100,
    ) -> list[LogLine]:
        """Log lines of one service in the window, oldest first.

        Raises UnknownServiceError for a service the source has never seen.
        """
        ...


class MetricSource(Protocol):
    def list_metrics(self, service: str) -> list[str]:
        """Names of the metrics available for a service. Raises UnknownServiceError."""
        ...

    def query(self, service: str, metric: str, time_range: TimeRange) -> MetricSeries:
        """One metric's points inside the window. Raises UnknownServiceError / UnknownMetricError."""
        ...


class DeploySource(Protocol):
    def recent(self, time_range: TimeRange, *, service: str | None = None) -> list[Deploy]:
        """Deploys inside the window, newest first. A service with no deploys gives an empty list."""
        ...


class RunbookSource(Protocol):
    def search(self, query: str, *, limit: int = 3) -> list[Runbook]:
        """The most relevant runbooks for a free-text query, best match first. No match gives an empty list."""
        ...

    def get(self, runbook_id: str) -> Runbook:
        """One runbook by id. Raises UnknownRunbookError."""
        ...
