"""Connector interfaces (Protocols) and their errors.

A Protocol describes *what methods a class must have*, not where it comes from. Any class with matching methods
counts as a LogSource, with no inheritance needed, and mypy checks it. That keeps agents independent of the data
backend: the same agent code works with fixture files, Grafana Loki, Datadog, …
"""

from collections.abc import Sequence
from typing import Literal, Protocol

from rootcause.domain.models import (
    Deploy,
    LogLevel,
    LogSearchResult,
    LogSummary,
    MetricSeries,
    Runbook,
    RunbookPassage,
    TimeRange,
)
from rootcause.errors import RootCauseError

Keep = Literal["latest", "earliest"]


class ConnectorError(RootCauseError):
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
    def __init__(self, runbook_id: str, known: Sequence[str]) -> None:
        super().__init__(f"unknown runbook {runbook_id!r}; known runbooks: {', '.join(sorted(known))}")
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
        keep: Keep = "latest",
    ) -> LogSearchResult:
        """Matching log lines of one service in the window, returned oldest first, plus the total match count.

        If more than `limit` lines match, `keep` decides which ones are returned: the `limit` most recent
        ("latest", the default: nearest the alert) or the `limit` oldest ("earliest").
        Raises UnknownServiceError for a service the source has never seen.
        """
        ...

    def summarize(
        self,
        service: str,
        time_range: TimeRange,
        *,
        min_level: LogLevel | None = None,
        contains: str | None = None,
        top: int = 20,
    ) -> LogSummary:
        """ALL matching lines grouped by message pattern (numbers replaced by #), groups in order of first_seen.

        If there are more than `top` groups, only the `top` largest are returned (`total_groups` says how many
        exist). Raises UnknownServiceError for a service the source has never seen.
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
    def search(self, query: str, *, limit: int = 4) -> list[RunbookPassage]:
        """The runbook sections closest in meaning to a free-text query, best match first."""
        ...

    def get(self, runbook_id: str) -> Runbook:
        """One runbook by id. Raises UnknownRunbookError."""
        ...


class RemediationTarget(Protocol):
    """Where approved remediation actions run. Every method that changes something returns what it did, as text.

    RootCause only calls the changing methods for actions a person approved.
    """

    def services(self) -> list[str]:
        """The services actions can target."""
        ...

    def current_version(self, service: str) -> str:
        """The version running now. Raises UnknownServiceError."""
        ...

    def earlier_versions(self, service: str) -> list[str]:
        """Versions that ran before the current one, newest first (what a rollback can go to)."""
        ...

    def rollback(self, service: str, to_version: str) -> str: ...

    def scale(self, service: str, replicas: int) -> str: ...

    def restart(self, service: str) -> str: ...
