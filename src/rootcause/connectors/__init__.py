"""Connectors: how RootCause reads logs, metrics, deploys and runbooks.

Agents depend only on the interfaces in `base` (LogSource, MetricSource, DeploySource, RunbookSource).
Implementations are swappable: fixture files for tests and demos, real systems (Loki, Prometheus, …) later.
"""

from rootcause.connectors.base import (
    ConnectorError,
    DeploySource,
    LogSource,
    MetricSource,
    RunbookSource,
    UnknownMetricError,
    UnknownRunbookError,
    UnknownServiceError,
)

__all__ = [
    "ConnectorError",
    "DeploySource",
    "LogSource",
    "MetricSource",
    "RunbookSource",
    "UnknownMetricError",
    "UnknownRunbookError",
    "UnknownServiceError",
]
