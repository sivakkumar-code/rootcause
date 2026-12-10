"""In-memory connectors over fixture data: free, offline and deterministic (same answer every run)."""

import re
from collections.abc import Iterable

from rootcause.connectors.base import Keep, UnknownMetricError, UnknownServiceError
from rootcause.domain.models import (
    Deploy,
    LogGroup,
    LogLevel,
    LogLine,
    LogSearchResult,
    LogSummary,
    MetricSeries,
    TimeRange,
)

_NUMBER = re.compile(r"\d+")


def message_pattern(message: str) -> str:
    """The message with every number replaced by '#', so lines that differ only in numbers group together."""
    return _NUMBER.sub("#", message)


class FixtureLogSource:
    def __init__(self, lines: Iterable[LogLine]) -> None:
        self._lines = sorted(lines, key=lambda line: line.timestamp)
        self._services = frozenset(line.service for line in self._lines)

    def _matching(
        self, service: str, time_range: TimeRange, min_level: LogLevel | None, contains: str | None
    ) -> list[LogLine]:
        if service not in self._services:
            raise UnknownServiceError(service, sorted(self._services))
        needle = contains.lower() if contains else None
        return [
            line
            for line in self._lines
            if line.service == service
            and time_range.contains(line.timestamp)
            and (min_level is None or line.level.rank >= min_level.rank)
            and (needle is None or needle in line.message.lower())
        ]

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
        if limit < 1:
            raise ValueError("limit must be at least 1")
        matches = self._matching(service, time_range, min_level, contains)
        kept = matches[-limit:] if keep == "latest" else matches[:limit]
        return LogSearchResult(lines=tuple(kept), total_matches=len(matches))

    def summarize(
        self,
        service: str,
        time_range: TimeRange,
        *,
        min_level: LogLevel | None = None,
        contains: str | None = None,
        top: int = 20,
    ) -> LogSummary:
        if top < 1:
            raise ValueError("top must be at least 1")
        matches = self._matching(service, time_range, min_level, contains)
        groups: dict[tuple[LogLevel, str], list[LogLine]] = {}
        for line in matches:
            groups.setdefault((line.level, message_pattern(line.message)), []).append(line)
        built = [
            LogGroup(
                level=level,
                pattern=pattern,
                example=lines[0].message,
                count=len(lines),
                first_seen=lines[0].timestamp,
                last_seen=lines[-1].timestamp,
            )
            for (level, pattern), lines in groups.items()
        ]
        largest = sorted(built, key=lambda g: (-g.count, g.first_seen))[:top]
        return LogSummary(
            groups=tuple(sorted(largest, key=lambda g: g.first_seen)),
            total_lines=len(matches),
            total_groups=len(built),
        )


class FixtureMetricSource:
    def __init__(self, series: Iterable[MetricSeries]) -> None:
        self._series = {(s.service, s.metric): s for s in series}
        self._services = frozenset(service for service, _ in self._series)

    def list_metrics(self, service: str) -> list[str]:
        if service not in self._services:
            raise UnknownServiceError(service, sorted(self._services))
        return sorted(metric for svc, metric in self._series if svc == service)

    def query(self, service: str, metric: str, time_range: TimeRange) -> MetricSeries:
        known = self.list_metrics(service)  # raises UnknownServiceError
        series = self._series.get((service, metric))
        if series is None:
            raise UnknownMetricError(service, metric, known)
        points = tuple(p for p in series.points if time_range.contains(p.timestamp))
        return series.model_copy(update={"points": points})


class FixtureDeploySource:
    def __init__(self, deploys: Iterable[Deploy]) -> None:
        self._deploys = sorted(deploys, key=lambda d: d.deployed_at, reverse=True)

    def recent(self, time_range: TimeRange, *, service: str | None = None) -> list[Deploy]:
        return [
            d for d in self._deploys if time_range.contains(d.deployed_at) and (service is None or d.service == service)
        ]
