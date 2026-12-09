"""In-memory connectors over fixture data: free, offline and deterministic (same answer every run)."""

import re
import tomllib
from collections.abc import Iterable

from rootcause.connectors.base import UnknownMetricError, UnknownRunbookError, UnknownServiceError
from rootcause.domain.models import Deploy, LogLevel, LogLine, MetricSeries, Runbook, TimeRange

_WORD = re.compile(r"[a-z0-9]+")
_FRONT_MATTER = re.compile(r"\A\+\+\+\n(?P<meta>.*?)\n\+\+\+\n(?P<body>.*)\Z", re.DOTALL)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class FixtureLogSource:
    def __init__(self, lines: Iterable[LogLine]) -> None:
        self._lines = sorted(lines, key=lambda line: line.timestamp)
        self._services = frozenset(line.service for line in self._lines)

    def search(
        self,
        service: str,
        time_range: TimeRange,
        *,
        min_level: LogLevel | None = None,
        contains: str | None = None,
        limit: int = 100,
    ) -> list[LogLine]:
        if service not in self._services:
            raise UnknownServiceError(service, sorted(self._services))
        if limit < 1:
            raise ValueError("limit must be at least 1")
        needle = contains.lower() if contains else None
        found: list[LogLine] = []
        for line in self._lines:
            if line.service != service or not time_range.contains(line.timestamp):
                continue
            if min_level is not None and line.level.rank < min_level.rank:
                continue
            if needle is not None and needle not in line.message.lower():
                continue
            found.append(line)
            if len(found) == limit:
                break
        return found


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


class FixtureRunbookSource:
    """Keyword search over runbooks. (Semantic search with embeddings replaces this in a later step.)"""

    def __init__(self, runbooks: Iterable[Runbook]) -> None:
        self._runbooks = {r.id: r for r in runbooks}

    def get(self, runbook_id: str) -> Runbook:
        try:
            return self._runbooks[runbook_id]
        except KeyError:
            raise UnknownRunbookError(runbook_id) from None

    def search(self, query: str, *, limit: int = 3) -> list[Runbook]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        terms = _words(query)
        scored: list[tuple[int, str]] = []
        for runbook in self._runbooks.values():
            title, tags, body = _words(runbook.title), _words(" ".join(runbook.tags)), _words(runbook.body)
            score = sum(3 * (t in title) + 2 * (t in tags) + (t in body) for t in terms)
            if score > 0:
                scored.append((-score, runbook.id))  # best score first, then id for a stable order
        return [self._runbooks[runbook_id] for _, runbook_id in sorted(scored)[:limit]]


def runbook_from_markdown(text: str) -> Runbook:
    """Parse a runbook file: TOML front matter between `+++` lines, then the Markdown body."""
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise ValueError("runbook must start with TOML front matter between '+++' lines")
    meta = tomllib.loads(match["meta"])
    return Runbook.model_validate({**meta, "body": match["body"].strip()})
