"""Typed, validated, immutable models for incident data.

Every model is frozen (can't be changed after creation) and forbids unknown fields, so bad data fails loudly
at the boundary instead of travelling deeper into the system. All timestamps must carry a time zone.
"""

from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class LogLevel(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        """Numeric order, so levels can be compared: DEBUG < INFO < WARNING < ERROR < CRITICAL."""
        return list(LogLevel).index(self)


class ChangeType(StrEnum):
    CODE = "code"
    CONFIG = "config"
    INFRA = "infra"


class TimeRange(_Model):
    """A closed time window [start, end]."""

    start: AwareDatetime
    end: AwareDatetime

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self

    def contains(self, moment: datetime) -> bool:
        return self.start <= moment <= self.end


class Alert(_Model):
    """What starts an investigation: a monitoring alert that fired."""

    id: str
    service: str
    title: str
    severity: Severity
    fired_at: AwareDatetime
    description: str
    labels: dict[str, str] = Field(default_factory=dict)


class LogLine(_Model):
    timestamp: AwareDatetime
    service: str
    level: LogLevel
    message: str
    attributes: dict[str, str] = Field(default_factory=dict)


class LogSearchResult(_Model):
    """Lines returned by a log search, plus how many lines matched in total (may be more than returned)."""

    lines: tuple[LogLine, ...]
    total_matches: int = Field(ge=0)

    @property
    def truncated(self) -> bool:
        return self.total_matches > len(self.lines)


class LogGroup(_Model):
    """Log lines that share a message pattern (numbers replaced by #), e.g. 10x "POST /orders # in #ms"."""

    level: LogLevel
    pattern: str
    example: str  # the first real message of the group, numbers included
    count: int = Field(ge=1)
    first_seen: AwareDatetime
    last_seen: AwareDatetime


class LogSummary(_Model):
    """All matching lines grouped by pattern. `groups` may hold fewer than `total_groups` (only the biggest)."""

    groups: tuple[LogGroup, ...]
    total_lines: int = Field(ge=0)
    total_groups: int = Field(ge=0)


class MetricPoint(_Model):
    timestamp: AwareDatetime
    value: float


class MetricSeries(_Model):
    """One metric of one service over time, e.g. checkout-api error_rate in %."""

    service: str
    metric: str
    unit: str
    points: tuple[MetricPoint, ...]


class Deploy(_Model):
    """A change shipped to production: the answer to "what changed?"."""

    id: str
    service: str
    version: str
    deployed_at: AwareDatetime
    author: str
    change_type: ChangeType
    summary: str


class Runbook(_Model):
    """A team's written procedure for a known kind of problem."""

    id: str
    title: str
    services: tuple[str, ...]
    tags: tuple[str, ...]
    body: str


class RunbookPassage(_Model):
    """One section of a runbook, found by a search. `score` is the similarity to the query (higher is closer)."""

    runbook_id: str
    title: str
    section: str  # the "## " heading the text is under, e.g. "Remediation"
    text: str
    score: float
