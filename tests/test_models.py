from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from rootcause.domain.models import Alert, LogLevel, Severity, TimeRange

T0 = datetime(2026, 11, 18, 14, 0, tzinfo=UTC)


def test_time_range_contains_both_ends() -> None:
    window = TimeRange(start=T0, end=T0 + timedelta(minutes=10))
    assert window.contains(T0)
    assert window.contains(T0 + timedelta(minutes=10))
    assert not window.contains(T0 + timedelta(minutes=10, seconds=1))


@pytest.mark.parametrize("end", [T0, T0 - timedelta(seconds=1)])
def test_time_range_end_must_be_after_start(end: datetime) -> None:
    with pytest.raises(ValidationError, match="end must be after start"):
        TimeRange(start=T0, end=end)


def test_timestamps_must_have_a_time_zone() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        TimeRange(start=datetime(2026, 11, 18, 14, 0), end=T0)  # no tzinfo on purpose


def test_models_are_frozen_and_reject_unknown_fields() -> None:
    alert = Alert(id="a1", service="s", title="t", severity=Severity.HIGH, fired_at=T0, description="d")
    with pytest.raises(ValidationError, match="frozen"):
        alert.title = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Alert.model_validate({**alert.model_dump(), "priority": "p1"})


def test_log_levels_are_ordered() -> None:
    assert LogLevel.DEBUG.rank < LogLevel.INFO.rank < LogLevel.WARNING.rank < LogLevel.ERROR.rank
    assert LogLevel.ERROR.rank < LogLevel.CRITICAL.rank
