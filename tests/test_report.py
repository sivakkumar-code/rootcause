"""The IncidentReport model and its text rendering."""

import pytest
from pydantic import ValidationError

from fakes import VALID_REPORT
from rootcause.domain.report import IncidentReport, render_report


def test_a_valid_report_renders_as_readable_text() -> None:
    report = IncidentReport.model_validate(VALID_REPORT)
    assert render_report(report).splitlines() == [
        "Summary: The 14:55 deploy raised worker concurrency above the DB pool size.",
        "Root cause: checkout-api v2.14.0 (d-1042) runs 32 workers against a pool of 20 connections.",
        "Evidence:",
        "- [logs] 14:55:05 Starting checkout-api v2.14.0 (workers=32, db_pool_size=20)",
        "- [metrics] 14:56 db_pool_in_use 7 → 20 connections",
        "- [deploys] 14:55 d-1042 raised worker concurrency from 8 to 32",
        "Timeline:",
        "- 14:55 v2.14.0 deployed",
        "- 15:02 alert fired",
        "Ruled out:",
        "- payments-api v5.3.1: log verbosity change to another service",
        "Confidence: high — logs, metrics and deploys agree on timing",
        "Next steps:",
        "- Roll back checkout-api to v2.13.2",
        "Runbooks: db-connection-pool-exhaustion, rollback-a-deploy",
    ]


def test_nothing_ruled_out_is_shown_as_none() -> None:
    report = IncidentReport.model_validate({**VALID_REPORT, "ruled_out": []})
    assert "Ruled out:\n- none\n" in render_report(report)


def test_runbooks_are_optional_and_shown_as_none() -> None:
    report = IncidentReport.model_validate({k: v for k, v in VALID_REPORT.items() if k != "runbooks"})
    assert report.runbooks == []
    assert render_report(report).endswith("\nRunbooks: none")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"summary": "_"}, "String should have at least 10 characters"),  # the step-05 failure can't pass
        ({"evidence": []}, "List should have at least 1 item"),
        ({"next_steps": []}, "List should have at least 1 item"),
        ({"confidence": "certain"}, "Input should be 'low', 'medium' or 'high'"),
        ({"evidence": [{"source": "traces", "time": "14:55", "finding": "a finding"}]}, "Input should be 'logs'"),
        ({"evidence": [{"source": "logs", "time": "2:55 PM", "finding": "a finding"}]}, "String should match pattern"),
        ({"timeline": [{"time": "1455", "event": "deploy"}]}, "String should match pattern"),
        ({"severity": "critical"}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_reports_are_rejected(change: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        IncidentReport.model_validate({**VALID_REPORT, **change})
