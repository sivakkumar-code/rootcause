"""Graders: code checks of an investigation's content against the golden answer. Deterministic and free.

They read the investigation as the API returns it (`InvestigationOut` as JSON), so an eval grades exactly what a
client would see. Each grader returns a Grade: passed or not, a score from 0 to 1, and why.

These are the checks earlier steps postponed: the rollback version must be real (step 07 saw "v2.13.0"), metric
evidence labelled [metrics] (step 07 and step 10), red herrings ruled out (step 12 saw "Ruled out: none"), and the
report must not lean on a specialist that failed (step 08).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rootcause.evals.golden import GoldenAnswer

Outputs = dict[str, Any]  # an InvestigationOut as JSON


@dataclass(frozen=True)
class Grade:
    name: str
    passed: bool
    score: float
    comment: str


def _text(*parts: object) -> str:
    return " ".join(str(p) for p in parts if p).lower()


def _matches(text: str, terms: Sequence[str]) -> bool:
    return any(term.lower() in text for term in terms)


def root_cause_identified(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    report = outputs.get("report") or {}
    text = _text(report.get("root_cause"), report.get("summary"))
    missing = [group for group in golden.root_cause_mentions if not _matches(text, group)]
    found = len(golden.root_cause_mentions) - len(missing)
    return Grade(
        "root_cause_identified",
        not missing,
        found / len(golden.root_cause_mentions),
        "all expected facts named" if not missing else f"not named: {' / '.join(missing[0])}",
    )


def red_herrings_not_blamed(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    root_cause = _text((outputs.get("report") or {}).get("root_cause"))
    blamed = [term for term in golden.must_not_blame if term.lower() in root_cause]
    return Grade(
        "red_herrings_not_blamed",
        not blamed,
        0.0 if blamed else 1.0,
        f"root cause names {', '.join(blamed)}" if blamed else "no red herring blamed",
    )


def red_herrings_ruled_out(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    if not golden.red_herrings:
        return Grade("red_herrings_ruled_out", True, 1.0, "no red herrings in this incident")
    ruled_out = _text(
        *(f"{r.get('suspect')} {r.get('reason')}" for r in (outputs.get("report") or {}).get("ruled_out", []))
    )
    missed = [group for group in golden.red_herrings if not _matches(ruled_out, group)]
    found = len(golden.red_herrings) - len(missed)
    return Grade(
        "red_herrings_ruled_out",
        not missed,
        found / len(golden.red_herrings),
        "every red herring ruled out" if not missed else f"not ruled out: {' / '.join(missed[0])}",
    )


def evidence_labels(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    """Evidence that names a metric must be labelled [metrics] (seen wrong in steps 07 and 10)."""
    evidence = (outputs.get("report") or {}).get("evidence", [])
    if not evidence:
        return Grade("evidence_labels", False, 0.0, "no evidence")
    wrong = [
        e
        for e in evidence
        if e.get("source") != "metrics"
        and any(name.lower() in str(e.get("finding", "")).lower() for name in metric_names)
    ]
    return Grade(
        "evidence_labels",
        not wrong,
        1 - len(wrong) / len(evidence),
        "every metric finding labelled [metrics]"
        if not wrong
        else f"[{wrong[0].get('source')}] {wrong[0].get('time')} names a metric: {str(wrong[0].get('finding'))[:80]}",
    )


def evidence_kinds(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    sources = {e.get("source") for e in (outputs.get("report") or {}).get("evidence", [])}
    return Grade(
        "evidence_kinds",
        len(sources) >= 2,
        min(len(sources), 3) / 3,
        f"evidence from {', '.join(sorted(str(s) for s in sources)) or 'nothing'}",
    )


def runbooks_cited(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    cited = set((outputs.get("report") or {}).get("runbooks", []))
    missing = [r for r in golden.runbooks if r not in cited]
    return Grade(
        "runbooks_cited",
        not missing,
        1 - len(missing) / len(golden.runbooks) if golden.runbooks else 1.0,
        f"cited: {', '.join(sorted(cited)) or 'none'}" if not missing else f"missing: {', '.join(missing)}",
    )


def remediation(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    """The proposed rollback is the right one, or there is none when a rollback would be wrong."""
    rollbacks = [a for a in outputs.get("proposed_actions", []) if a.get("kind") == "rollback"]
    proposed = ", ".join(f"{a['service']} to {a.get('to_version')}" for a in rollbacks) or "no rollback"
    expected = golden.rollback
    if expected is None:
        return Grade(
            "remediation", not rollbacks, 0.0 if rollbacks else 1.0, f"expected no rollback; proposed: {proposed}"
        )
    right = [a for a in rollbacks if a["service"] == expected.service and a.get("to_version") == expected.to_version]
    others = [a for a in rollbacks if a not in right]
    passed = bool(right) and not others
    return Grade(
        "remediation",
        passed,
        1.0 if passed else 0.5 if right else 0.0,
        f"expected {expected.service} to {expected.to_version}; proposed: {proposed}",
    )


def specialists_answered(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    specialists = outputs.get("specialists", [])
    asked = {s["specialist"] for s in specialists}
    failed = [f"{s['specialist']} ({s['status']})" for s in specialists if s["status"] != "answered"]
    missing = sorted({"Log Analyst", "Metrics Analyst", "Deploy Historian", "Runbook Expert"} - asked)
    passed = not failed and not missing
    comment = (
        "all four answered"
        if passed
        else "; ".join(filter(None, [", ".join(failed), ", ".join(missing) and f"not asked: {', '.join(missing)}"]))
    )
    return Grade("specialists_answered", passed, 1.0 if passed else 0.0, comment)


def report_checks_clean(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> Grade:
    warnings = outputs.get("warnings", [])
    return Grade(
        "report_checks_clean", not warnings, 0.0 if warnings else 1.0, warnings[0][:100] if warnings else "no warnings"
    )


Grader = Callable[[Outputs, GoldenAnswer, Sequence[str]], Grade]
GRADERS: list[Grader] = [
    root_cause_identified,
    red_herrings_not_blamed,
    red_herrings_ruled_out,
    evidence_labels,
    evidence_kinds,
    runbooks_cited,
    remediation,
    specialists_answered,
    report_checks_clean,
]


def grade(outputs: Outputs, golden: GoldenAnswer, metric_names: Sequence[str]) -> list[Grade]:
    """Every grader's verdict. An investigation without a report fails every report check."""
    if outputs.get("report") is None:
        reason = f"no report ({outputs.get('status')}): {str(outputs.get('summary', ''))[:100]}"
        return [Grade(g.__name__, False, 0.0, reason) for g in GRADERS]
    return [grader(outputs, golden, metric_names) for grader in GRADERS]
