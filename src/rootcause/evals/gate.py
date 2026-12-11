"""The eval gate: does a set of eval results meet the quality bar? (`rootcause eval --gate`, and CI.)

Pass rates, not "every case passes": in step 15 the same incidents gave different results from run to run, so the
gate runs each incident more than once and asks for a share of passes. The bar:
- every check passes in at least 75% of the cases;
- remediation passes in every case: proposing a wrong rollback (or one where none is right) is never acceptable;
- runbook retrieval finds the right runbook first for at least 90% of the questions, and in the top 3 for all.

Cases where a provider error (rate limit, overload) cost a specialist even after a retry say nothing about reasoning:
they are left out. If too few cases are left, the gate fails as inconclusive instead of passing on thin evidence.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from rootcause.evals.graders import GRADERS
from rootcause.evals.retrieval import RetrievalResult
from rootcause.evals.runner import CaseResult, provider_failures


@dataclass(frozen=True)
class Thresholds:
    check_pass_rate: float = 0.75
    remediation_pass_rate: float = 1.0  # a wrong rollback is never acceptable
    retrieval_first_rate: float = 0.90
    retrieval_top3_rate: float = 1.0
    min_counted_share: float = 0.75  # of the cases run, at least this share must be free of provider errors


DEFAULT_THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class GateResult:
    passed: bool
    lines: list[str]  # one per threshold: ✓ or ✗, the measured value and the bar


def _line(ok: bool, text: str) -> str:
    return f"{'✓' if ok else '✗'} {text}"


def check_gate(
    results: Sequence[CaseResult], retrieval: Sequence[RetrievalResult], thresholds: Thresholds = DEFAULT_THRESHOLDS
) -> GateResult:
    lines: list[str] = []
    passed = True
    if results:
        counted = [r for r in results if not provider_failures(r.outputs)]
        enough = len(counted) >= thresholds.min_counted_share * len(results)
        passed &= enough
        lines.append(
            _line(
                enough,
                f"cases counted: {len(counted)}/{len(results)} (provider errors left out; at least "
                f"{thresholds.min_counted_share:.0%} needed)" + ("" if enough else ": inconclusive"),
            )
        )
        for index, grader in enumerate(GRADERS):
            name = grader.__name__
            bar = thresholds.remediation_pass_rate if name == "remediation" else thresholds.check_pass_rate
            rate = sum(r.grades[index].passed for r in counted) / len(counted) if counted else 0.0
            ok = rate >= bar
            passed &= ok
            lines.append(_line(ok, f"{name}: {rate:.0%} (at least {bar:.0%})"))
    if retrieval:
        first = sum(r.first for r in retrieval) / len(retrieval)
        top3 = sum(r.in_top_3 for r in retrieval) / len(retrieval)
        first_ok, top3_ok = first >= thresholds.retrieval_first_rate, top3 >= thresholds.retrieval_top3_rate
        passed &= first_ok and top3_ok
        lines.append(
            _line(
                first_ok,
                f"retrieval, right runbook first: {first:.0%} (at least {thresholds.retrieval_first_rate:.0%})",
            )
        )
        lines.append(
            _line(
                top3_ok,
                f"retrieval, right runbook in the top 3: {top3:.0%} (at least {thresholds.retrieval_top3_rate:.0%})",
            )
        )
    if not results and not retrieval:
        return GateResult(False, ["✗ nothing was evaluated"])
    return GateResult(passed, lines)
