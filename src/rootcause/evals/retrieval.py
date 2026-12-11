"""Retrieval eval: do runbook searches find the right runbook? Questions with the expected runbook, from step 10's
measurements: 13 that reuse the runbooks' own words and 11 paraphrases (where keyword search scored 3/11)."""

import json
from dataclasses import dataclass
from importlib import resources

from rootcause.connectors.base import RunbookSource


@dataclass(frozen=True)
class RetrievalCase:
    question: str
    runbook: str
    wording: str  # "same words" or "paraphrase"


@dataclass(frozen=True)
class RetrievalResult:
    case: RetrievalCase
    found: list[str]  # distinct runbook ids, best first

    @property
    def first(self) -> bool:
        return bool(self.found) and self.found[0] == self.case.runbook

    @property
    def in_top_3(self) -> bool:
        return self.case.runbook in self.found[:3]


def retrieval_cases() -> list[RetrievalCase]:
    data = json.loads((resources.files("rootcause.evals") / "retrieval_questions.json").read_text())
    return [RetrievalCase(**item) for item in data]


def evaluate_retrieval(runbooks: RunbookSource, cases: list[RetrievalCase] | None = None) -> list[RetrievalResult]:
    """Search each question; the runbooks of the 8 best sections, deduplicated, best first."""
    results = []
    for case in cases if cases is not None else retrieval_cases():
        passages = runbooks.search(case.question, limit=8)
        results.append(RetrievalResult(case, list(dict.fromkeys(p.runbook_id for p in passages))))
    return results
