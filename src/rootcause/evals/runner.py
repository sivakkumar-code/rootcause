"""Run the golden incidents, grade them, and write a report (JSON for tools, Markdown for people).

Each case is a fresh investigation, saved only in memory (nothing touches the data dir's saved investigations), with
the remediation stage, so the proposed actions are graded too. Nothing runs: no decision is ever made in an eval.
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from rootcause.agents import investigate_incident
from rootcause.agents.resilience import Resilience
from rootcause.api.schemas import InvestigationOut
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.evals.golden import load_golden
from rootcause.evals.graders import GRADERS, Grade, grade
from rootcause.evals.retrieval import RetrievalResult
from rootcause.persistence import serializer
from rootcause.scenarios import load_scenario


@dataclass(frozen=True)
class CaseResult:
    scenario: str
    repetition: int
    grades: list[Grade]
    seconds: float
    outputs: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.grades)


def metric_names(scenario: str) -> list[str]:
    """The scenario's metric names (evidence naming one must be labelled [metrics])."""
    series = json.loads((resources.files("rootcause.scenarios") / scenario / "metrics.json").read_text())
    return sorted({s["metric"] for s in series})


def investigate_for_eval(
    model: BaseChatModel, embeddings: Embeddings, scenario_name: str, *, resilience: Resilience
) -> dict[str, Any]:
    """One fresh investigation of a golden incident, as the API would return it (JSON)."""
    scenario = load_scenario(scenario_name)
    result = investigate_incident(
        model,
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        runbooks=EmbeddingRunbookSource(scenario.runbooks, embeddings),
        resilience=resilience,
        checkpointer=InMemorySaver(serde=serializer()),  # a fresh thread, in memory: evals never touch saved ones
        remediation=scenario.remediation(),
    )
    return InvestigationOut.of(result, scenario.alert.id).model_dump(mode="json")


def run_cases(
    model: BaseChatModel,
    embeddings: Embeddings,
    scenarios: Sequence[str],
    *,
    repeat: int = 1,
    resilience: Resilience,
    on_case: Callable[[CaseResult], None] | None = None,
    pause_seconds: float = 0.0,
    retry_provider_errors: bool = False,
) -> list[CaseResult]:
    """Investigate and grade every scenario `repeat` times, one after another, waiting `pause_seconds` between
    cases. Measured in step 15: four investigations back to back (about 20 model calls in 70 s each) went over
    the free tier's 15 requests a minute, and a specialist failed after its retries.

    With `retry_provider_errors`, a case that a provider error cost a specialist is run once more (after the pause);
    the second result is kept, whatever it is."""
    results: list[CaseResult] = []
    for repetition in range(1, repeat + 1):
        for scenario in scenarios:
            if results and pause_seconds:
                time.sleep(pause_seconds)
            started = time.perf_counter()
            outputs = investigate_for_eval(model, embeddings, scenario, resilience=resilience)
            if retry_provider_errors and provider_failures(outputs):
                time.sleep(pause_seconds)
                started = time.perf_counter()
                outputs = investigate_for_eval(model, embeddings, scenario, resilience=resilience)
            case = CaseResult(
                scenario,
                repetition,
                grade(outputs, load_golden(scenario), metric_names(scenario)),
                round(time.perf_counter() - started, 1),
                outputs,
            )
            results.append(case)
            if on_case is not None:
                on_case(case)
    return results


PROVIDER_ERROR_MARKERS = ("RateLimit", "429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")


def provider_failures(outputs: dict[str, Any]) -> list[str]:
    """Specialists (or the commander) that failed on a provider error (rate limit, overload), not on reasoning."""
    failed = [
        s["specialist"]
        for s in outputs.get("specialists", [])
        if s.get("status") == "failed" and any(m in str(s.get("error")) for m in PROVIDER_ERROR_MARKERS)
    ]
    if outputs.get("status") == "failed" and any(m in str(outputs.get("summary")) for m in PROVIDER_ERROR_MARKERS):
        failed.append("Incident Commander")
    return failed


def summary_lines(results: Sequence[CaseResult], retrieval: Sequence[RetrievalResult]) -> list[str]:
    """The report as Markdown lines."""
    lines = ["# RootCause eval", ""]
    if results:
        names = [g.__name__ for g in GRADERS]
        hit = [(r, provider_failures(r.outputs)) for r in results]
        hit = [(r, who) for r, who in hit if who]
        lines += [
            f"**Investigations: {sum(r.passed for r in results)}/{len(results)} passed every check.**",
            "",
            *(
                [
                    "Provider errors (rate limit or overload, not reasoning) cost these cases a specialist; their "
                    "results understate quality: "
                    + "; ".join(f"{r.scenario} run {r.repetition} ({', '.join(who)})" for r, who in hit),
                    "",
                ]
                if hit
                else []
            ),
            "| Scenario | Run | " + " | ".join(names) + " | Seconds |",
            "|---|---|" + "---|" * len(names) + "---|",
        ]
        for r in results:
            marks = " | ".join("✓" if g.passed else "✗" for g in r.grades)
            lines.append(f"| {r.scenario} | {r.repetition} | {marks} | {r.seconds:g} |")
        lines += ["", "| Check | Passed |", "|---|---|"]
        for index, name in enumerate(names):
            passed = sum(r.grades[index].passed for r in results)
            lines.append(f"| {name} | {passed}/{len(results)} |")
        failures = [(r, g) for r in results for g in r.grades if not g.passed]
        if failures:
            lines += ["", "## Failed checks", ""]
            lines += [f"- {r.scenario} (run {r.repetition}) **{g.name}**: {g.comment}" for r, g in failures]
    if retrieval:
        lines += ["", "## Runbook retrieval", "", "| Questions | First | Top 3 |", "|---|---|---|"]
        for wording in ("same words", "paraphrase"):
            group = [r for r in retrieval if r.case.wording == wording]
            first, top3 = sum(r.first for r in group), sum(r.in_top_3 for r in group)
            lines.append(f"| {wording} ({len(group)}) | {first}/{len(group)} | {top3}/{len(group)} |")
        misses = [r for r in retrieval if not r.first]
        if misses:
            lines += ["", "Not first:"]
            lines += [f'- "{r.case.question}": expected {r.case.runbook}, got {", ".join(r.found[:3])}' for r in misses]
    return lines


def write_report(
    results: Sequence[CaseResult],
    retrieval: Sequence[RetrievalResult],
    directory: Path,
    *,
    model: str,
    gate: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Write <time>.json and <time>.md into `directory` (with the gate's verdict lines, if given). Returns both."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    data = {
        "model": model,
        "created_at": stamp,
        "gate": list(gate) if gate is not None else None,
        "investigations": [asdict(r) | {"passed": r.passed} for r in results],
        "retrieval": [
            {**asdict(r.case), "found": r.found, "first": r.first, "in_top_3": r.in_top_3} for r in retrieval
        ],
    }
    json_path, markdown_path = directory / f"{stamp}.json", directory / f"{stamp}.md"
    json_path.write_text(json.dumps(data, indent=2) + "\n")
    gate_lines = ["", "## Gate", "", *(f"- {line}" for line in gate)] if gate is not None else []
    markdown_path.write_text("\n".join([*summary_lines(results, retrieval), *gate_lines, "", f"Model: {model}"]) + "\n")
    return json_path, markdown_path
