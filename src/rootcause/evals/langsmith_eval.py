"""The golden set as a LangSmith dataset, and each eval run as a LangSmith experiment (compare runs side by side).

Needs a LangSmith key that can read and write (a Tracing Only key can't read datasets). The graders are the same
code checks as the local eval; LangSmith only stores and compares the results.
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langsmith import Client
from langsmith.evaluation import evaluate

from rootcause.agents.resilience import Resilience
from rootcause.evals.golden import GoldenAnswer, golden_scenarios, load_golden
from rootcause.evals.graders import GRADERS, Grade, Grader
from rootcause.evals.runner import CaseResult, investigate_for_eval, metric_names

DATASET = "rootcause-golden"


def sync_dataset(client: Client) -> None:
    """Create the dataset if needed, and make its examples match the golden answers (one per scenario)."""
    if not client.has_dataset(dataset_name=DATASET):
        client.create_dataset(DATASET, description="RootCause golden incidents and their expected answers.")
    existing = {(e.inputs or {}).get("scenario"): e for e in client.list_examples(dataset_name=DATASET)}
    for scenario in golden_scenarios():
        expected = load_golden(scenario).model_dump(mode="json")
        example = existing.get(scenario)
        if example is None:
            client.create_example(inputs={"scenario": scenario}, outputs=expected, dataset_name=DATASET)
        elif example.outputs != expected:
            client.update_example(example.id, outputs=expected)


def _evaluator(grader: Grader) -> Any:  # noqa: ANN401 - LangSmith reads the parameter names
    def evaluator(inputs: dict[str, Any], outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
        scenario = inputs["scenario"]
        if outputs.get("report") is None:
            return {
                "key": grader.__name__,
                "score": 0.0,
                "value": "fail",
                "comment": f"no report ({outputs.get('status')})",
            }
        result = grader(outputs, GoldenAnswer.model_validate(reference_outputs), metric_names(scenario))
        # pass / fail goes as its own value: a check can pass with a score below 1 (found in the first experiment:
        # evidence from 2 of 3 sources passes with 0.67, but was read back as a failure)
        verdict = "pass" if result.passed else "fail"
        return {"key": result.name, "score": result.score, "value": verdict, "comment": result.comment}

    evaluator.__name__ = grader.__name__
    return evaluator


def run_experiment(
    client: Client,
    model: BaseChatModel,
    embeddings: Embeddings,
    scenarios: Sequence[str],
    *,
    repeat: int,
    resilience: Resilience,
    model_name: str,
) -> tuple[str, list[CaseResult]]:
    """Investigate the scenarios against the dataset as a new experiment (LangSmith runs the investigations, so each
    result is linked to its trace). Returns the experiment's name and the results, as the local eval has them."""
    sync_dataset(client)
    examples = [e for e in client.list_examples(dataset_name=DATASET) if (e.inputs or {}).get("scenario") in scenarios]

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        return investigate_for_eval(model, embeddings, inputs["scenario"], resilience=resilience)

    results = evaluate(
        target,
        data=examples,
        evaluators=[_evaluator(g) for g in GRADERS],
        experiment_prefix="rootcause",
        metadata={"model": model_name},
        num_repetitions=repeat,
        max_concurrency=0,  # one at a time: the free tier allows 15 model requests a minute
        client=client,
    )
    return str(results.experiment_name), [_case(row, repetitions) for row, repetitions in _numbered(results)]


def _numbered(rows: Any) -> list[tuple[Any, int]]:  # noqa: ANN401 - LangSmith's result rows
    """Each row with its repetition number (counted per scenario, in order)."""
    seen: dict[str, int] = {}
    numbered = []
    for row in rows:
        scenario = (row["example"].inputs or {}).get("scenario", "")
        seen[scenario] = seen.get(scenario, 0) + 1
        numbered.append((row, seen[scenario]))
    return numbered


def _case(row: Any, repetition: int) -> CaseResult:  # noqa: ANN401 - a LangSmith result row
    run, example = row["run"], row["example"]
    grades = [
        Grade(r.key, r.value == "pass", float(r.score or 0), str(r.comment or ""))
        for r in row["evaluation_results"]["results"]
    ]
    order = [g.__name__ for g in GRADERS]
    grades.sort(key=lambda g: order.index(g.name) if g.name in order else len(order))
    seconds = (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else 0.0
    return CaseResult(
        (example.inputs or {}).get("scenario", ""), repetition, grades, round(seconds, 1), run.outputs or {}
    )
