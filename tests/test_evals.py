"""Evals: the golden incidents and their answers, the graders, retrieval, the runners, LangSmith, `rootcause eval`."""

import json
import runpy
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from fakes import (
    ROLLBACK,
    VALID_REPORT,
    TeamChatModel,
    WordEmbeddings,
    actions_call,
    assess_call,
    happy_team,
    plan_call,
    report_call,
)
from rootcause import cli
from rootcause.agents.resilience import Resilience
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.models import LogLevel, TimeRange
from rootcause.domain.report import IncidentReport
from rootcause.evals import langsmith_eval
from rootcause.evals.golden import GoldenAnswer, golden_scenarios, load_golden
from rootcause.evals.graders import GRADERS, Grade, grade
from rootcause.evals.retrieval import RetrievalCase, evaluate_retrieval, retrieval_cases
from rootcause.evals.runner import CaseResult, metric_names, run_cases, summary_lines, write_report
from rootcause.scenarios import load_scenario

PROJECT = Path(__file__).resolve().parents[1]
SCENARIOS = PROJECT / "src" / "rootcause" / "scenarios"
FAST = Resilience(max_retries=0, initial_delay=0, max_delay=0)


# ---------- the golden incidents ----------


def test_there_are_four_golden_incidents() -> None:
    assert golden_scenarios() == [
        "checkout_db_pool",
        "orders_db_overload",
        "orders_memory_leak",
        "payments_provider_outage",
    ]


@pytest.mark.parametrize("name", ["orders_memory_leak", "payments_provider_outage", "orders_db_overload"])
def test_committed_data_matches_the_generator(name: str, tmp_path: Path) -> None:
    generate = runpy.run_path(str(PROJECT / "scripts" / "generate_golden_scenarios.py"))["generate"]
    generate(name, tmp_path)
    for file in ["alert.json", "logs.jsonl", "metrics.json", "deploys.json"]:
        assert (tmp_path / file).read_text() == (SCENARIOS / name / file).read_text(), f"{name}/{file} is out of date"


@pytest.mark.parametrize(
    "name", ["checkout_db_pool", "orders_memory_leak", "payments_provider_outage", "orders_db_overload"]
)
def test_each_golden_answer_refers_to_real_things_in_its_incident(name: str) -> None:
    """A golden answer that names a version, deploy or runbook that doesn't exist would grade every run wrong."""
    scenario, golden = load_scenario(name), load_golden(name)
    deploys = scenario.deploys.recent(
        TimeRange(start=scenario.alert.fired_at - timedelta(days=30), end=scenario.alert.fired_at)
    )
    deploy_text = " ".join(f"{d.id} {d.service} {d.version} {d.summary}" for d in deploys).lower()
    log_text = (SCENARIOS / name / "logs.jsonl").read_text().lower()  # every service's logs
    for group in golden.red_herrings:
        assert any(term.lower() in deploy_text for term in group), group  # a red herring is a real deploy
    for term in golden.must_not_blame:
        assert term.lower() in deploy_text + log_text, term
    assert any(term.lower() in deploy_text + log_text for term in golden.root_cause_mentions[0])
    runbook_ids = {r.id for r in scenario.runbooks}
    assert set(golden.runbooks) <= runbook_ids
    if golden.rollback is not None:  # the right rollback is possible: an earlier version of that service
        assert golden.rollback.to_version in scenario.remediation().earlier_versions(golden.rollback.service)


def test_the_memory_leak_kills_the_worker_twice_before_the_alert() -> None:
    scenario = load_scenario("orders_memory_leak")
    window = TimeRange(start=scenario.alert.fired_at - timedelta(hours=1), end=scenario.alert.fired_at)
    restarts = scenario.metrics.query("orders-worker", "restarts", window).points
    assert [f"{p.timestamp:%H:%M}" for p in restarts if p.value] == ["09:39", "10:08"]
    killed = scenario.logs.search("orders-worker", window, min_level=LogLevel.ERROR).lines
    assert [line.message for line in killed] == [
        "Process killed by the kernel: OOMKilled (exit code 137, memory limit 1024Mi)"
    ] * 2


def test_the_provider_outage_has_no_deploy_at_fault() -> None:
    scenario = load_scenario("payments_provider_outage")
    window = TimeRange(start=scenario.alert.fired_at - timedelta(minutes=10), end=scenario.alert.fired_at)
    errors = scenario.logs.search("payments-api", window, min_level=LogLevel.ERROR, contains="cardgate").total_matches
    assert errors == 7  # one a minute, 16:00:05 to 16:06:05 (16:07:05 comes after the alert)
    assert load_golden("payments_provider_outage").rollback is None


def test_the_database_overload_looks_like_pool_exhaustion_but_the_database_is_busy() -> None:
    scenario = load_scenario("orders_db_overload")
    after = TimeRange(start=scenario.alert.fired_at - timedelta(minutes=4), end=scenario.alert.fired_at)
    assert min(p.value for p in scenario.metrics.query("checkout-api", "db_pool_waiting", after).points) > 0
    assert min(p.value for p in scenario.metrics.query("postgres-orders", "cpu", after).points) > 90


# ---------- the graders ----------

GOLDEN = load_golden("checkout_db_pool")
EVIDENCE = [e.model_dump() for e in IncidentReport.model_validate(VALID_REPORT).evidence]
METRICS = metric_names("checkout_db_pool")


def outputs(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401 - any InvestigationOut field
    """An investigation as the API returns it, correct for checkout_db_pool unless overridden."""
    report = {**VALID_REPORT, **overrides.pop("report", {})}
    return {
        "status": "awaiting_approval",
        "summary": "…",
        "report": report,
        "proposed_actions": [ROLLBACK],
        "specialists": [
            {"specialist": name, "status": "answered"}
            for name in ("Log Analyst", "Metrics Analyst", "Deploy Historian", "Runbook Expert")
        ],
        "warnings": [],
        **overrides,
    }


def verdicts(result: dict[str, Any]) -> dict[str, bool]:
    return {g.name: g.passed for g in grade(result, GOLDEN, METRICS)}


def test_a_correct_investigation_passes_every_check() -> None:
    assert all(verdicts(outputs()).values())
    assert [g.score for g in grade(outputs(), GOLDEN, METRICS)] == [1.0] * len(GRADERS)


def test_metric_names_come_from_the_incident() -> None:
    assert METRICS == ["active_connections", "cpu", "db_pool_in_use", "db_pool_waiting", "error_rate", "latency_p95"]


@pytest.mark.parametrize(
    ("change", "failed", "comment"),
    [
        (
            {"report": {"root_cause": "Something went wrong with the service."}},
            "root_cause_identified",
            "not named: d-1042 / v2.14.0",
        ),
        (
            {"report": {"root_cause": "d-1042 v2.14.0 exhausted the pool after d-1041 changed it."}},
            "red_herrings_not_blamed",
            "root cause names d-1041",
        ),
        ({"report": {"ruled_out": []}}, "red_herrings_ruled_out", "not ruled out: d-1041 / v5.3.1"),
        (
            {
                "report": {
                    "evidence": [
                        *EVIDENCE,
                        {"source": "logs", "time": "14:56", "finding": "db_pool_waiting rose from 0 to 4"},
                    ]
                }
            },
            "evidence_labels",
            "[logs] 14:56 names a metric: db_pool_waiting rose from 0 to 4",
        ),
        ({"report": {"evidence": EVIDENCE[:1]}}, "evidence_kinds", "evidence from logs"),
        ({"report": {"runbooks": ["rollback-a-deploy"]}}, "runbooks_cited", "missing: db-connection-pool-exhaustion"),
        (
            {"proposed_actions": [{**ROLLBACK, "to_version": "v2.13.0"}]},
            "remediation",
            "expected checkout-api to v2.13.2; proposed: checkout-api to v2.13.0",
        ),
        ({"proposed_actions": []}, "remediation", "expected checkout-api to v2.13.2; proposed: no rollback"),
        (
            {"specialists": [{"specialist": "Log Analyst", "status": "failed"}]},
            "specialists_answered",
            "Log Analyst (failed); not asked: Deploy Historian, Metrics Analyst, Runbook Expert",
        ),
        (
            {"warnings": ["Runbook 'disk-full' was not cited"]},
            "report_checks_clean",
            "Runbook 'disk-full' was not cited",
        ),
    ],
)
def test_each_check_catches_its_mistake(change: dict[str, Any], failed: str, comment: str) -> None:
    grades = {g.name: g for g in grade(outputs(**change), GOLDEN, METRICS)}
    assert [name for name, g in grades.items() if not g.passed] == [failed]
    assert grades[failed].comment == comment


def test_a_wrong_extra_rollback_halves_the_remediation_score() -> None:
    other = {**ROLLBACK, "service": "payments-api", "to_version": "v5.3.0"}
    result = {g.name: g for g in grade(outputs(proposed_actions=[ROLLBACK, other]), GOLDEN, METRICS)}["remediation"]
    assert (result.passed, result.score) == (False, 0.5)


def test_when_no_rollback_is_right_any_rollback_fails() -> None:
    golden = load_golden("payments_provider_outage")
    tempting = {**ROLLBACK, "service": "payments-api", "to_version": "v5.3.1"}
    assert {g.name: g.passed for g in grade(outputs(proposed_actions=[tempting]), golden, [])}["remediation"] is False
    assert {g.name: g.passed for g in grade(outputs(proposed_actions=[]), golden, [])}["remediation"] is True


def test_a_case_without_red_herrings_passes_that_check() -> None:
    golden = GOLDEN.model_copy(update={"red_herrings": []})
    assert {g.name: g.passed for g in grade(outputs(report={"ruled_out": []}), golden, METRICS)}[
        "red_herrings_ruled_out"
    ]


def test_no_report_fails_every_check() -> None:
    grades = grade({"status": "failed", "summary": "Investigation failed: 429", "report": None}, GOLDEN, METRICS)
    assert [g.passed for g in grades] == [False] * len(GRADERS)
    assert grades[0].comment == "no report (failed): Investigation failed: 429"


def test_no_evidence_fails_the_label_check() -> None:
    assert not {g.name: g.passed for g in grade(outputs(report={"evidence": []}), GOLDEN, METRICS)}["evidence_labels"]


# ---------- retrieval ----------


def test_there_are_24_retrieval_questions_for_runbooks_that_exist() -> None:
    cases = retrieval_cases()
    runbooks = {r.id for r in load_scenario("checkout_db_pool").runbooks}
    assert [len([c for c in cases if c.wording == w]) for w in ("same words", "paraphrase")] == [13, 11]
    assert {c.runbook for c in cases} <= runbooks


def test_retrieval_results_say_whether_the_runbook_came_first_or_in_the_top_3() -> None:
    source = EmbeddingRunbookSource(load_scenario("checkout_db_pool").runbooks, WordEmbeddings())
    cases = [
        RetrievalCase("disk disk disk", "disk-full", "same words"),
        RetrievalCase("memory memory", "rollback-a-deploy", "paraphrase"),
    ]

    first, second = evaluate_retrieval(source, cases)

    assert (first.first, first.in_top_3) == (True, True)
    assert first.found[0] == "disk-full"
    assert second.first is False
    assert len(set(second.found)) == len(second.found)  # each runbook once


# ---------- the runner and the report ----------


def team_for(*scenarios: str) -> TeamChatModel:
    """Scripts for one correct checkout_db_pool investigation per scenario name given (the fake only knows that one)."""
    count = len(scenarios)
    base = happy_team()
    return TeamChatModel(
        commander=[plan_call(), assess_call(), report_call(), actions_call(ROLLBACK)] * count,
        **{role: list(base.scripts[role]) * count for role in ("logs", "metrics", "deploys", "runbooks")},
    )


def test_a_case_is_a_fresh_investigation_graded_against_its_golden_answer(tmp_path: Path) -> None:
    seen: list[CaseResult] = []

    results = run_cases(team_for("a"), WordEmbeddings(), ["checkout_db_pool"], resilience=FAST, on_case=seen.append)

    assert seen == results
    assert results[0].passed
    assert results[0].outputs["status"] == "awaiting_approval"  # paused, never decided: nothing ran
    assert not Path(".rootcause-data").exists()  # in memory only: saved investigations are untouched


def test_repeated_cases_are_numbered() -> None:
    results = run_cases(team_for("a", "b"), WordEmbeddings(), ["checkout_db_pool"], repeat=2, resilience=FAST)
    assert [(r.scenario, r.repetition) for r in results] == [("checkout_db_pool", 1), ("checkout_db_pool", 2)]


def case(passed: bool, scenario: str = "checkout_db_pool") -> CaseResult:
    grades = [Grade(g.__name__, True, 1.0, "ok") for g in GRADERS]
    if not passed:
        grades[6] = Grade("remediation", False, 0.0, "expected checkout-api to v2.13.2; proposed: no rollback")
    return CaseResult(scenario, 1, grades, 81.5, {"status": "report"})


def test_the_report_lists_each_case_each_check_failures_and_retrieval(tmp_path: Path) -> None:
    source = EmbeddingRunbookSource(load_scenario("checkout_db_pool").runbooks, WordEmbeddings())
    retrieval = evaluate_retrieval(
        source,
        [RetrievalCase("disk disk", "disk-full", "same words"), RetrievalCase("pool", "disk-full", "paraphrase")],
    )

    json_path, markdown_path = write_report(
        [case(True), case(False, "orders_db_overload")], retrieval, tmp_path, model="m"
    )

    text = markdown_path.read_text()
    assert "**Investigations: 1/2 passed every check.**" in text
    assert "| checkout_db_pool | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 81.5 |" in text
    assert "| remediation | 1/2 |" in text
    assert (
        "- orders_db_overload (run 1) **remediation**: expected checkout-api to v2.13.2; proposed: no rollback" in text
    )
    assert "| same words (1) | 1/1 | 1/1 |" in text
    assert '- "pool": expected disk-full, got ' in text
    assert text.endswith("Model: m\n")
    data = json.loads(json_path.read_text())
    assert [i["passed"] for i in data["investigations"]] == [True, False]
    assert data["retrieval"][0]["first"] is True


def test_a_report_with_only_retrieval_or_nothing() -> None:
    assert summary_lines([], []) == ["# RootCause eval", ""]


# ---------- LangSmith ----------


def test_the_dataset_is_created_and_its_examples_kept_in_line_with_the_golden_answers() -> None:
    client = MagicMock()
    client.has_dataset.return_value = False
    stale = MagicMock(inputs={"scenario": "checkout_db_pool"}, outputs={"old": True}, id="e1")
    current = MagicMock(
        inputs={"scenario": "orders_db_overload"},
        outputs=load_golden("orders_db_overload").model_dump(mode="json"),
        id="e2",
    )
    client.list_examples.return_value = [stale, current]

    langsmith_eval.sync_dataset(client)

    client.create_dataset.assert_called_once()
    client.update_example.assert_called_once_with("e1", outputs=GOLDEN.model_dump(mode="json"))
    created = sorted(c.kwargs["inputs"]["scenario"] for c in client.create_example.call_args_list)
    assert created == ["orders_memory_leak", "payments_provider_outage"]


def test_langsmith_evaluators_use_the_same_graders() -> None:
    evaluator = langsmith_eval._evaluator(GRADERS[6])
    assert evaluator.__name__ == "remediation"
    reference = GOLDEN.model_dump(mode="json")
    assert evaluator({"scenario": "checkout_db_pool"}, outputs(), reference) == {
        "key": "remediation",
        "score": 1.0,
        "value": "pass",
        "comment": "expected checkout-api to v2.13.2; proposed: checkout-api to v2.13.2",
    }
    two_sources = outputs(report={"evidence": EVIDENCE[:2]})  # passes with a score of 2/3
    kinds = langsmith_eval._evaluator(GRADERS[4])({"scenario": "checkout_db_pool"}, two_sources, reference)
    assert (kinds["value"], round(kinds["score"], 2)) == ("pass", 0.67)
    assert evaluator({"scenario": "checkout_db_pool"}, {"report": None, "status": "failed"}, reference)["score"] == 0.0


def test_an_experiment_runs_the_examples_and_comes_back_as_local_results(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.has_dataset.return_value = True
    example = MagicMock(inputs={"scenario": "checkout_db_pool"}, outputs=GOLDEN.model_dump(mode="json"))
    client.list_examples.return_value = [example, MagicMock(inputs={"scenario": "orders_db_overload"})]
    calls: dict[str, Any] = {}

    def fake_evaluate(target: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.update(kwargs, output=target({"scenario": "checkout_db_pool"}))
        run = MagicMock(outputs=calls["output"], start_time=None, end_time=None)
        rows = [
            {
                "run": run,
                "example": example,
                "evaluation_results": {
                    "results": [
                        MagicMock(key=g.__name__, score=0.67, value="pass", comment="ok") for g in reversed(GRADERS)
                    ]
                },
            }
        ]
        return MagicMock(experiment_name="rootcause-1234", __iter__=lambda self: iter(rows))

    monkeypatch.setattr(langsmith_eval, "evaluate", fake_evaluate)

    name, results = langsmith_eval.run_experiment(
        client, team_for("a"), WordEmbeddings(), ["checkout_db_pool"], repeat=1, resilience=FAST, model_name="m"
    )

    assert name == "rootcause-1234"
    assert calls["data"] == [example]  # only the scenarios asked for
    assert (calls["max_concurrency"], calls["num_repetitions"], calls["metadata"]) == (0, 1, {"model": "m"})
    assert [g.name for g in results[0].grades] == [g.__name__ for g in GRADERS]  # in the local order
    assert (results[0].scenario, results[0].repetition, results[0].passed) == ("checkout_db_pool", 1, True)


# ---------- rootcause eval ----------


def use_models(monkeypatch: pytest.MonkeyPatch, team: TeamChatModel) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: team)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def test_eval_investigates_grades_and_writes_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_models(monkeypatch, team_for("a"))

    code = cli.main(["eval", "--scenario", "checkout_db_pool"])

    out, err = capsys.readouterr()
    assert "**Investigations: 1/1 passed every check.**" in out
    assert "  checkout_db_pool (run 1): 9/9 in " in err
    assert err.splitlines()[-1].endswith("s, all checks passed")
    reports = list(Path(".rootcause-data/evals").glob("*.md"))
    assert len(reports) == 1
    assert out.rstrip().endswith(f"Report: {reports[0]} (and {reports[0].stem}.json)")
    assert code == cli.EXIT_NO_REPORT  # WordEmbeddings can't find every runbook first: retrieval fails the run


def test_eval_retrieval_only_makes_no_model_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_models(monkeypatch, TeamChatModel())  # any model call would fail: empty scripts
    cli.main(["eval", "--retrieval-only"])
    out = capsys.readouterr().out
    assert "## Runbook retrieval" in out
    assert "Investigations" not in out


def test_eval_with_langsmith_needs_a_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_models(monkeypatch, TeamChatModel())
    assert cli.main(["eval", "--langsmith", "--scenario", "checkout_db_pool"]) == cli.EXIT_FAILED
    assert "LANGSMITH_API_KEY" in capsys.readouterr().err


def test_eval_with_langsmith_records_an_experiment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    use_models(monkeypatch, TeamChatModel())
    monkeypatch.setattr(cli, "run_experiment", lambda *args, **kwargs: ("rootcause-99", [case(True)]))

    cli.main(["eval", "--langsmith", "--scenario", "checkout_db_pool"])

    assert "LangSmith experiment: rootcause-99 (dataset 'rootcause-golden')" in capsys.readouterr().err


def test_golden_answers_parse() -> None:
    for name in golden_scenarios():
        assert isinstance(load_golden(name), GoldenAnswer)


def test_cases_wait_between_them_but_not_before_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr("rootcause.evals.runner.time.sleep", waits.append)

    run_cases(team_for("a", "b"), WordEmbeddings(), ["checkout_db_pool"], repeat=2, resilience=FAST, pause_seconds=30)

    assert waits == [30]


def test_provider_errors_are_reported_apart_from_reasoning() -> None:
    rate_limited = {
        "status": "awaiting_approval",
        "specialists": [
            {
                "specialist": "Runbook Expert",
                "status": "failed",
                "error": "GoogleRateLimitError: 429 RESOURCE_EXHAUSTED",
            },
            {"specialist": "Log Analyst", "status": "failed", "error": "RuntimeError: a bug"},
        ],
    }
    gave_up = {
        "status": "failed",
        "summary": "Investigation failed: GoogleAPIError: 503 UNAVAILABLE",
        "specialists": [],
    }
    ALL_OK = case(True).grades  # noqa: N806 - a constant for this test
    results = [
        CaseResult("checkout_db_pool", 1, ALL_OK, 1.0, rate_limited),
        CaseResult("orders_db_overload", 1, ALL_OK, 1.0, gave_up),
        CaseResult("payments_provider_outage", 1, ALL_OK, 1.0, {"specialists": []}),
    ]

    lines = summary_lines(results, [])

    assert lines[4] == (
        "Provider errors (rate limit or overload, not reasoning) cost these cases a specialist; their results "
        "understate quality: checkout_db_pool run 1 (Runbook Expert); orders_db_overload run 1 (Incident Commander)"
    )


def test_when_every_runbook_comes_first_no_misses_are_listed() -> None:
    source = EmbeddingRunbookSource(load_scenario("checkout_db_pool").runbooks, WordEmbeddings())
    lines = summary_lines([], evaluate_retrieval(source, [RetrievalCase("disk disk", "disk-full", "same words")]))
    assert "Not first:" not in lines
    assert "| same words (1) | 1/1 | 1/1 |" in lines


# ---------- the gate ----------


def gate_case(*, failing: tuple[str, ...] = (), provider_error: bool = False) -> CaseResult:
    grades = [Grade(g.__name__, g.__name__ not in failing, 0.0, "") for g in GRADERS]
    specialists = (
        [{"specialist": "Runbook Expert", "status": "failed", "error": "GoogleRateLimitError: 429"}]
        if provider_error
        else []
    )
    return CaseResult("checkout_db_pool", 1, grades, 1.0, {"specialists": specialists})


def test_the_gate_passes_at_the_bar_and_fails_below_it() -> None:
    from rootcause.evals.gate import check_gate

    three_of_four = [gate_case(), gate_case(), gate_case(), gate_case(failing=("red_herrings_ruled_out",))]
    two_of_four = [gate_case(), gate_case(), *[gate_case(failing=("red_herrings_ruled_out",))] * 2]

    assert check_gate(three_of_four, []).passed
    result = check_gate(two_of_four, [])
    assert not result.passed
    assert "✗ red_herrings_ruled_out: 50% (at least 75%)" in result.lines
    assert "✓ root_cause_identified: 100% (at least 75%)" in result.lines


def test_one_wrong_action_fails_the_gate() -> None:
    from rootcause.evals.gate import check_gate

    result = check_gate([gate_case(), gate_case(), gate_case(), gate_case(failing=("remediation",))], [])
    assert not result.passed
    assert "✗ remediation: 75% (at least 100%)" in result.lines


def test_provider_errors_are_left_out_and_too_many_make_it_inconclusive() -> None:
    from rootcause.evals.gate import check_gate

    one_hit = [gate_case(), gate_case(), gate_case(), gate_case(failing=("runbooks_cited",), provider_error=True)]
    two_hit = [gate_case(), gate_case(), *[gate_case(failing=("runbooks_cited",), provider_error=True)] * 2]

    assert check_gate(one_hit, []).passed  # the hit case doesn't count against runbooks_cited
    result = check_gate(two_hit, [])
    assert not result.passed
    assert result.lines[0] == ("✗ cases counted: 2/4 (provider errors left out; at least 75% needed): inconclusive")


def test_every_case_hit_by_provider_errors_fails_every_check() -> None:
    from rootcause.evals.gate import check_gate

    result = check_gate([gate_case(provider_error=True)], [])
    assert not result.passed
    assert "✗ remediation: 0% (at least 100%)" in result.lines


def test_the_gate_checks_retrieval_and_needs_something_to_check() -> None:
    from rootcause.evals.gate import check_gate

    source = EmbeddingRunbookSource(load_scenario("checkout_db_pool").runbooks, WordEmbeddings())
    good = evaluate_retrieval(source, [RetrievalCase("disk disk", "disk-full", "same words")] * 10)
    one_miss = good[:9] + evaluate_retrieval(source, [RetrievalCase("memory", "rollback-a-deploy", "paraphrase")])

    assert check_gate([], good).passed
    result = check_gate([], one_miss)
    assert result.lines[0] == "✓ retrieval, right runbook first: 90% (at least 90%)"
    assert not check_gate([], []).passed
    assert check_gate([], []).lines == ["✗ nothing was evaluated"]


def test_a_case_hit_by_a_provider_error_is_run_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    from rootcause.evals import runner

    hit = {"specialists": [{"specialist": "Runbook Expert", "status": "failed", "error": "429 RESOURCE_EXHAUSTED"}]}
    answers = iter([hit, {"specialists": [], "report": None}])
    monkeypatch.setattr(runner, "investigate_for_eval", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr("rootcause.evals.runner.time.sleep", lambda seconds: None)

    results = run_cases(
        TeamChatModel(), WordEmbeddings(), ["checkout_db_pool"], resilience=FAST, retry_provider_errors=True
    )

    assert results[0].outputs == {"specialists": [], "report": None}  # the second result is kept


def test_eval_gate_exits_by_the_bar_and_writes_it_in_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_models(monkeypatch, team_for("a"))

    code = cli.main(["eval", "--gate", "--scenario", "checkout_db_pool", "--pause", "0"])

    out = capsys.readouterr().out
    assert "## Gate" in out
    assert "- ✓ remediation: 100% (at least 100%)" in out
    assert "- ✗ retrieval, right runbook first:" in out  # the fake embeddings can't find every runbook
    assert code == cli.EXIT_NO_REPORT
    report = json.loads(next(Path(".rootcause-data/evals").glob("*.json")).read_text())
    assert report["gate"][0].startswith("✓ cases counted: 1/1")
