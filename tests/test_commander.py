"""The Incident Commander as a LangGraph StateGraph: fixed stages, the model fills them in, code checks the report.

TeamChatModel (tests/fakes.py) plays the commander and every specialist, each from its own script, because the
evidence specialists run in parallel threads.
"""

import threading
from collections.abc import Sequence

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult

from fakes import (
    DEPLOY_REPORT,
    FAST_RETRIES,
    LOG_REPORT,
    METRICS_REPORT,
    PLAN,
    RUNBOOK_QUESTION,
    RUNBOOK_REPORT,
    VALID_REPORT,
    TeamChatModel,
    WordEmbeddings,
    assess_call,
    happy_team,
    plan_call,
    report_call,
    tool_call,
)
from rootcause.agents import (
    COMMANDER_PROMPT,
    RUNBOOK_EXPERT_PROMPT,
    Investigation,
    SpecialistRun,
    alert_to_message,
    investigate_incident,
)
from rootcause.agents.commander import (
    LAST_ROUND,
    MAX_FOLLOW_UP_ROUNDS,
    MAX_FOLLOW_UPS_PER_ROUND,
    PLAN_TASK,
    check_report,
)
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.report import IncidentReport, render_report
from rootcause.scenarios import load_scenario

SCENARIO = load_scenario("checkout_db_pool")
RUNBOOKS = EmbeddingRunbookSource(SCENARIO.runbooks, WordEmbeddings())
EXPECTED = IncidentReport.model_validate(VALID_REPORT)


def investigate(team: TeamChatModel, *, specialist_max_steps: int | None = None) -> Investigation:
    return investigate_incident(
        team,
        SCENARIO.alert,
        logs=SCENARIO.logs,
        metrics=SCENARIO.metrics,
        deploys=SCENARIO.deploys,
        runbooks=RUNBOOKS,
        specialist_max_steps=specialist_max_steps,
        resilience=FAST_RETRIES,
    )


def asked(result: Investigation) -> list[tuple[str, int, str]]:
    return [(r.specialist, r.round, r.question) for r in result.specialist_runs]


def task_of(messages: Sequence[BaseMessage]) -> str:
    """The commander's task: the end of its one user message."""
    return messages[1].text.split("# Your task\n", 1)[1]


# ---------- the stages ----------


def test_plan_then_three_specialists_then_assessment_runbooks_and_a_checked_report() -> None:
    team = happy_team()

    result = investigate(team)

    assert asked(result) == [
        ("ask_log_analyst", 1, PLAN["logs"]),
        ("ask_metrics_analyst", 1, PLAN["metrics"]),
        ("ask_deploy_historian", 1, PLAN["deploys"]),
        ("ask_runbook_expert", 2, RUNBOOK_QUESTION),  # always asked, with the commander's summary
    ]
    assert result.report == EXPECTED
    assert result.answer == render_report(EXPECTED)
    assert result.warnings == []
    assert result.decisions == [
        "Assessment after round 1: Logs, metrics and deploys agree: the pool filled right after the 14:55 deploy. "
        "No follow-ups.",
        "Report check (attempt 1): no problems.",
    ]
    assert len(team.received["commander"]) == 3  # plan, assess, report


def test_the_commander_gets_its_prompt_the_alert_and_a_task_per_stage() -> None:
    team = happy_team()

    investigate(team)

    plan, assess, report = team.received["commander"]
    assert plan[0].text == COMMANDER_PROMPT
    assert plan[1].text == (
        f"{alert_to_message(SCENARIO.alert)}\n\n# Specialist reports\n\nNo reports yet.\n\n# Your task\n{PLAN_TASK}"
    )
    assert task_of(assess).startswith("Compare the reports.")
    assert task_of(report).startswith("Write the incident report.")


def test_the_commander_sees_only_the_specialists_final_reports() -> None:
    team = happy_team(logs=[tool_call("summarize_logs", "s1", service="checkout-api"), AIMessage(LOG_REPORT)])

    investigate(team)

    assessment_input = team.received["commander"][1][1].text
    assert f"## Log Analyst (round 1), asked: {PLAN['logs']}\n{LOG_REPORT}" in assessment_input
    assert f"## Metrics Analyst (round 1), asked: {PLAN['metrics']}\n{METRICS_REPORT}" in assessment_input
    assert f"## Deploy Historian (round 1), asked: {PLAN['deploys']}\n{DEPLOY_REPORT}" in assessment_input
    assert "46 log line(s) in 7 groups" not in assessment_input  # the raw tool output stayed with the Log Analyst
    report_input = team.received["commander"][2][1].text
    assert f"## Runbook Expert (round 2), asked: {RUNBOOK_QUESTION}\n{RUNBOOK_REPORT}" in report_input


class ParallelCheckTeam(TeamChatModel):
    """The three evidence specialists must all be answering at the same time, or the barrier times out."""

    def __init__(self, **scripts: Sequence[AIMessage | Exception]) -> None:  # pydantic's mypy plugin needs it
        super().__init__(**scripts)

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        if messages[0].text not in (COMMANDER_PROMPT, RUNBOOK_EXPERT_PROMPT):
            BARRIER.wait(timeout=5)
        return super()._generate(messages)


BARRIER = threading.Barrier(3)


def test_the_three_evidence_specialists_run_in_parallel() -> None:
    team = ParallelCheckTeam(
        commander=[plan_call(), assess_call(), report_call()],
        logs=[AIMessage(LOG_REPORT)],
        metrics=[AIMessage(METRICS_REPORT)],
        deploys=[AIMessage(DEPLOY_REPORT)],
        runbooks=[AIMessage(RUNBOOK_REPORT)],
    )

    result = investigate(team)

    assert not BARRIER.broken  # all three were waiting at the barrier at once; one after another would time out
    assert result.report == EXPECTED


# ---------- follow-up rounds ----------


def test_follow_up_questions_go_to_the_named_specialists_in_a_new_round() -> None:
    follow_up = "Did db_pool_waiting rise before or after 14:56?"
    team = happy_team(
        commander=[
            plan_call(),
            assess_call("a1", follow_ups=[("metrics", follow_up)]),
            assess_call("a2"),
            report_call(),
        ],
        metrics=[
            AIMessage(METRICS_REPORT),
            AIMessage("Summary: db_pool_waiting rose at 14:57, after the pool filled."),
        ],
    )

    result = investigate(team)

    assert asked(result)[3:] == [
        ("ask_metrics_analyst", 2, follow_up),
        ("ask_runbook_expert", 3, RUNBOOK_QUESTION),
    ]
    assert result.decisions[0].endswith(f"Follow-ups: Metrics Analyst: {follow_up}")
    assert result.report == EXPECTED


def test_follow_ups_are_limited_per_round_and_in_number_of_rounds() -> None:
    too_many = [("logs", f"Follow-up question {i}?") for i in range(MAX_FOLLOW_UPS_PER_ROUND + 1)]
    team = happy_team(
        commander=[plan_call(), *[assess_call(f"a{i}", follow_ups=too_many) for i in range(3)], report_call()],
        logs=[AIMessage(f"Summary: log answer number {i}, nothing new.") for i in range(10)],
    )

    result = investigate(team)

    rounds = [r.round for r in result.specialist_runs if r.specialist == "ask_log_analyst"]
    assert rounds == [1, 2, 2, 2, 3, 3, 3]  # 3 follow-ups per round (the 4th dropped), 2 follow-up rounds
    assert result.specialist_runs[-1].specialist == "ask_runbook_expert"
    assessments = team.received["commander"][1 : 2 + MAX_FOLLOW_UP_ROUNDS]
    assert [task_of(m).endswith(LAST_ROUND) for m in assessments] == [False, False, True]
    assert result.report == EXPECTED


# ---------- specialists that fail ----------


def test_failed_unfinished_and_useless_specialists_are_shown_to_the_commander_as_such() -> None:
    logs_only = report_call(evidence=[VALID_REPORT["evidence"][0]])  # type: ignore[index]
    team = happy_team(
        commander=[plan_call(), assess_call(), logs_only, logs_only],  # the check sends it back once
        logs=[AIMessage(LOG_REPORT)],
        metrics=[tool_call("list_metrics", f"s{i}", service="checkout-api") for i in range(10)],  # never finishes
        deploys=[AIMessage("_")],  # the step-05 failure: no usable answer
        runbooks=[ModelRateLimitError("429 (fake)")] * 3,  # fails after its retries
    )

    result = investigate(team, specialist_max_steps=3)

    seen = team.received["commander"][2][1].text  # what the report stage was shown
    assert "The Metrics Analyst did not finish within its step limit." in seen
    assert "The Deploy Historian returned no usable answer (got '_')." in seen
    assert "The Runbook Expert failed (ModelRateLimitError: 429 (fake))." in seen
    assert [(r.specialist, r.error) for r in result.specialist_runs] == [
        ("ask_log_analyst", None),
        ("ask_metrics_analyst", "step limit reached"),
        ("ask_deploy_historian", None),
        ("ask_runbook_expert", "ModelRateLimitError: 429 (fake)"),
    ]
    assert result.report is not None  # the investigation still finished
    assert result.warnings == [  # it kept the runbooks from VALID_REPORT, but the Runbook Expert gave no answer
        "Runbook 'db-connection-pool-exhaustion' was not cited by the Runbook Expert. List only runbooks it cited.",
        "Runbook 'rollback-a-deploy' was not cited by the Runbook Expert. List only runbooks it cited.",
    ]


# ---------- the report check ----------


def run(specialist: str, answer: str | None, round_number: int = 1) -> SpecialistRun:
    investigation = Investigation(answer=answer, messages=[]) if answer is not None else None
    return SpecialistRun(specialist, "question?", investigation, error=None if answer else "failed", round=round_number)


ALL_ANSWERED = [
    run("ask_log_analyst", LOG_REPORT),
    run("ask_metrics_analyst", METRICS_REPORT),
    run("ask_deploy_historian", DEPLOY_REPORT),
    run("ask_runbook_expert", RUNBOOK_REPORT, 2),
]


def test_a_report_based_on_specialists_that_answered_has_no_problems() -> None:
    assert check_report(EXPECTED, ALL_ANSWERED, RUNBOOKS) == []


def test_evidence_from_a_specialist_that_gave_no_answer_is_a_problem() -> None:
    runs = [
        run("ask_log_analyst", LOG_REPORT),
        run("ask_metrics_analyst", None),
        run("ask_deploy_historian", "_"),
        run("ask_runbook_expert", RUNBOOK_REPORT, 2),
    ]

    problems = check_report(EXPECTED, runs, RUNBOOKS)

    assert problems == [
        "Evidence '[metrics] 14:56 db_pool_in_use 7 → 20 connections' is labelled metrics, but the Metrics Analyst "
        "gave no answer. Remove it, or label it with the specialist it came from.",
        "Evidence '[deploys] 14:55 d-1042 raised worker concurrency from 8 to 32' is labelled deploys, but the "
        "Deploy Historian gave no answer. Remove it, or label it with the specialist it came from.",
    ]


def test_runbooks_must_exist_and_be_cited_by_the_runbook_expert() -> None:
    report = IncidentReport.model_validate({**VALID_REPORT, "runbooks": ["rollback-a-deploy", "disk-full", "nope"]})

    problems = check_report(report, ALL_ANSWERED, RUNBOOKS)

    assert len(problems) == 2
    assert problems[0] == "Runbook 'disk-full' was not cited by the Runbook Expert. List only runbooks it cited."
    assert problems[1].startswith("Runbook 'nope' does not exist (unknown runbook 'nope'; known runbooks: ")


def test_a_report_with_problems_goes_back_once_with_the_problems() -> None:
    team = happy_team(
        commander=[plan_call(), assess_call(), report_call("r1", runbooks=["disk-full"]), report_call("r2")]
    )

    result = investigate(team)

    assert task_of(team.received["commander"][3]).endswith(
        "Your previous report had these problems. Fix them:\n"
        "- Runbook 'disk-full' was not cited by the Runbook Expert. List only runbooks it cited."
    )
    assert result.report == EXPECTED
    assert result.warnings == []
    assert result.decisions[-2:] == [
        "Report check (attempt 1): Runbook 'disk-full' was not cited by the Runbook Expert. "
        "List only runbooks it cited.",
        "Report check (attempt 2): no problems.",
    ]


def test_problems_left_after_the_last_attempt_are_kept_as_warnings() -> None:
    bad = report_call(runbooks=["disk-full"])
    team = happy_team(commander=[plan_call(), assess_call(), bad, bad])

    result = investigate(team)

    assert result.report is not None
    assert result.report.runbooks == ["disk-full"]
    assert result.warnings == ["Runbook 'disk-full' was not cited by the Runbook Expert. List only runbooks it cited."]


# ---------- answers that don't fit the schema ----------


def test_an_answer_that_does_not_fit_is_sent_back_once_with_the_reason() -> None:
    team = happy_team(commander=[plan_call("p1", logs="why"), plan_call("p2"), assess_call(), report_call()])

    result = investigate(team)

    retry = team.received["commander"][1][-1].text  # "why" is shorter than the 5 characters a question needs
    assert retry.startswith("That answer was invalid (")
    assert "String should have at least 5 characters" in retry
    assert retry.endswith("Answer again, as a EvidencePlan.")
    assert result.report == EXPECTED


def test_a_plan_that_never_fits_fails_the_investigation() -> None:
    team = happy_team(commander=[AIMessage("I will ask everyone."), AIMessage("Still no plan.")])

    result = investigate(team)

    assert team.received["commander"][1][-1].text == (
        "That answer was invalid (the answer was not a EvidencePlan). Answer again, as a EvidencePlan."
    )
    assert result.report is None
    assert result.error == "InvalidAnswerError: the Incident Commander gave no valid EvidencePlan in 2 tries"
    assert result.specialist_runs == []


def test_a_report_that_never_fits_ends_with_no_report_and_keeps_the_runs() -> None:
    team = happy_team(commander=[plan_call(), assess_call(), AIMessage("The deploy did it."), AIMessage("Really.")])

    result = investigate(team)

    assert result.report is None
    assert result.error is None
    assert result.answer == "No report: the Incident Commander gave no valid IncidentReport in 2 tries."
    assert len(result.specialist_runs) == 4


@pytest.mark.parametrize("max_steps", [None, 3])
def test_specialist_step_limits_can_be_set(max_steps: int | None) -> None:
    result = investigate(happy_team(), specialist_max_steps=max_steps)
    assert result.report == EXPECTED
