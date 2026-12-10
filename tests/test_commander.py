"""The Incident Commander (supervisor) with the specialists as its tools, finishing with an IncidentReport.

Two scripted fake models: one plays the commander, one plays the specialists (in the order they are asked).
Specialists are asked in separate commander turns, which run one after another, so the script order is fixed.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fakes import FAST_RETRIES, VALID_REPORT, ScriptedChatModel, WordEmbeddings, report_call, tool_call
from rootcause.agents import COMMANDER_PROMPT, Investigation, alert_to_message, investigate_incident
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.report import IncidentReport, render_report
from rootcause.scenarios import Scenario, load_scenario

LOG_REPORT = "Summary: v2.14.0 started with workers=32 and db_pool_size=20 at 14:55; pool saturated at 14:56."
DEPLOY_REPORT = "Summary: d-1042 at 14:55 raised checkout-api worker concurrency from 8 to 32."
EXPECTED = IncidentReport.model_validate(VALID_REPORT)


def run(
    scenario: Scenario,
    commander: BaseChatModel,
    specialists: BaseChatModel,
    *,
    max_steps: int = 30,
    specialist_max_steps: int | None = None,
) -> Investigation:
    return investigate_incident(
        commander,
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        runbooks=EmbeddingRunbookSource(scenario.runbooks, WordEmbeddings()),
        specialist_model=specialists,
        max_steps=max_steps,
        specialist_max_steps=specialist_max_steps,
        resilience=FAST_RETRIES,
    )


def ask(specialist: str, call_id: str, question: str) -> AIMessage:
    return tool_call(f"ask_{specialist}", call_id, question=question)


def test_commander_has_the_specialists_and_the_report_as_tools_and_its_own_prompt() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([report_call()])

    result = run(scenario, commander, ScriptedChatModel([]))

    assert commander.bound_tools == [
        "ask_log_analyst",
        "ask_metrics_analyst",
        "ask_deploy_historian",
        "ask_runbook_expert",
        "IncidentReport",
    ]
    system, alert = commander.received[0][:2]
    assert isinstance(system, SystemMessage)
    assert system.text == COMMANDER_PROMPT
    assert alert.text == alert_to_message(scenario.alert)
    assert result.report == EXPECTED
    assert result.answer == render_report(EXPECTED)
    assert result.specialist_runs == []


def test_commander_gets_only_the_specialists_final_reports() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel(
        [
            ask("log_analyst", "c1", "What happened just before the errors started?"),
            ask("deploy_historian", "c2", "What was deployed before 15:02?"),
            report_call(),
        ]
    )
    specialists = ScriptedChatModel(
        [
            tool_call("summarize_logs", "s1", service="checkout-api"),  # the Log Analyst uses its own tool…
            AIMessage(LOG_REPORT),  # …then reports
            AIMessage(DEPLOY_REPORT),  # the Deploy Historian answers straight away
        ]
    )

    result = run(scenario, commander, specialists)

    reports = [m.text for m in result.messages if isinstance(m, ToolMessage) and m.name and m.name.startswith("ask_")]
    assert reports == [LOG_REPORT, DEPLOY_REPORT]  # the commander never sees the raw summarize_logs output
    assert [(r.specialist, r.question) for r in result.specialist_runs] == [
        ("ask_log_analyst", "What happened just before the errors started?"),
        ("ask_deploy_historian", "What was deployed before 15:02?"),
    ]
    log_run = result.specialist_runs[0].investigation
    assert log_run is not None
    raw = next(m.text for m in log_run.messages if isinstance(m, ToolMessage))
    assert raw.startswith("46 log line(s) in 7 groups")  # the raw data stayed inside the specialist's run
    asked = specialists.received[0][1].text
    assert asked == (
        alert_to_message(scenario.alert)
        + "\n\nQuestion from the Incident Commander: What happened just before the errors started?"
    )
    assert result.report == EXPECTED


def test_an_invalid_report_goes_back_to_the_commander_to_fix() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel(
        [
            report_call("r1", evidence=[], confidence="certain"),  # empty evidence, confidence not allowed
            report_call("r2"),  # fixed
        ]
    )

    result = run(scenario, commander, ScriptedChatModel([]))

    error = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert error.startswith("Error: Failed to parse structured output for tool 'IncidentReport'")
    assert "evidence\n  List should have at least 1 item" in error
    assert "confidence\n  Input should be 'low', 'medium' or 'high'" in error
    assert result.report == EXPECTED


def test_a_plain_text_answer_ends_with_no_report() -> None:
    """Measured: with other tools available, a text reply ends the agent without a structured response."""
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([AIMessage("I think it was the deploy.")])

    result = run(scenario, commander, ScriptedChatModel([]))

    assert result.report is None
    assert result.answer == (
        "No report: the Incident Commander finished without submitting an IncidentReport. "
        "Its last message was: 'I think it was the deploy.'"
    )
    assert result.messages[-1].text == "I think it was the deploy."  # the conversation is kept


def test_a_commander_that_hits_its_step_limit_ends_with_no_report() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("log_analyst", f"c{i}", f"Question number {i}?") for i in range(10)])
    specialists = ScriptedChatModel([AIMessage(f"Summary: answer number {i} from the logs.") for i in range(10)])

    result = run(scenario, commander, specialists, max_steps=4)

    assert result.report is None
    assert result.answer == "No report: the Incident Commander did not submit an IncidentReport within 4 steps."
    assert result.messages == []  # LangGraph doesn't return the conversation when the limit is hit
    assert len(result.specialist_runs) >= 1  # but the specialist runs were recorded


def test_a_useless_specialist_answer_is_reported_not_passed_on() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("metrics_analyst", "c1", "When did the pool fill up?"), report_call()])

    result = run(scenario, commander, ScriptedChatModel([AIMessage("_")]))  # the step-05 failure

    report = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert report == (
        "The Metrics Analyst returned no usable answer (got '_'). Ask again, or rely on the other specialists."
    )
    assert result.specialist_runs[0].investigation is not None


def test_a_specialist_that_never_finishes_is_reported_not_crashing_the_commander() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("log_analyst", "c1", "Summarize the logs, please."), report_call()])
    looping = ScriptedChatModel([tool_call("summarize_logs", f"s{i}", service="checkout-api") for i in range(10)])

    result = run(scenario, commander, looping, specialist_max_steps=3)

    report = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert report == (
        "The Log Analyst did not finish within its step limit. "
        "Ask a narrower question, or rely on the other specialists."
    )
    assert result.specialist_runs[0].investigation is None
    assert result.report == EXPECTED


def test_too_short_a_question_is_sent_back_to_the_commander_as_an_error() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("log_analyst", "c1", "why"), report_call()])

    result = run(scenario, commander, ScriptedChatModel([]))

    error = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert "String should have at least 5 characters" in error.text
    assert result.specialist_runs == []


def test_the_runbook_expert_gets_the_commanders_question_and_searches_the_runbooks() -> None:
    scenario = load_scenario("checkout_db_pool")
    question = "Pool saturated after d-1042 raised workers to 32. What do our runbooks say to do?"
    commander = ScriptedChatModel([ask("runbook_expert", "c1", question), report_call()])
    specialists = ScriptedChatModel(
        [
            tool_call("search_runbooks", "s1", query="database connection pool saturated after a deploy"),
            AIMessage("Summary: roll back d-1042 [rollback-a-deploy > Steps]."),
        ]
    )

    result = run(scenario, commander, specialists)

    assert specialists.bound_tools == ["search_runbooks", "read_runbook"]
    assert specialists.received[0][1].text.endswith(f"Question from the Incident Commander: {question}")
    assert [(r.specialist, r.question) for r in result.specialist_runs] == [("ask_runbook_expert", question)]
    report = next(m.text for m in result.messages if isinstance(m, ToolMessage) and m.name == "ask_runbook_expert")
    assert report == "Summary: roll back d-1042 [rollback-a-deploy > Steps]."
    assert result.report is not None
    assert result.report.runbooks == ["db-connection-pool-exhaustion", "rollback-a-deploy"]
