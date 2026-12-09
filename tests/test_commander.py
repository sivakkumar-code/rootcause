"""The Incident Commander (supervisor) with the specialists as its tools.

Two scripted fake models: one plays the commander, one plays the specialists (in the order they are asked).
"""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from rootcause.agents import COMMANDER_PROMPT, Investigation, alert_to_message, investigate_incident
from rootcause.scenarios import Scenario, load_scenario

LOG_REPORT = "Summary: v2.14.0 started with workers=32 and db_pool_size=20 at 14:55; pool saturated at 14:56."
DEPLOY_REPORT = "Summary: d-1042 at 14:55 raised checkout-api worker concurrency from 8 to 32."
FINAL = AIMessage("Summary: the 14:55 deploy raised concurrency above the DB pool size.")


def run(scenario: Scenario, commander: ScriptedChatModel, specialists: ScriptedChatModel, **kw: int) -> Investigation:
    return investigate_incident(
        commander,
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        specialist_model=specialists,
        **kw,
    )


def ask(specialist: str, call_id: str, question: str) -> AIMessage:
    return tool_call(f"ask_{specialist}", call_id, question=question)


def test_commander_has_the_three_specialists_as_tools_and_its_own_prompt() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([FINAL])

    result = run(scenario, commander, ScriptedChatModel([]))

    assert commander.bound_tools == ["ask_log_analyst", "ask_metrics_analyst", "ask_deploy_historian"]
    system, alert = commander.received[0][:2]
    assert isinstance(system, SystemMessage)
    assert system.text == COMMANDER_PROMPT
    assert alert.text == alert_to_message(scenario.alert)
    assert result.answer == FINAL.text
    assert result.specialist_runs == []


def test_commander_gets_only_the_specialists_final_reports() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel(
        [
            ask("log_analyst", "c1", "What happened just before the errors started?"),
            ask("deploy_historian", "c2", "What was deployed before 15:02?"),
            FINAL,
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

    reports = [m.text for m in result.messages if isinstance(m, ToolMessage)]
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


def test_a_useless_specialist_answer_is_reported_not_passed_on() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("metrics_analyst", "c1", "When did the pool fill up?"), FINAL])

    result = run(scenario, commander, ScriptedChatModel([AIMessage("_")]))  # the step-05 failure

    report = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert report == (
        "The Metrics Analyst returned no usable answer (got '_'). Ask again, or rely on the other specialists."
    )
    assert result.specialist_runs[0].investigation is not None


def test_a_specialist_that_never_finishes_is_reported_not_crashing_the_commander() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("log_analyst", "c1", "Summarize the logs, please."), FINAL])
    looping = ScriptedChatModel([tool_call("summarize_logs", f"s{i}", service="checkout-api") for i in range(10)])

    result = run(scenario, commander, looping, specialist_max_steps=3)

    report = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert report == (
        "The Log Analyst did not finish within its step limit. "
        "Ask a narrower question, or rely on the other specialists."
    )
    assert result.specialist_runs[0].investigation is None
    assert result.answer == FINAL.text


def test_too_short_a_question_is_sent_back_to_the_commander_as_an_error() -> None:
    scenario = load_scenario("checkout_db_pool")
    commander = ScriptedChatModel([ask("log_analyst", "c1", "why"), FINAL])

    result = run(scenario, commander, ScriptedChatModel([]))

    error = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert "String should have at least 5 characters" in error.text
    assert result.specialist_runs == []
