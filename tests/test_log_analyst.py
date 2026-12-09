"""The Log Analyst end to end, with a scripted fake model over the checkout_db_pool scenario."""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from rootcause.agents import LOG_ANALYST_PROMPT, alert_to_message, analyze_logs
from rootcause.scenarios import load_scenario

FINAL = AIMessage("Summary: deploy raised workers above the pool size.\nConfidence: medium")


def test_log_analyst_has_both_log_tools_and_its_own_prompt() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([FINAL])

    analyze_logs(model, scenario.logs, scenario.alert)

    assert model.bound_tools == ["summarize_logs", "search_logs"]
    system, alert = model.received[0][:2]
    assert isinstance(system, SystemMessage)
    assert system.text == LOG_ANALYST_PROMPT
    assert alert.text == alert_to_message(scenario.alert)


def test_summary_of_the_scenario_shows_the_deploy_before_the_errors() -> None:
    """The method in the prompt (summarize first, no level filter) surfaces the INFO deploy line step 03 missed."""
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("summarize_logs", "c1", service="checkout-api"), FINAL])

    result = analyze_logs(model, scenario.logs, scenario.alert)

    summary = next(m for m in result.messages if isinstance(m, ToolMessage)).text
    assert summary.splitlines() == [  # 46 lines become 7 rows; the INFO restart and deploy come before the errors
        "46 log line(s) in 7 groups (checkout-api, 14:02-15:07 UTC):",
        "  18x INFO     14:03:40 → 14:54:40  POST /orders 201 in 187ms",
        "   1x INFO     14:54:58             Received SIGTERM, draining in-flight requests",
        "   1x INFO     14:55:05             Starting checkout-api v2.14.0 (workers=32, db_pool_size=20)",
        "   1x WARNING  14:56:20             DB connection pool saturated: 20/20 in use",
        "  10x ERROR    14:57:05 → 15:06:05  "
        "Timeout acquiring DB connection after 2000ms (pool_size=20, in_use=20, waiting=4)",
        "  10x ERROR    14:57:06 → 15:06:06  POST /orders 503 in 2001ms",
        "   5x WARNING  14:58:20 → 15:06:20  Retrying order insert (attempt 2/3)",
    ]
    assert result.tool_calls == [
        {"name": "summarize_logs", "args": {"service": "checkout-api"}, "id": "c1", "type": "tool_call"}
    ]
    assert result.answer == FINAL.text


def test_search_after_summary_and_recovery_from_a_wrong_service_name() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel(
        [
            tool_call("summarize_logs", "c1", service="checkout"),  # wrong name
            tool_call("search_logs", "c2", service="checkout-api", contains="Starting"),
            FINAL,
        ]
    )

    result = analyze_logs(model, scenario.logs, scenario.alert)

    first, second = [m.text for m in result.messages if isinstance(m, ToolMessage)]
    assert first == "Error: unknown service 'checkout'; known services: checkout-api, payments-api, postgres-orders"
    assert second.splitlines() == [
        "1 log line(s) (checkout-api, 14:32-15:07 UTC, containing 'Starting'):",
        "14:55:05 INFO     Starting checkout-api v2.14.0 (workers=32, db_pool_size=20)",
    ]


def test_invalid_tool_arguments_are_sent_back_to_the_model_as_an_error() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("search_logs", "c1", service="checkout-api", limit=500), FINAL])

    result = analyze_logs(model, scenario.logs, scenario.alert)

    error = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert "Input should be less than or equal to 200" in error.text


def test_alert_message_contains_what_the_model_needs() -> None:
    alert = load_scenario("checkout_db_pool").alert
    assert alert_to_message(alert) == (
        "Alert alrt-7731 fired at 2026-11-18 15:02 UTC.\n"
        "Service: checkout-api\n"
        "Severity: critical\n"
        "Title: checkout-api 5xx error rate 11.8% (threshold 5% for 3m)\n"
        "Description: HTTP 5xx responses from checkout-api have been above 5% for 3 consecutive minutes.\n"
        "Labels: env=production, region=eu-west-1, team=checkout"
    )
