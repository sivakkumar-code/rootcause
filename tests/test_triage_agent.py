"""The triage agent end to end, with a scripted fake model over the checkout_db_pool scenario."""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from rootcause.agents import alert_to_message, investigate
from rootcause.agents.triage import SYSTEM_PROMPT
from rootcause.scenarios import load_scenario

FINAL = AIMessage("Summary: pool exhausted.\nConfidence: high")


def test_agent_calls_the_tool_and_returns_the_final_answer() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("search_logs", "c1", service="checkout-api", min_level="error"), FINAL])

    result = investigate(model, scenario.logs, scenario.alert)

    assert result.answer == FINAL.text
    assert result.tool_calls == [
        {
            "name": "search_logs",
            "args": {"service": "checkout-api", "min_level": "error"},
            "id": "c1",
            "type": "tool_call",
        }
    ]
    tool_result = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert "Timeout acquiring DB connection after 2000ms" in tool_result.text
    assert model.bound_tools == ["search_logs"]


def test_model_receives_system_prompt_alert_and_then_the_tool_result() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("search_logs", "c1", service="checkout-api"), FINAL])

    investigate(model, scenario.logs, scenario.alert)

    first_call, second_call = model.received
    assert isinstance(first_call[0], SystemMessage)
    assert first_call[0].text == SYSTEM_PROMPT
    assert first_call[1].text == alert_to_message(scenario.alert)
    assert isinstance(second_call[-1], ToolMessage)  # the second call sees the tool's result


def test_wrong_service_name_comes_back_as_text_and_the_model_can_retry() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel(
        [
            tool_call("search_logs", "c1", service="checkout"),  # wrong name
            tool_call("search_logs", "c2", service="checkout-api", min_level="error"),  # corrected
            FINAL,
        ]
    )

    result = investigate(model, scenario.logs, scenario.alert)

    first, second = [m for m in result.messages if isinstance(m, ToolMessage)]
    assert first.text == (
        "Error: unknown service 'checkout'; known services: checkout-api, payments-api, postgres-orders"
    )
    assert "Timeout acquiring DB connection" in second.text
    assert result.answer == FINAL.text


def test_invalid_tool_arguments_are_sent_back_to_the_model_as_an_error() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("search_logs", "c1", service="checkout-api", limit=500), FINAL])

    result = investigate(model, scenario.logs, scenario.alert)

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
