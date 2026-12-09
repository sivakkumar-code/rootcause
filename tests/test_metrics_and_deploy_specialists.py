"""Metrics Analyst and Deploy Historian end to end: a scripted fake model over the checkout_db_pool scenario."""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from rootcause.agents import (
    DEPLOY_HISTORIAN_PROMPT,
    METRICS_ANALYST_PROMPT,
    alert_to_message,
    analyze_metrics,
    review_deploys,
)
from rootcause.scenarios import load_scenario

FINAL = AIMessage("Summary: done.")


def test_metrics_analyst_tools_prompt_and_a_real_query() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel(
        [
            tool_call("list_metrics", "c1", service="checkout-api"),
            tool_call("query_metric", "c2", service="checkout-api", metric="db_pool_waiting", minutes_before_alert=10),
            FINAL,
        ]
    )

    result = analyze_metrics(model, scenario.metrics, scenario.alert)

    assert model.bound_tools == ["list_metrics", "query_metric"]
    system, alert = model.received[0][:2]
    assert isinstance(system, SystemMessage)
    assert system.text == METRICS_ANALYST_PROMPT
    assert alert.text == alert_to_message(scenario.alert)
    listed, queried = [m.text for m in result.messages if isinstance(m, ToolMessage)]
    assert listed == "Metrics for checkout-api: cpu, db_pool_in_use, db_pool_waiting, error_rate, latency_p95"
    assert queried.splitlines()[:3] == [
        "checkout-api db_pool_waiting (requests), 14:52-15:07 UTC, 16 points:",
        "min 0 at 14:52 | max 25 at 15:03 | first 0 | last 25",
        "biggest rise: +4 at 14:57 (0 → 4) | biggest drop: none",
    ]
    assert result.answer == FINAL.text


def test_metrics_analyst_recovers_from_an_unknown_metric() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("query_metric", "c1", service="checkout-api", metric="errors"), FINAL])

    result = analyze_metrics(model, scenario.metrics, scenario.alert)

    error = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert error == (
        "Error: unknown metric 'errors' for 'checkout-api'; "
        "known metrics: cpu, db_pool_in_use, db_pool_waiting, error_rate, latency_p95"
    )


def test_deploy_historian_sees_both_deploys_before_the_alert() -> None:
    scenario = load_scenario("checkout_db_pool")
    model = ScriptedChatModel([tool_call("recent_deploys", "c1"), FINAL])

    result = review_deploys(model, scenario.deploys, scenario.alert)

    assert model.bound_tools == ["recent_deploys"]
    system = model.received[0][0]
    assert isinstance(system, SystemMessage)
    assert system.text == DEPLOY_HISTORIAN_PROMPT
    deploys = next(m.text for m in result.messages if isinstance(m, ToolMessage))
    assert deploys.splitlines() == [
        "2 deploy(s) for all services (2026-11-18 12:02 to 2026-11-18 15:07 UTC), newest first:",
        "2026-11-18 14:55 UTC (7 min before the alert)  checkout-api v2.14.0  [code]  by j.chen  (d-1042)",
        "    Raise worker concurrency from 8 to 32 for holiday traffic; "
        "order repository now opens one DB transaction per request",
        "2026-11-18 14:20 UTC (42 min before the alert)  payments-api v5.3.1  [config]  by a.rivera  (d-1041)",
        "    Lower log verbosity from DEBUG to INFO",
    ]
