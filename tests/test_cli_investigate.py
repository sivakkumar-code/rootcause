"""`rootcause investigate`, with a scripted fake model instead of Gemini."""

import pytest
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel, tool_call
from rootcause import cli
from rootcause.config import Settings


def use_scripted_model(monkeypatch: pytest.MonkeyPatch, *replies: AIMessage) -> None:
    def factory(settings: Settings) -> ScriptedChatModel:
        return ScriptedChatModel(list(replies))

    monkeypatch.setattr(cli, "build_chat_model", factory)


def test_investigate_prints_the_alert_and_the_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_scripted_model(monkeypatch, AIMessage("Summary: looked at nothing."))
    assert cli.main(["investigate"]) == 0
    assert capsys.readouterr().out == (
        "Investigating: checkout-api 5xx error rate 11.8% (threshold 5% for 3m)  (agent: logs)\n\n"
        "Summary: looked at nothing.\n"
    )


def test_show_steps_prints_tool_calls_and_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_scripted_model(
        monkeypatch,
        tool_call("search_logs", "c1", service="checkout-api", min_level="error", limit=2),
        AIMessage("Summary: pool exhausted."),
    )
    assert cli.main(["investigate", "--show-steps"]) == 0
    out = capsys.readouterr().out
    assert "→ tool call: search_logs({'service': 'checkout-api', 'min_level': 'error', 'limit': 2})" in out
    assert "← tool result:" in out
    assert "    Showing the 2 most recent of 20 matching log lines" in out
    assert "    15:06:05 ERROR    Timeout acquiring DB connection after 2000ms" in out
    assert out.rstrip().endswith("Summary: pool exhausted.")


def test_unknown_scenario_is_rejected_by_the_parser(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["investigate", "--scenario", "nope"])
    assert exit_info.value.code == 2
    assert "invalid choice: 'nope'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("agent", "first_tool_call"),
    [
        ("metrics", tool_call("list_metrics", "c1", service="checkout-api")),
        ("deploys", tool_call("recent_deploys", "c1")),
    ],
)
def test_agent_option_runs_the_chosen_specialist(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], agent: str, first_tool_call: AIMessage
) -> None:
    use_scripted_model(monkeypatch, first_tool_call, AIMessage("Summary: done."))
    assert cli.main(["investigate", "--agent", agent, "--show-steps"]) == 0
    out = capsys.readouterr().out
    assert f"(agent: {agent})" in out
    assert f"→ tool call: {first_tool_call.tool_calls[0]['name']}(" in out
    assert "Error" not in out  # the tool exists for that agent and ran normally
