"""`rootcause investigate`, with a scripted fake model instead of Gemini."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from fakes import ScriptedChatModel, tool_call
from rootcause import cli
from rootcause.agents import Investigation, SpecialistRun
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
        "Investigating: checkout-api 5xx error rate 11.8% (threshold 5% for 3m)  (agent: commander)\n\n"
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
    assert cli.main(["investigate", "--agent", "logs", "--show-steps"]) == 0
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


def test_commander_show_steps_prints_each_specialist_inside_its_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # one scripted model plays both roles, in call order: commander → Log Analyst → commander
    use_scripted_model(
        monkeypatch,
        tool_call("ask_log_analyst", "c1", question="What happened before the errors?"),
        AIMessage("Summary: v2.14.0 started at 14:55 with workers=32."),
        AIMessage("Summary: the 14:55 deploy caused it."),
    )
    assert cli.main(["investigate", "--show-steps"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Investigating: checkout-api 5xx error rate 11.8% (threshold 5% for 3m)  (agent: commander)",
        "",
        "→ tool call: ask_log_analyst({'question': 'What happened before the errors?'})",
        "    ┌ inside ask_log_analyst:",
        "← tool result:",
        "    Summary: v2.14.0 started at 14:55 with workers=32.",
        "",
        "Summary: the 14:55 deploy caused it.",
    ]


def test_print_steps_marks_a_specialist_that_did_not_finish(capsys: pytest.CaptureFixture[str]) -> None:
    question = "Summarize the logs, please."
    investigation = Investigation(
        answer="Summary: done.",
        messages=[
            tool_call("ask_log_analyst", "c1", question=question),
            ToolMessage("The Log Analyst did not finish within its step limit.", tool_call_id="c1"),
        ],
        specialist_runs=[SpecialistRun("ask_log_analyst", question, None)],
    )
    cli.print_steps(investigation)
    assert capsys.readouterr().out.splitlines() == [
        "→ tool call: ask_log_analyst({'question': 'Summarize the logs, please.'})",
        "    ┌ inside ask_log_analyst: (did not finish)",
        "← tool result:",
        "    The Log Analyst did not finish within its step limit.",
        "",
    ]
