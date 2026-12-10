"""`rootcause investigate`, with a scripted fake model instead of Gemini."""

import pytest
from langchain_core.messages import AIMessage

from fakes import (
    LOG_REPORT,
    PLAN,
    RUNBOOK_QUESTION,
    VALID_REPORT,
    ScriptedChatModel,
    TeamChatModel,
    WordEmbeddings,
    assess_call,
    happy_team,
    plan_call,
    tool_call,
)
from rootcause import cli
from rootcause.agents import Investigation, SpecialistRun
from rootcause.config import Settings
from rootcause.domain.report import IncidentReport, render_report


def use_scripted_model(monkeypatch: pytest.MonkeyPatch, *replies: AIMessage) -> None:
    def factory(settings: Settings) -> ScriptedChatModel:
        return ScriptedChatModel(list(replies))

    monkeypatch.setattr(cli, "build_chat_model", factory)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def use_team(monkeypatch: pytest.MonkeyPatch, team: TeamChatModel) -> None:
    """One fake model for the commander and every specialist (the CLI uses the same model for all of them)."""
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: team)
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())


def test_investigate_prints_the_alert_and_the_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, happy_team())
    assert cli.main(["investigate"]) == 0
    assert capsys.readouterr().out == (
        "Investigating: checkout-api 5xx error rate 11.8% (threshold 5% for 3m)  (agent: commander)\n\n"
        + render_report(IncidentReport.model_validate(VALID_REPORT))
        + "\n\nSpecialists asked: Log Analyst ✓ · Metrics Analyst ✓ · Deploy Historian ✓ · Runbook Expert ✓\n"
        + "\nNo remediation actions were proposed.\n"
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
        ("runbooks", tool_call("search_runbooks", "c1", query="database connection pool timeouts")),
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


def test_commander_show_steps_prints_each_round_with_the_specialists_inside(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, happy_team(logs=[tool_call("list_metrics", "s1"), AIMessage(LOG_REPORT)]))  # a wrong tool

    assert cli.main(["investigate", "--show-steps"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[2:7] == [
        "Round 1:",
        f"→ asked Log Analyst: {PLAN['logs']}",
        "    ┌ inside Log Analyst:",
        "    │ → tool call: list_metrics({})",
        "    │ ← tool result:",
    ]
    assert lines[lines.index("← Log Analyst:") + 1] == f"    {LOG_REPORT}"
    assert f"→ asked Metrics Analyst: {PLAN['metrics']}" in lines
    assert f"→ asked Deploy Historian: {PLAN['deploys']}" in lines
    assessment = lines.index("Runbooks:") - 2
    assert lines[assessment].startswith("◆ Assessment after round 1: Logs, metrics and deploys agree")
    assert lines[lines.index("Runbooks:") + 1] == f"→ asked Runbook Expert: {RUNBOOK_QUESTION}"
    assert "◆ Report check (attempt 1): no problems." in lines
    assert lines[-3:] == [
        "Specialists asked: Log Analyst ✓ · Metrics Analyst ✓ · Deploy Historian ✓ · Runbook Expert ✓",
        "",
        "No remediation actions were proposed.",
    ]


def test_commander_steps_mark_a_specialist_that_did_not_finish(capsys: pytest.CaptureFixture[str]) -> None:
    question = "Summarize the logs, please."
    investigation = Investigation(
        answer="No report.",
        messages=[],
        specialist_runs=[SpecialistRun("ask_log_analyst", question, None, error="step limit reached")],
    )

    cli.print_commander_steps(investigation)

    assert capsys.readouterr().out.splitlines() == [
        "Round 1:",
        f"→ asked Log Analyst: {question}",
        "    ┌ inside Log Analyst: (did not finish)",
        "← Log Analyst:",
        "    The Log Analyst did not finish within its step limit.",
        "",
    ]


def test_json_prints_the_report_as_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_team(monkeypatch, happy_team())
    assert cli.main(["investigate", "--json"]) == 0
    out = capsys.readouterr().out
    report_json = out.split("\n\n", 1)[1]
    assert IncidentReport.model_validate_json(report_json) == IncidentReport.model_validate(VALID_REPORT)


def test_no_report_exits_with_code_1(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    text_instead_of_a_report = [AIMessage("I think it was the deploy."), AIMessage("Really.")]
    use_team(monkeypatch, happy_team(commander=[plan_call(), assess_call(), *text_instead_of_a_report]))
    assert cli.main(["investigate"]) == 1
    out = capsys.readouterr().out
    assert "No report: the Incident Commander gave no valid IncidentReport in 2 tries." in out
    assert "Partial results (specialist reports received before it stopped):" in out


def test_a_failure_before_any_specialist_ran_shows_no_partial_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_team(monkeypatch, happy_team(commander=[AIMessage("No plan."), AIMessage("Still no plan.")]))
    assert cli.main(["investigate"]) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert (
        "Investigation failed: InvalidAnswerError: the Incident Commander gave no valid EvidencePlan in 2 tries" in out
    )
    assert "Partial results" not in out
