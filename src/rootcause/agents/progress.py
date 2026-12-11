"""Progress events: what an investigation just did, for a client to follow it live (the API streams them).

Each event comes from one LangGraph "update" (one finished node). Measured with langgraph 1.3: a stream with
`stream_mode=["updates", "values"]` yields ("updates", {node_name: node_output}) as each node finishes, and
("updates", {"__interrupt__": (...)}) when the graph pauses.

Events say what happened, not the evidence itself: who was asked and whether they answered, what the commander
decided, whether the report passed its checks, what was proposed. The report comes in the final result.
"""

from typing import Any

from rootcause.agents.common import TITLES, SpecialistRun, answered


def specialist_status(run: SpecialistRun) -> str:
    """answered, failed, step limit reached, or no usable answer."""
    if run.investigation is None:
        return "step limit reached" if run.error == "step limit reached" else "failed"
    return "answered" if answered(run) else "no usable answer"


def progress_events(update: dict[str, Any]) -> list[dict[str, Any]]:
    """The events for one graph update. Nodes that change nothing worth reporting give no event."""
    events: list[dict[str, Any]] = []
    for node, output in update.items():
        if node == "__interrupt__":
            events.append({"stage": "awaiting_approval"})
        elif not isinstance(output, dict):
            continue
        elif node == "plan":
            plan = output["evidence_plan"]
            events.append(
                {"stage": "plan", "questions": {"logs": plan.logs, "metrics": plan.metrics, "deploys": plan.deploys}}
            )
        elif node in ("ask_specialist", "consult_runbooks"):
            for run in output.get("runs", []):
                event = {
                    "stage": "specialist",
                    "specialist": TITLES[run.specialist],
                    "round": run.round,
                    "status": specialist_status(run),
                }
                if run.error:
                    event["error"] = run.error
                events.append(event)
        elif node == "assess":
            assessment = output["assessments"][-1]
            events.append(
                {
                    "stage": "assessment",
                    "agreement": assessment.agreement,
                    "follow_ups": [{"specialist": f.specialist, "question": f.question} for f in assessment.follow_ups],
                }
            )
        elif node == "write_report":
            events.append(
                {"stage": "report", "attempt": output["report_attempts"], "written": output.get("report") is not None}
            )
        elif node == "check_report":
            events.append({"stage": "report_check", "problems": list(output.get("problems", []))})
        elif node == "propose_actions":
            events.append(
                {
                    "stage": "actions_proposed",
                    "actions": [a.describe() for a in output.get("proposed", [])],
                    "dropped": len(output.get("proposal_problems", [])),
                }
            )
    return events
