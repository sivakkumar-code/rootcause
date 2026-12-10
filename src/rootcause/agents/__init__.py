"""Agents: LLMs with tools that investigate an alert.

The Incident Commander (supervisor) asks four specialists: three each see only their own kind of evidence
(logs, metrics, deploys), and the Runbook Expert knows the team's runbooks.
"""

from rootcause.agents.commander import COMMANDER_PROMPT, investigate_incident
from rootcause.agents.common import Investigation, SpecialistRun, alert_to_message, run_agent
from rootcause.agents.deploy_historian import DEPLOY_HISTORIAN_PROMPT, build_deploy_historian, review_deploys
from rootcause.agents.log_analyst import LOG_ANALYST_PROMPT, analyze_logs, build_log_analyst
from rootcause.agents.metrics_analyst import METRICS_ANALYST_PROMPT, analyze_metrics, build_metrics_analyst
from rootcause.agents.runbook_expert import RUNBOOK_EXPERT_PROMPT, build_runbook_expert, consult_runbooks

__all__ = [
    "COMMANDER_PROMPT",
    "DEPLOY_HISTORIAN_PROMPT",
    "LOG_ANALYST_PROMPT",
    "METRICS_ANALYST_PROMPT",
    "RUNBOOK_EXPERT_PROMPT",
    "Investigation",
    "SpecialistRun",
    "alert_to_message",
    "analyze_logs",
    "analyze_metrics",
    "build_deploy_historian",
    "build_log_analyst",
    "build_metrics_analyst",
    "build_runbook_expert",
    "consult_runbooks",
    "investigate_incident",
    "review_deploys",
    "run_agent",
]
