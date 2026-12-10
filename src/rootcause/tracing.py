"""LangSmith tracing: switched on from the settings, flushed before the program exits.

LangChain decides whether to trace by reading environment variables only (LANGSMITH_TRACING, LANGSMITH_API_KEY,
LANGSMITH_PROJECT, LANGSMITH_ENDPOINT). Values in the project's settings file are read by `Settings` but are not
exported to the environment, so `configure_tracing` copies them there before any agent runs.

Once on, every agent run is traced with no other code: the Incident Commander's run is the root of one trace, and
each specialist it asks appears nested under the tool call that asked it.

Privacy: a trace contains the prompts, the alert and the tool results (log lines, metrics, deploys), and they are
sent to LangSmith. Keep tracing off for data that must not leave your machine.
"""

import os
from collections.abc import MutableMapping

from langchain_core.tracers.langchain import wait_for_all_tracers

from rootcause.config import Settings


def configure_tracing(settings: Settings, environ: MutableMapping[str, str] = os.environ) -> bool:
    """Turn LangSmith tracing on if the settings ask for it. Returns whether tracing is on.

    Raises MissingAPIKeyError when tracing is requested without an API key (fail at start, not after a run).
    """
    if not settings.langsmith_tracing:
        return False
    key = settings.require_langsmith_api_key()  # before any change, so a missing key changes nothing
    environ["LANGSMITH_TRACING"] = "true"
    environ["LANGSMITH_API_KEY"] = key.get_secret_value()
    environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    if settings.langsmith_endpoint:
        environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    return True


def flush_traces() -> None:
    """Wait until every trace has been sent. Traces are uploaded in the background; exiting earlier can lose them."""
    wait_for_all_tracers()
