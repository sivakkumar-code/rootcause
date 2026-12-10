"""Where investigations are saved: a LangGraph checkpointer on a SQLite file, one thread per incident.

LangGraph saves the commander's state after every step. So an investigation that stops halfway (the model provider
kept failing, the process was killed) can be resumed without redoing the steps that finished, and a finished one
can be shown again, or asked follow-up questions, without running it again.

Which types may be loaded back is an explicit list. Measured with langgraph-checkpoint 4.3: without a list, loading
a RootCause type logs "Deserializing unregistered type … This will be blocked in a future version"; with a list
that misses a type, that value is loaded as a plain dict (only a warning is logged), which would break the code far
from the cause. The list also means a tampered checkpoint file can't make Python create other classes.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

CHECKPOINT_FILE = "checkpoints.sqlite"

# Every RootCause type that can be in the Incident Commander's saved state (LangChain's messages are allowed by
# LangGraph already). tests/test_persistence.py saves and loads a full investigation to check none is missing.
ALLOWED_TYPES: frozenset[tuple[str, str]] = frozenset(
    {
        ("rootcause.agents.common", "Investigation"),
        ("rootcause.agents.common", "SpecialistRun"),
        ("rootcause.agents.common", "QuestionAnswer"),
        ("rootcause.agents.commander", "EvidencePlan"),
        ("rootcause.agents.commander", "Assessment"),
        ("rootcause.agents.commander", "FollowUp"),
        ("rootcause.domain.report", "IncidentReport"),
        ("rootcause.domain.report", "Evidence"),
        ("rootcause.domain.report", "TimelineEvent"),
        ("rootcause.domain.report", "RuledOut"),
        ("rootcause.domain.remediation", "RemediationAction"),
        ("rootcause.domain.remediation", "Decision"),
        ("rootcause.domain.remediation", "ActionResult"),
    }
)


def serializer() -> JsonPlusSerializer:
    """LangGraph's serializer, allowed to load only LangGraph's safe types and ALLOWED_TYPES."""
    return JsonPlusSerializer(allowed_msgpack_modules=set(ALLOWED_TYPES))


@contextmanager
def open_checkpointer(path: Path) -> Iterator[SqliteSaver]:
    """A checkpointer on the SQLite file at `path` (created if missing), closed when the block ends.

    `check_same_thread=False`: the commander's specialists run in worker threads; SqliteSaver serialises access to
    the connection with its own lock.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        yield SqliteSaver(connection, serde=serializer())
    finally:
        connection.close()
