"""Fakes for tests: scripted chat models (one agent, or a whole team) and a word-count embeddings model.

No network, no key, the same results every run.

LangChain's GenericFakeChatModel can't be given tools (bind_tools raises NotImplementedError), and agents need
that. This subclass accepts tools, replies with a fixed script of messages (including tool calls), and records
what it was sent so tests can check the prompts. A script entry can also be an exception: the call then raises
it, which is how tests simulate provider failures (rate limits, timeouts, bad keys) without a network.
"""

import re
import threading
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from rootcause.agents import (
    COMMANDER_PROMPT,
    DEPLOY_HISTORIAN_PROMPT,
    LOG_ANALYST_PROMPT,
    METRICS_ANALYST_PROMPT,
    RUNBOOK_EXPERT_PROMPT,
)
from rootcause.agents.resilience import Resilience

FAST_RETRIES = Resilience(max_retries=2, initial_delay=0, max_delay=0)  # tests must not sleep


class ScriptedChatModel(GenericFakeChatModel):
    received: list[list[BaseMessage]] = []  # noqa: RUF012 - pydantic field, replaced per instance below
    bound_tools: list[str] = []  # noqa: RUF012

    script: list[AIMessage | Exception] = []  # noqa: RUF012
    calls: int = 0

    def __init__(self, replies: Sequence[AIMessage | Exception]) -> None:
        super().__init__(messages=iter([]))
        self.script = list(replies)
        self.received = []
        self.bound_tools = []
        self.calls = 0

    def bind_tools(self, tools: Sequence[Any], **kwargs: object) -> "ScriptedChatModel":
        """Record the tool names. Agent tools are BaseTools; a structured-output schema arrives as a dict."""
        self.bound_tools = [t.name if isinstance(t, BaseTool) else _schema_name(t) for t in tools]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        self.received.append(list(messages))
        self.calls += 1
        if not self.script:
            raise RuntimeError("ScriptedChatModel: the script ran out of replies")
        reply = self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _schema_name(tool: Any) -> str:  # noqa: ANN401 - whatever LangChain passes
    if isinstance(tool, dict):
        return str(tool.get("name") or tool.get("function", {}).get("name") or tool.get("title"))
    return str(getattr(tool, "name", None) or getattr(tool, "__name__", tool))


def tool_call(name: str, call_id: str, **args: object) -> AIMessage:
    """An AI message asking to run one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


VALID_REPORT: dict[str, object] = {
    "summary": "The 14:55 deploy raised worker concurrency above the DB pool size.",
    "root_cause": "checkout-api v2.14.0 (d-1042) runs 32 workers against a pool of 20 connections.",
    "evidence": [
        {
            "source": "logs",
            "time": "14:55:05",
            "finding": "Starting checkout-api v2.14.0 (workers=32, db_pool_size=20)",
        },
        {"source": "metrics", "time": "14:56", "finding": "db_pool_in_use 7 → 20 connections"},
        {"source": "deploys", "time": "14:55", "finding": "d-1042 raised worker concurrency from 8 to 32"},
    ],
    "timeline": [{"time": "14:55", "event": "v2.14.0 deployed"}, {"time": "15:02", "event": "alert fired"}],
    "ruled_out": [{"suspect": "payments-api v5.3.1", "reason": "log verbosity change to another service"}],
    "confidence": "high",
    "confidence_reason": "logs, metrics and deploys agree on timing",
    "next_steps": ["Roll back checkout-api to v2.13.2"],
    "runbooks": ["db-connection-pool-exhaustion", "rollback-a-deploy"],
}


def report_call(call_id: str = "r1", **overrides: object) -> AIMessage:
    """An AI message submitting the IncidentReport (VALID_REPORT, with any fields replaced)."""
    return tool_call("IncidentReport", call_id, **{**VALID_REPORT, **overrides})


class WordEmbeddings(Embeddings):
    """A fake embeddings model whose vectors count the words of a fixed vocabulary.

    Texts that share vocabulary words get similar vectors, so search results are predictable in tests (LangChain's
    DeterministicFakeEmbedding hashes the text, so its rankings mean nothing). Records every call.
    """

    def __init__(
        self, vocabulary: Sequence[str] = ("pool", "connection", "rollback", "deploy", "disk", "memory")
    ) -> None:
        self.vocabulary = list(vocabulary)
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        words = re.findall(r"[a-z]+", text.lower())
        return [float(words.count(w)) + 0.01 for w in self.vocabulary]  # + 0.01: never an all-zero vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)


# ---------- the whole team: the Incident Commander and its specialists ----------

ROLES = {
    "commander": COMMANDER_PROMPT,
    "logs": LOG_ANALYST_PROMPT,
    "metrics": METRICS_ANALYST_PROMPT,
    "deploys": DEPLOY_HISTORIAN_PROMPT,
    "runbooks": RUNBOOK_EXPERT_PROMPT,
}
_TEAM_LOCK = threading.Lock()


class TeamChatModel(GenericFakeChatModel):
    """One fake model for every agent, with a separate script per agent (recognised by its system prompt).

    The commander asks the evidence specialists in parallel threads, so one shared script would be consumed in a
    random order. Here each agent takes replies only from its own script, so tests stay deterministic.
    """

    scripts: dict[str, list[AIMessage | Exception]] = {}  # noqa: RUF012 - pydantic field, replaced per instance
    received: dict[str, list[list[BaseMessage]]] = {}  # noqa: RUF012

    def __init__(self, **scripts: Sequence[AIMessage | Exception]) -> None:
        super().__init__(messages=iter([]))
        unknown = set(scripts) - set(ROLES)
        if unknown:
            raise ValueError(f"unknown roles {sorted(unknown)}; roles: {sorted(ROLES)}")
        self.scripts = {role: list(scripts.get(role, [])) for role in ROLES}
        self.received = {role: [] for role in ROLES}

    def bind_tools(self, tools: Sequence[Any], **kwargs: object) -> "TeamChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        role = next((r for r, prompt in ROLES.items() if messages and messages[0].text == prompt), None)
        if role is None:
            raise RuntimeError("TeamChatModel: a message list that doesn't start with a known agent prompt")
        with _TEAM_LOCK:
            self.received[role].append(list(messages))
            if not self.scripts[role]:
                raise RuntimeError(f"TeamChatModel: the {role} script ran out of replies")
            reply = self.scripts[role].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])


LOG_REPORT = "Summary: v2.14.0 started with workers=32 and db_pool_size=20 at 14:55; pool saturated at 14:56."
METRICS_REPORT = "Summary: db_pool_in_use rose from 7 to 20 at 14:56; db_pool_waiting rose above 0 at 14:57."
DEPLOY_REPORT = "Summary: d-1042 at 14:55 raised checkout-api worker concurrency from 8 to 32."
RUNBOOK_REPORT = (
    "Summary: follow db-connection-pool-exhaustion, and roll back as in rollback-a-deploy [rollback-a-deploy > Steps]."
)
RUNBOOK_QUESTION = "checkout-api 5xx after d-1042 raised workers to 32 with a pool of 20. What do our runbooks say?"
PLAN: dict[str, str] = {
    "logs": "What happened in the checkout-api logs before 15:02?",
    "metrics": "How did the checkout-api pool metrics change before 15:02?",
    "deploys": "What was deployed before 15:02?",
}


def plan_call(call_id: str = "p1", **overrides: object) -> AIMessage:
    """The commander's first answer: one question per evidence specialist."""
    return tool_call("EvidencePlan", call_id, **{**PLAN, **overrides})


def assess_call(call_id: str = "a1", follow_ups: Sequence[tuple[str, str]] = (), **overrides: object) -> AIMessage:
    """The commander's assessment after a round: follow-ups as (specialist, question) pairs."""
    return tool_call(
        "Assessment",
        call_id,
        **{
            "agreement": "Logs, metrics and deploys agree: the pool filled right after the 14:55 deploy.",
            "follow_ups": [{"specialist": s, "question": q} for s, q in follow_ups],
            "runbook_question": RUNBOOK_QUESTION,
            **overrides,
        },
    )


ROLLBACK: dict[str, object] = {
    "kind": "rollback",
    "service": "checkout-api",
    "to_version": "v2.13.2",
    "reason": "d-1042 raised workers above the pool size; v2.13.2 ran without errors.",
    "runbook": "rollback-a-deploy",
}


def actions_call(*actions: dict[str, object], call_id: str = "x1") -> AIMessage:
    """The commander's proposed remediation actions, e.g. actions_call(ROLLBACK). No arguments: none proposed."""
    return tool_call("ActionPlan", call_id, actions=list(actions))


def happy_team(**scripts: Sequence[AIMessage | Exception]) -> TeamChatModel:
    """A team whose investigation goes well: plan → 3 reports → assessment → runbooks → report → no actions
    proposed. Override any role."""
    defaults: dict[str, Sequence[AIMessage | Exception]] = {
        # the (empty) proposal is used only with a remediation target (the CLI); other runs end with the report
        "commander": [plan_call(), assess_call(), report_call(), actions_call()],
        "logs": [AIMessage(LOG_REPORT)],
        "metrics": [AIMessage(METRICS_REPORT)],
        "deploys": [AIMessage(DEPLOY_REPORT)],
        "runbooks": [AIMessage(RUNBOOK_REPORT)],
    }
    return TeamChatModel(**{**defaults, **scripts})
