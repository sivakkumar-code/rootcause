"""A scripted fake chat model for agent tests: no network, no key, the same replies every run.

LangChain's GenericFakeChatModel can't be given tools (bind_tools raises NotImplementedError), and agents need
that. This subclass accepts tools, replies with a fixed script of messages (including tool calls), and records
what it was sent so tests can check the prompts. A script entry can also be an exception: the call then raises
it, which is how tests simulate provider failures (rate limits, timeouts, bad keys) without a network.
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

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
}


def report_call(call_id: str = "r1", **overrides: object) -> AIMessage:
    """An AI message submitting the IncidentReport (VALID_REPORT, with any fields replaced)."""
    return tool_call("IncidentReport", call_id, **{**VALID_REPORT, **overrides})
