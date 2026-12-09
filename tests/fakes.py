"""A scripted fake chat model for agent tests: no network, no key, the same replies every run.

LangChain's GenericFakeChatModel can't be given tools (bind_tools raises NotImplementedError), and agents need
that. This subclass accepts tools, replies with a fixed script of messages (including tool calls), and records
what it was sent so tests can check the prompts.
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import BaseTool


class ScriptedChatModel(GenericFakeChatModel):
    received: list[list[BaseMessage]] = []  # noqa: RUF012 - pydantic field, replaced per instance below
    bound_tools: list[str] = []  # noqa: RUF012

    def __init__(self, replies: Sequence[AIMessage]) -> None:
        super().__init__(messages=iter(replies))
        self.received = []
        self.bound_tools = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: object) -> "ScriptedChatModel":
        self.bound_tools = [t.name for t in tools if isinstance(t, BaseTool)]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def tool_call(name: str, call_id: str, **args: object) -> AIMessage:
    """An AI message asking to run one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])
