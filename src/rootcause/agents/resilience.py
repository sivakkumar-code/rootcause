"""How RootCause agents survive failures: retries for model calls, and tool bugs turned into error messages.

Measured behaviour (step 08) that this design relies on:
- `ModelRetryMiddleware(on_failure="error")` retries, then re-raises the last error. With "continue" it would
  instead add a fake AI message ("Model call failed after 4 attempts…"); a specialist would return that text as
  if it were a report, so RootCause uses "error" and handles the failure itself.
- LangChain's default retry rule skips errors a provider marks as not retryable (`ModelError.is_retryable`, e.g.
  a bad API key) and retries the rest, including `ModelRateLimitError` (HTTP 429).
- Without help, an exception inside a tool stops the whole agent (measured in step 03). `wrap_tool_call` lets us
  return it to the model as an error message instead.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRetryMiddleware, wrap_tool_call
from langchain_core.exceptions import ModelError
from langchain_core.messages import ToolMessage
from langgraph.types import RetryPolicy

from rootcause.logs import get_logger
from rootcause.tools.logs import shorten


@dataclass(frozen=True)
class Resilience:
    """Retry settings for model calls. The defaults suit Gemini's free tier (it suggests waiting 5 s after a 429)."""

    max_retries: int = 3
    initial_delay: float = 5.0
    max_delay: float = 30.0

    def middleware(self, agent_name: str) -> list[AgentMiddleware[Any, Any]]:
        return [
            ModelRetryMiddleware(
                max_retries=self.max_retries,
                retry_on=_logged_retry_rule(agent_name),
                on_failure="error",
                backoff_factor=2.0,
                initial_delay=self.initial_delay,
                max_delay=self.max_delay,
                jitter=True,
            ),
            _tool_errors_as_messages(agent_name),
        ]

    def retry_policy(self, node_name: str) -> RetryPolicy:
        """Retries for a graph node that calls a model (the Incident Commander's stages).

        A retry re-runs the whole node, so it retries only provider errors marked retryable (rate limits,
        timeouts, connection and server errors), never a bug in our own code, which would fail the same way again.
        """
        return RetryPolicy(
            max_attempts=self.max_retries + 1,  # the first try plus the retries
            initial_interval=self.initial_delay,
            backoff_factor=2.0,
            max_interval=self.max_delay,
            # LangGraph's jitter adds up to 1 s to every wait (random.uniform(0, 1), measured in langgraph 1.3), even
            # a wait of 0; so it's on only when there are delays to spread out
            jitter=self.initial_delay > 0,
            retry_on=_logged_retry_rule(node_name, rule=_provider_error_is_retryable),
        )


DEFAULT_RESILIENCE = Resilience()


def should_retry(error: Exception) -> bool:
    """Retry everything except errors the provider marks as not retryable (e.g. an invalid API key).

    The same rule as LangChain's own default, which lives in a private module (`_retry`) we shouldn't import.
    """
    if isinstance(error, ModelError):
        return error.is_retryable
    return True


def _provider_error_is_retryable(error: Exception) -> bool:
    return isinstance(error, ModelError) and error.is_retryable


def _logged_retry_rule(
    agent_name: str, rule: Callable[[Exception], bool] = should_retry
) -> Callable[[Exception], bool]:
    def retry_on(error: Exception) -> bool:
        retry = rule(error)
        get_logger().warning(
            "model.call_failed", extra={"agent": agent_name, "error": type(error).__name__, "will_retry": retry}
        )
        return retry

    return retry_on


def _tool_errors_as_messages(agent_name: str) -> AgentMiddleware[Any, Any]:
    @wrap_tool_call
    def tool_errors_as_messages(request: Any, handler: Any) -> Any:  # noqa: ANN401 - LangChain's middleware types
        try:
            return handler(request)
        except Exception as error:
            name = request.tool_call["name"]
            get_logger().error(
                "tool.failed", extra={"agent": agent_name, "tool": name, "error": type(error).__name__}, exc_info=True
            )
            return ToolMessage(
                f"Error: the {name} tool failed unexpectedly ({type(error).__name__}: {shorten(str(error), 200)}). "
                "Try different arguments or another tool.",
                tool_call_id=request.tool_call["id"],
                name=name,
                status="error",
            )

    return tool_errors_as_messages


def describe_error(error: BaseException) -> str:
    """A short, one-line description of an error, safe to show to a user or a model."""
    return f"{type(error).__name__}: {shorten(str(error).splitlines()[0] if str(error) else '', 200)}"
