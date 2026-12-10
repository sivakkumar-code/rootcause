"""RootCause's own error types. Catching `RootCauseError` catches every error RootCause raises on purpose.

Errors from the model provider are not wrapped: LangChain already gives them provider-neutral types
(`langchain_core.exceptions.ModelError`, `ModelRateLimitError`, …), and RootCause catches those.
"""


class RootCauseError(Exception):
    """Base class for errors RootCause raises on purpose."""
