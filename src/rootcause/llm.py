"""Builds the chat model from settings. Every part of RootCause gets its model from here."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from rootcause.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model named in settings, e.g. "google_genai:gemini-3.5-flash-lite".

    For Gemini: `timeout` is in seconds (the client converts it to milliseconds), and `max_retries=1` means a
    single attempt. Retries are done by RootCause's retry middleware instead (agents/resilience.py), so the two
    layers don't multiply the number of requests, which would make rate limits worse.
    """
    if settings.model.startswith("google_genai:"):
        key = settings.require_google_api_key()
        return init_chat_model(
            settings.model,
            google_api_key=key.get_secret_value(),
            timeout=settings.model_timeout_seconds,
            max_retries=1,
        )
    return init_chat_model(settings.model)
