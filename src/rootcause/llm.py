"""Builds the chat model from settings. Every part of RootCause gets its model from here."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from rootcause.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model named in settings, e.g. "google_genai:gemini-3.5-flash-lite"."""
    if settings.model.startswith("google_genai:"):
        key = settings.require_google_api_key()
        return init_chat_model(settings.model, google_api_key=key.get_secret_value())
    return init_chat_model(settings.model)
