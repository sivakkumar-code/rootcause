"""Builds the chat model and the embeddings model from settings. Every part of RootCause gets its models here."""

from google import genai
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rootcause.config import Settings
from rootcause.embeddings import CachedEmbeddings, cache_file_name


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


def build_embeddings(settings: Settings) -> Embeddings:
    """Create the embeddings model named in settings (e.g. "google_genai:gemini-embedding-2"), with a disk cache.

    For Gemini, measured with langchain-google-genai 4.6: its embeddings class gives the Google client no retry
    options, which google-genai treats as "never retry", and no timeout; its `request_options` field is never used,
    and a timeout in `client_args` is ignored. So RootCause gives it a Google client configured like the chat
    calls: a timeout per request, and retries with a growing wait for rate limits (429) and temporary server
    errors (408, 5xx; google-genai's own list).
    """
    if settings.embedding_model.startswith("google_genai:"):
        key = settings.require_google_api_key()
        inner = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model.removeprefix("google_genai:"), google_api_key=key
        )
        inner.client = genai.Client(
            api_key=key.get_secret_value(),
            http_options=HttpOptions(
                timeout=int(settings.model_timeout_seconds * 1000),  # milliseconds
                retry_options=HttpRetryOptions(
                    attempts=settings.model_retries + 1,  # the first try plus the retries
                    initial_delay=settings.retry_initial_delay_seconds,
                    max_delay=settings.retry_max_delay_seconds,
                ),
            ),
        )
        embeddings: Embeddings = inner
    else:
        embeddings = init_embeddings(settings.embedding_model)
    return CachedEmbeddings(embeddings, settings.cache_dir / cache_file_name(settings.embedding_model))
