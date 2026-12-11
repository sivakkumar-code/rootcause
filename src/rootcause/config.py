"""Typed application settings, loaded from environment variables and `.env`.

Secrets are stored as `SecretStr`, so printing or logging the settings shows `**********` instead of the key.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from rootcause.errors import RootCauseError

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "google_genai:gemini-embedding-2"


class MissingAPIKeyError(RootCauseError):
    """Raised when a model needs an API key that is not configured."""


class Settings(BaseSettings):
    """All configuration for RootCause. Values come from the environment, then `.env`, then the defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    model: str = Field(default=DEFAULT_MODEL, validation_alias="ROOTCAUSE_MODEL")
    # turns runbook text into vectors for search (step 10); vectors of unchanged runbooks are cached on disk
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, validation_alias="ROOTCAUSE_EMBEDDING_MODEL")
    cache_dir: Path = Field(default=Path(".rootcause-cache"), validation_alias="ROOTCAUSE_CACHE_DIR")
    # saved investigations (step 12): one thread per incident, so they can be resumed and asked about later
    data_dir: Path = Field(default=Path(".rootcause-data"), validation_alias="ROOTCAUSE_DATA_DIR")

    # resilience: one model call may take at most this long, and failed calls are retried with a growing wait
    model_timeout_seconds: float = Field(default=60, gt=0, validation_alias="ROOTCAUSE_MODEL_TIMEOUT_SECONDS")
    model_retries: int = Field(default=3, ge=0, le=10, validation_alias="ROOTCAUSE_MODEL_RETRIES")
    retry_initial_delay_seconds: float = Field(
        default=5, ge=0, validation_alias="ROOTCAUSE_RETRY_INITIAL_DELAY_SECONDS"
    )
    retry_max_delay_seconds: float = Field(default=30, ge=0, validation_alias="ROOTCAUSE_RETRY_MAX_DELAY_SECONDS")

    # LangSmith tracing (off by default). These names are LangSmith's own; rootcause.tracing switches tracing on
    # (LangChain only looks at environment variables, and values in .env are not exported to the environment).
    langsmith_tracing: bool = Field(default=False, validation_alias="LANGSMITH_TRACING")
    langsmith_api_key: SecretStr | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="rootcause", min_length=1, validation_alias="LANGSMITH_PROJECT")
    langsmith_endpoint: str | None = Field(default=None, validation_alias="LANGSMITH_ENDPOINT")

    # The HTTP API (step 14). Keys are named, "name:key,name:key", e.g. "ops:<random key>"; the name is who decided
    # on actions. No keys: the API won't start.
    api_keys: SecretStr | None = Field(default=None, validation_alias="ROOTCAUSE_API_KEYS")
    # questions and approvals; an investigation streams its progress, so it has its own, longer limit
    api_request_timeout_seconds: float = Field(
        default=120, gt=0, validation_alias="ROOTCAUSE_API_REQUEST_TIMEOUT_SECONDS"
    )
    api_investigation_timeout_seconds: float = Field(
        default=900, gt=0, validation_alias="ROOTCAUSE_API_INVESTIGATION_TIMEOUT_SECONDS"
    )

    # OFF by default in the terminal: people see the report or a one-line error, never log lines or tracebacks
    log_level: Literal["OFF", "DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="OFF", validation_alias="ROOTCAUSE_LOG_LEVEL"
    )

    def require_google_api_key(self) -> SecretStr:
        """Return the key, or fail with a message that says how to fix it (never shows the value)."""
        if self.google_api_key is None or not self.google_api_key.get_secret_value().strip():
            raise MissingAPIKeyError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key "
                "from https://aistudio.google.com/apikey"
            )
        return self.google_api_key

    def require_langsmith_api_key(self) -> SecretStr:
        """Return the LangSmith key, or fail with a message that says how to fix it (never shows the value)."""
        if self.langsmith_api_key is None or not self.langsmith_api_key.get_secret_value().strip():
            raise MissingAPIKeyError(
                "LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set. Add your key from "
                "https://smith.langchain.com (Settings → API Keys), or set LANGSMITH_TRACING=false"
            )
        return self.langsmith_api_key
