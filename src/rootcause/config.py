"""Typed application settings, loaded from environment variables and `.env`.

Secrets are stored as `SecretStr`, so printing or logging the settings shows `**********` instead of the key.
"""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from rootcause.errors import RootCauseError

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


class MissingAPIKeyError(RootCauseError):
    """Raised when a model needs an API key that is not configured."""


class Settings(BaseSettings):
    """All configuration for RootCause. Values come from the environment, then `.env`, then the defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    model: str = Field(default=DEFAULT_MODEL, validation_alias="ROOTCAUSE_MODEL")

    # resilience: one model call may take at most this long, and failed calls are retried with a growing wait
    model_timeout_seconds: float = Field(default=60, gt=0, validation_alias="ROOTCAUSE_MODEL_TIMEOUT_SECONDS")
    model_retries: int = Field(default=3, ge=0, le=10, validation_alias="ROOTCAUSE_MODEL_RETRIES")
    retry_initial_delay_seconds: float = Field(
        default=5, ge=0, validation_alias="ROOTCAUSE_RETRY_INITIAL_DELAY_SECONDS"
    )
    retry_max_delay_seconds: float = Field(default=30, ge=0, validation_alias="ROOTCAUSE_RETRY_MAX_DELAY_SECONDS")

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
