"""Typed application settings, loaded from environment variables and `.env`.

Secrets are stored as `SecretStr`, so printing or logging the settings shows `**********` instead of the key.
"""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


class MissingAPIKeyError(RuntimeError):
    """Raised when a model needs an API key that is not configured."""


class Settings(BaseSettings):
    """All configuration for RootCause. Values come from the environment, then `.env`, then the defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    model: str = Field(default=DEFAULT_MODEL, validation_alias="ROOTCAUSE_MODEL")

    def require_google_api_key(self) -> SecretStr:
        """Return the key, or fail with a message that says how to fix it (never shows the value)."""
        if self.google_api_key is None or not self.google_api_key.get_secret_value().strip():
            raise MissingAPIKeyError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key "
                "from https://aistudio.google.com/apikey"
            )
        return self.google_api_key
