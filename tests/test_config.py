from pathlib import Path

import pytest

from rootcause.config import DEFAULT_MODEL, MissingAPIKeyError, Settings


def test_defaults_when_nothing_is_configured() -> None:
    settings = Settings()
    assert settings.model == DEFAULT_MODEL
    assert settings.google_api_key is None


def test_reads_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-123")
    monkeypatch.setenv("ROOTCAUSE_MODEL", "google_genai:some-other-model")
    settings = Settings()
    assert settings.model == "google_genai:some-other-model"
    assert settings.require_google_api_key().get_secret_value() == "test-key-123"


def test_reads_dotenv_file_in_current_folder(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=from-file\nROOTCAUSE_MODEL=google_genai:file-model\n")
    settings = Settings()
    assert settings.model == "google_genai:file-model"
    assert settings.require_google_api_key().get_secret_value() == "from-file"


def test_key_is_never_shown_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-value")
    settings = Settings()
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings.google_api_key)
    assert "**********" in str(settings.google_api_key)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_gives_a_helpful_error(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is not None:
        monkeypatch.setenv("GOOGLE_API_KEY", value)
    with pytest.raises(MissingAPIKeyError, match="GOOGLE_API_KEY is not set"):
        Settings().require_google_api_key()
