"""Test isolation: tests never see the developer's real .env file or API keys."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # Settings reads ".env" from the current folder: an empty temp folder here
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ROOTCAUSE_MODEL", raising=False)
