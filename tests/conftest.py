"""Test isolation: tests never see the developer's real .env file, API keys or settings, and logging is reset."""

import logging
import os
from pathlib import Path

import pytest

from rootcause.logs import LOGGER_NAME


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # Settings reads ".env" from the current folder: an empty temp folder here
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    for name in list(os.environ):
        # LANGSMITH_* / LANGCHAIN_*: a developer's own tracing settings must never send test runs to LangSmith
        if name.startswith(("ROOTCAUSE_", "LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def reset_logging() -> None:
    """The CLI configures the rootcause logger (JSON to stderr, no propagation); undo that for the next test."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.propagate = True
    logger.setLevel(logging.NOTSET)
