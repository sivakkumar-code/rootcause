"""CLI tests use a fake model: no network, no API key, same answer every run."""

from collections.abc import Callable

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from rootcause import cli
from rootcause.config import Settings
from rootcause.llm import build_chat_model


def fake_model_factory(reply: str) -> Callable[[Settings], GenericFakeChatModel]:
    """Return a stand-in for build_chat_model() that gives a fake model with one fixed reply."""

    def factory(settings: Settings) -> GenericFakeChatModel:
        return GenericFakeChatModel(messages=iter([AIMessage(reply)]))

    return factory


def test_ask_prints_the_model_reply(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "build_chat_model", fake_model_factory("An alert is a signal that something is wrong."))
    exit_code = cli.main(["ask", "What is an alert?"])
    assert exit_code == 0
    assert capsys.readouterr().out.strip() == "An alert is a signal that something is wrong."


def test_ask_without_api_key_fails_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli.main(["ask", "hello"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "GOOGLE_API_KEY is not set" in captured.err
    assert captured.out == ""


def test_build_chat_model_uses_the_configured_gemini_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")  # a fake key: building the client makes no network call
    model = build_chat_model(Settings())
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.model == "gemini-3.5-flash-lite"  # type: ignore[attr-defined]


def test_non_google_model_does_not_need_a_google_key(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_init_chat_model(model: str, **kwargs: object) -> GenericFakeChatModel:
        calls.append((model, kwargs))
        return GenericFakeChatModel(messages=iter([]))

    monkeypatch.setattr("rootcause.llm.init_chat_model", fake_init_chat_model)
    monkeypatch.setenv("ROOTCAUSE_MODEL", "ollama:llama-local")  # no GOOGLE_API_KEY set (see conftest)

    build_chat_model(Settings())

    assert calls == [("ollama:llama-local", {})]  # passed through as-is, no Google key requested


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert "rootcause 0.1.0" in capsys.readouterr().out
