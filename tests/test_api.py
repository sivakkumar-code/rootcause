"""The HTTP API: keys, JSON errors, the streamed investigation, follow-ups, approval, timeouts, one run per incident.

Runs the real app with FastAPI's TestClient and the fake team: no network, no model.
"""

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import SecretStr

from fakes import ROLLBACK, TeamChatModel, WordEmbeddings, actions_call, assess_call, happy_team, plan_call, report_call
from rootcause import cli
from rootcause.agents import COMMANDER_PROMPT
from rootcause.agents.progress import progress_events
from rootcause.api import create_app
from rootcause.api.auth import ApiKeyConfigError, caller_name, parse_api_keys
from rootcause.config import Settings
from rootcause.scenarios import available_scenarios

KEY = "0123456789abcdef-ops"  # fake test keys
OTHER_KEY = "fedcba9876543210-ci"
HEADERS = {"X-API-Key": KEY}
INCIDENT = "/v1/incidents/checkout_db_pool"


def settings(**overrides: Any) -> Settings:  # noqa: ANN401 - any setting
    return Settings(ROOTCAUSE_API_KEYS=SecretStr(f"ops:{KEY},ci:{OTHER_KEY}"), **overrides)


def client_for(team: TeamChatModel, **overrides: Any) -> TestClient:  # noqa: ANN401
    return TestClient(create_app(settings(**overrides), model=team, embeddings=WordEmbeddings()))


def proposing() -> TeamChatModel:
    return happy_team(commander=[plan_call(), assess_call(), report_call(), actions_call(ROLLBACK)])


def sse(client: TestClient, path: str = f"{INCIDENT}/investigation") -> list[tuple[str, Any]]:
    """The (event, data) pairs of a streamed response."""
    with client.stream("POST", path, headers=HEADERS) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())
    events = []
    for block in raw.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


# ---------- API keys ----------


def test_api_keys_are_named_and_checked() -> None:
    keys = parse_api_keys(SecretStr(f" ops:{KEY} , ci:{OTHER_KEY} "))
    assert [k.name for k in keys] == ["ops", "ci"]
    assert caller_name(OTHER_KEY, keys) == "ci"
    assert caller_name("wrong-key-0123456789", keys) is None
    assert caller_name(None, keys) is None


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "ROOTCAUSE_API_KEYS is not set: the API needs at least one key, as name:key"),
        ("   ", "ROOTCAUSE_API_KEYS is not set"),
        (f"ops-{KEY}", "ROOTCAUSE_API_KEYS entry 1 must be name:key."),
        ("ops:short", "The API key named 'ops' is shorter than 16 characters."),
        (f"ops:{KEY},ops:{OTHER_KEY}", "The API key name 'ops' is used more than once."),
    ],
)
def test_bad_api_key_settings_are_explained_without_showing_a_key(raw: str | None, message: str) -> None:
    with pytest.raises(ApiKeyConfigError) as error:
        parse_api_keys(SecretStr(raw) if raw is not None else None)
    assert str(error.value).startswith(message)
    assert KEY not in str(error.value)
    assert OTHER_KEY not in str(error.value)


def test_the_api_does_not_start_without_keys() -> None:
    with pytest.raises(ApiKeyConfigError):
        create_app(Settings(), model=TeamChatModel(), embeddings=WordEmbeddings())


def test_every_v1_route_needs_a_valid_key() -> None:
    client = client_for(TeamChatModel())
    for method, path in [
        ("GET", "/v1/scenarios"),
        ("GET", INCIDENT),
        ("POST", f"{INCIDENT}/investigation"),
        ("POST", f"{INCIDENT}/questions"),
        ("POST", f"{INCIDENT}/approval"),
    ]:
        for headers in ({}, {"X-API-Key": "wrong-key-0123456789"}):
            response = client.request(method, path, headers=headers, json={})
            assert response.status_code == 401, (method, path)
            assert response.json()["error"]["code"] == "unauthorized"


# ---------- health, errors, request ids ----------


def test_health_and_ready_need_no_key() -> None:
    client = client_for(TeamChatModel())
    assert client.get("/health").json() == {"status": "ok", "version": "0.1.0"}
    assert client.get("/ready").json() == {"status": "ready", "checks": {"checkpoints": "ok"}}


def test_not_ready_when_investigations_cannot_be_saved(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    client = client_for(TeamChatModel(), ROOTCAUSE_DATA_DIR=str(blocked))

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "checks": {"checkpoints": "error: FileExistsError"}}
    assert str(tmp_path) not in response.text  # no file path in the response


def test_errors_are_json_with_a_request_id() -> None:
    client = client_for(TeamChatModel())

    unknown = client.get("/v1/incidents/nope", headers=HEADERS)
    no_route = client.get("/nope")
    wrong_method = client.delete(INCIDENT, headers=HEADERS)

    assert unknown.status_code == 404
    assert unknown.json()["error"] == {
        "code": "not_found",
        "message": f"Unknown scenario 'nope'; available: {', '.join(available_scenarios())}.",
        "request_id": unknown.headers["X-Request-ID"],
    }
    assert (no_route.status_code, no_route.json()["error"]["code"]) == (404, "not_found")
    assert (wrong_method.status_code, wrong_method.json()["error"]["code"]) == (405, "method_not_allowed")


def test_a_valid_incoming_request_id_is_kept_and_an_invalid_one_replaced() -> None:
    client = client_for(TeamChatModel())
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    replaced = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"}).headers["X-Request-ID"]
    assert len(replaced) == 32


def test_an_unexpected_error_is_a_500_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("secret detail /etc/passwd")

    monkeypatch.setattr("rootcause.api.app.load_investigation", broken)
    client = TestClient(
        create_app(settings(), model=TeamChatModel(), embeddings=WordEmbeddings()), raise_server_exceptions=False
    )

    response = client.get(INCIDENT, headers=HEADERS)

    request_id = response.headers["X-Request-ID"]
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": f"Internal error. Quote request id {request_id} to the operator.",
        "request_id": request_id,
    }
    assert "secret detail" not in response.text
    assert "Traceback" not in response.text
    logged = next(r for r in caplog.records if r.getMessage() == "api.unexpected_error")
    assert logged.request_id == request_id  # type: ignore[attr-defined]
    assert logged.exc_info is not None  # the details are in the log


def test_requests_are_logged_without_bodies_or_keys(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rootcause")
    client_for(TeamChatModel()).get("/v1/scenarios", headers=HEADERS)
    logged = next(r for r in caplog.records if r.getMessage() == "api.request")
    assert (logged.method, logged.path, logged.status) == ("GET", "/v1/scenarios", 200)  # type: ignore[attr-defined]
    assert KEY not in str(logged.__dict__)


# ---------- the streamed investigation ----------


def test_an_investigation_streams_progress_then_the_result() -> None:
    client = client_for(proposing())

    events = sse(client)

    kinds = [e for e, _ in events]
    assert kinds[-1] == "result"
    assert set(kinds[:-1]) == {"progress"}
    stages = [data["stage"] for kind, data in events if kind == "progress"]
    assert stages[0] == "plan"
    assert stages[-3:] == ["report_check", "actions_proposed", "awaiting_approval"]
    assert stages.count("specialist") == 4
    result = events[-1][1]
    assert result["incident_id"] == "alrt-7731"
    assert result["status"] == "awaiting_approval"
    assert result["origin"] == "new"
    assert [s["status"] for s in result["specialists"]] == ["answered"] * 4
    assert "messages" not in json.dumps(result["specialists"])  # the specialists' raw messages stay on the server


def test_the_saved_investigation_can_be_read_and_a_second_run_shows_it_without_running() -> None:
    client = client_for(proposing())
    sse(client)

    stored = client.get(INCIDENT, headers=HEADERS)
    again = sse(client)  # the fake team has no replies left: anything that ran would fail

    assert stored.status_code == 200
    assert stored.json()["status"] == "awaiting_approval"
    assert again == [("result", {**again[0][1], "origin": "stored"})]
    assert again[0][1]["proposed_actions"] == stored.json()["proposed_actions"]


def test_fresh_starts_the_investigation_over() -> None:
    team = TeamChatModel(
        commander=[plan_call(), assess_call(), report_call(), actions_call()] * 2,
        logs=[AIMessage("Summary: v2.14.0 started with workers=32 at 14:55.")] * 2,
        metrics=[AIMessage("Summary: db_pool_in_use rose from 7 to 20 at 14:56.")] * 2,
        deploys=[AIMessage("Summary: d-1042 at 14:55 raised workers from 8 to 32.")] * 2,
        runbooks=[AIMessage("Summary: follow db-connection-pool-exhaustion and rollback-a-deploy.")] * 2,
    )
    client = client_for(team)
    sse(client)

    events = sse(client, f"{INCIDENT}/investigation?fresh=true")

    assert events[-1][1]["origin"] == "new"
    assert len(team.received["commander"]) == 8


class SlowTeam(TeamChatModel):
    """The commander's calls wait until released, so a test can hold an operation open."""

    def __init__(self, **scripts: Any) -> None:  # noqa: ANN401
        super().__init__(**scripts)
        object.__setattr__(self, "release", threading.Event())

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        if messages[0].text == COMMANDER_PROMPT:
            self.release.wait(timeout=10)  # type: ignore[attr-defined]
        return super()._generate(messages)


def wait_until_free(app: FastAPI, incident_id: str = "alrt-7731") -> None:
    for _ in range(200):
        if app.state.locks.acquire(incident_id):
            app.state.locks.release(incident_id)
            return
        time.sleep(0.01)
    raise AssertionError("the incident stayed busy")


def test_a_busy_incident_is_a_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    client = client_for(proposing())
    app: FastAPI = client.app  # type: ignore[assignment]
    assert app.state.locks.acquire("alrt-7731")  # another operation is running

    events = sse(client)
    question = client.post(f"{INCIDENT}/questions", headers=HEADERS, json={"question": "Why?"})

    assert events == [("error", {"error": {**events[0][1]["error"], "code": "conflict"}})]
    assert events[0][1]["error"]["message"] == "Incident alrt-7731 is busy with another operation. Try again later."
    assert question.status_code == 409
    app.state.locks.release("alrt-7731")


def test_an_investigation_past_its_time_limit_goes_on_and_is_saved() -> None:
    team = SlowTeam(**{**_happy_scripts(), "commander": [plan_call(), assess_call(), report_call(), actions_call()]})
    client = client_for(team, ROOTCAUSE_API_INVESTIGATION_TIMEOUT_SECONDS=0.05)
    app: FastAPI = client.app  # type: ignore[assignment]

    events = sse(client)

    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["error"]["code"] == "timeout"
    assert events[0][1]["error"]["message"].endswith(
        "The investigation goes on and is saved; GET /v1/incidents/checkout_db_pool later."
    )
    assert not app.state.locks.acquire("alrt-7731")  # still running: still busy
    team.release.set()  # type: ignore[attr-defined]
    wait_until_free(app)
    assert client.get(INCIDENT, headers=HEADERS).json()["status"] == "report"


def _happy_scripts() -> dict[str, Any]:
    team = happy_team()
    return {role: list(script) for role, script in team.scripts.items()}


def test_an_unexpected_failure_during_the_investigation_is_an_error_event(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    client = client_for(happy_team(), ROOTCAUSE_DATA_DIR=str(blocked))

    events = sse(client)

    assert [e for e, _ in events] == ["error"]
    error = events[0][1]["error"]
    assert error["code"] == "internal_error"
    assert error["message"] == f"Internal error. Quote request id {error['request_id']} to the operator."
    assert str(tmp_path) not in json.dumps(events)
    wait_until_free(client.app)  # type: ignore[arg-type]  # the lock is released after a failure too


# ---------- follow-up questions ----------


def test_a_follow_up_is_answered_after_the_investigation() -> None:
    team = happy_team(commander=[plan_call(), assess_call(), report_call(), actions_call(), AIMessage("At 14:56.")])
    client = client_for(team)
    sse(client)

    response = client.post(f"{INCIDENT}/questions", headers=HEADERS, json={"question": "When did the pool fill?"})

    assert response.status_code == 200
    assert response.json() == {"question": "When did the pool fill?", "answer": "At 14:56."}
    assert client.get(INCIDENT, headers=HEADERS).json()["follow_ups"] == [response.json()]


def test_a_follow_up_needs_a_finished_investigation_and_no_actions_waiting() -> None:
    client = client_for(proposing())

    before = client.post(f"{INCIDENT}/questions", headers=HEADERS, json={"question": "Why?"})
    sse(client)
    waiting = client.post(f"{INCIDENT}/questions", headers=HEADERS, json={"question": "Why?"})

    assert before.status_code == 409
    assert before.json()["error"]["message"] == (
        "incident alrt-7731 has not been investigated. Run POST …/investigation first, then ask follow-up questions."
    )
    assert waiting.status_code == 409
    assert waiting.json()["error"]["message"] == (
        "incident alrt-7731 has actions waiting for approval. Decide on them first with POST …/approval."
    )


def test_a_slow_answer_is_a_504_and_the_incident_stays_busy_until_it_ends() -> None:
    team = SlowTeam(
        **{
            **_happy_scripts(),
            "commander": [plan_call(), assess_call(), report_call(), actions_call(), AIMessage("Late answer.")],
        }
    )
    client = client_for(team, ROOTCAUSE_API_REQUEST_TIMEOUT_SECONDS=0.05)
    app: FastAPI = client.app  # type: ignore[assignment]
    team.release.set()  # type: ignore[attr-defined]
    sse(client)
    team.release.clear()  # type: ignore[attr-defined]

    response = client.post(f"{INCIDENT}/questions", headers=HEADERS, json={"question": "Why?"})

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "timeout"
    assert not app.state.locks.acquire("alrt-7731")  # the answer is still being written
    team.release.set()  # type: ignore[attr-defined]
    wait_until_free(app)
    assert client.get(INCIDENT, headers=HEADERS).json()["follow_ups"][0]["answer"] == "Late answer."


# ---------- approval ----------


def test_approval_runs_the_approved_action_as_the_key_name() -> None:
    client = client_for(proposing())
    sse(client)

    response = client.post(
        f"{INCIDENT}/approval",
        headers={"X-API-Key": OTHER_KEY},
        json={"decisions": [{"action": 1, "verdict": "approve", "reason": "per runbook", "by": "mallory"}]},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "report"
    assert [(r["status"], r["decided_by"]) for r in result["action_results"]] == [("executed", "ci")]  # not "mallory"
    assert result["action_results"][0]["detail"].startswith("Simulated: rolled back checkout-api")


def test_approval_with_nothing_waiting_or_bad_decisions_runs_nothing() -> None:
    client = client_for(proposing())
    nothing = client.post(
        f"{INCIDENT}/approval", headers=HEADERS, json={"decisions": [{"action": 1, "verdict": "approve"}]}
    )
    sse(client)

    invalid = client.post(
        f"{INCIDENT}/approval", headers=HEADERS, json={"decisions": [{"action": 2, "verdict": "approve"}]}
    )
    malformed = client.post(
        f"{INCIDENT}/approval", headers=HEADERS, json={"decisions": [{"action": 1, "verdict": "yes"}]}
    )

    assert (nothing.status_code, nothing.json()["error"]["code"]) == (409, "not_ready")
    assert invalid.status_code == 422
    assert invalid.json()["error"] == {
        **invalid.json()["error"],
        "code": "invalid_decisions",
        "message": "There is no action 2; the actions are numbered 1 to 1. Nothing was run.",
    }
    assert malformed.status_code == 422
    assert malformed.json()["error"]["message"].startswith(
        "The request is invalid: decisions.0.verdict: Input should be"
    )
    assert client.get(INCIDENT, headers=HEADERS).json()["status"] == "awaiting_approval"


# ---------- progress events ----------


def test_nodes_without_news_give_no_event() -> None:
    assert progress_events({"approve": {}, "execute": None}) == []


def test_a_failed_progress_callback_never_stops_the_investigation(caplog: pytest.LogCaptureFixture) -> None:
    from fakes import FAST_RETRIES
    from rootcause.agents import investigate_incident
    from rootcause.connectors.runbooks import EmbeddingRunbookSource
    from rootcause.scenarios import load_scenario

    scenario = load_scenario("checkout_db_pool")

    def broken(event: dict[str, Any]) -> None:
        raise ConnectionError("client went away")

    result = investigate_incident(
        happy_team(),
        scenario.alert,
        logs=scenario.logs,
        metrics=scenario.metrics,
        deploys=scenario.deploys,
        runbooks=EmbeddingRunbookSource(scenario.runbooks, WordEmbeddings()),
        resilience=FAST_RETRIES,
        on_progress=broken,
    )

    assert result.report is not None
    assert any(r.getMessage() == "progress.failed" for r in caplog.records)


# ---------- rootcause serve ----------


def test_serve_without_keys_explains_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: TeamChatModel())
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())

    assert cli.main(["serve"]) == 1
    assert capsys.readouterr().err.startswith("error: ROOTCAUSE_API_KEYS is not set")


def test_serve_runs_the_app_with_uvicorn(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ROOTCAUSE_API_KEYS", f"ops:{KEY}")
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: TeamChatModel())
    monkeypatch.setattr(cli, "build_embeddings", lambda settings: WordEmbeddings())
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append({"app": app, **kwargs}))

    assert cli.main(["serve", "--port", "8123"]) == 0

    assert isinstance(calls[0].pop("app"), FastAPI)
    assert calls == [{"host": "127.0.0.1", "port": 8123, "log_level": "warning", "access_log": False}]
    assert capsys.readouterr().err == "RootCause API on http://127.0.0.1:8123 (docs: /docs). Stop with Ctrl+C.\n"


def test_an_incident_that_was_never_investigated_is_a_404() -> None:
    response = client_for(TeamChatModel()).get(INCIDENT, headers=HEADERS)
    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Incident alrt-7731 has not been investigated."


def test_failures_are_streamed_as_they_happen_and_the_result_says_failed() -> None:
    from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError

    team = happy_team(
        commander=[plan_call(), ModelAuthenticationError("key revoked")],
        logs=[ModelRateLimitError("429 (fake)")],
    )
    client = client_for(team, ROOTCAUSE_MODEL_RETRIES=0, ROOTCAUSE_RETRY_INITIAL_DELAY_SECONDS=0)

    events = sse(client)

    failed = next(data for kind, data in events if kind == "progress" and data.get("specialist") == "Log Analyst")
    assert failed == {
        "stage": "specialist",
        "specialist": "Log Analyst",
        "round": 1,
        "status": "failed",
        "error": "ModelRateLimitError: 429 (fake)",
    }
    result = events[-1][1]
    assert (events[-1][0], result["status"]) == ("result", "failed")
    assert result["summary"] == "Investigation failed: ModelAuthenticationError: key revoked"


def test_a_specialist_that_hit_its_step_limit_is_reported_as_such() -> None:
    from rootcause.agents import SpecialistRun
    from rootcause.agents.progress import specialist_status

    assert specialist_status(SpecialistRun("ask_log_analyst", "q?", None, error="step limit reached")) == (
        "step limit reached"
    )
