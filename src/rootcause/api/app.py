"""The FastAPI app.

GET  /health                                    liveness (no key)
GET  /ready                                     readiness: can investigations be saved? (no key)
GET  /v1/scenarios                              the incidents that can be investigated
GET  /v1/incidents/{scenario}                   the saved investigation, as it is now (no model calls)
POST /v1/incidents/{scenario}/investigation     investigate: Server-Sent Events, `progress` … then `result` or `error`
POST /v1/incidents/{scenario}/questions         a follow-up question about the finished investigation
POST /v1/incidents/{scenario}/approval          decisions on the proposed actions (run on a simulation)

Every /v1 route needs an API key (X-API-Key). One operation per incident at a time (409 otherwise): two runs writing
the same saved thread would corrupt it. Work runs in threads, because the agents are synchronous; a request that
times out (504) leaves its work running to the end, and saved, and the incident stays busy until it ends.
"""

import asyncio
import contextlib
import re
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated, Any, TypeVar
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from rootcause import __version__
from rootcause.agents.commander import (
    AwaitingApprovalError,
    NoInvestigationError,
    NothingToApproveError,
    ask_about_incident,
    decide_on_actions,
    investigate_incident,
    load_investigation,
)
from rootcause.agents.remediation import InvalidDecisionError
from rootcause.agents.resilience import Resilience
from rootcause.api.auth import API_KEY_HEADER, caller_name, parse_api_keys
from rootcause.api.errors import ApiError, error_body, install_error_handlers, internal_error, request_id_of
from rootcause.api.schemas import ApprovalIn, InvestigationOut, QuestionAnswerOut, QuestionIn
from rootcause.config import Settings
from rootcause.connectors.runbooks import EmbeddingRunbookSource
from rootcause.domain.remediation import Decision
from rootcause.logs import get_logger
from rootcause.persistence import CHECKPOINT_FILE, open_checkpointer
from rootcause.scenarios import Scenario, available_scenarios, load_scenario

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
T = TypeVar("T")


class IncidentLocks:
    """At most one operation per incident. `acquire` doesn't wait: a busy incident is a 409 for the caller."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._busy: set[str] = set()

    def acquire(self, incident_id: str) -> bool:
        with self._guard:
            if incident_id in self._busy:
                return False
            self._busy.add(incident_id)
            return True

    def release(self, incident_id: str) -> None:
        with self._guard:
            self._busy.discard(incident_id)


def create_app(settings: Settings, *, model: BaseChatModel, embeddings: Embeddings) -> FastAPI:
    """The API. Raises ApiKeyConfigError when no valid API keys are configured (it never starts without them)."""
    keys = parse_api_keys(settings.api_keys)
    resilience = Resilience(
        max_retries=settings.model_retries,
        initial_delay=settings.retry_initial_delay_seconds,
        max_delay=settings.retry_max_delay_seconds,
    )
    checkpoint_path = settings.data_dir / CHECKPOINT_FILE
    locks = IncidentLocks()
    # The API's own threads, not the event loop's default executor: measured with the test client, closing an event
    # loop waits for its default executor's threads, which turned a 0.05 s time limit into the full 10 s of work.
    workers = ThreadPoolExecutor(max_workers=8, thread_name_prefix="rootcause-api")
    log = get_logger()
    app = FastAPI(title="RootCause", version=__version__, description="Incident-response assistant.")
    app.state.locks = locks  # which incidents are busy (tests read it to wait for work left running)
    install_error_handlers(app)

    @app.middleware("http")
    async def request_ids_and_logs(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        incoming = request.headers.get("X-Request-ID", "")
        request.state.request_id = incoming if _REQUEST_ID.match(incoming) else uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # handled here, not by an exception handler, so the response still gets its request id
            response = internal_error(request)
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(
            "api.request",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return response

    def caller(x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None) -> str:
        name = caller_name(x_api_key, keys)
        if name is None:
            raise ApiError(
                401, "unauthorized", f"Missing or invalid API key. Send a valid key in the {API_KEY_HEADER} header."
            )
        return name

    Caller = Annotated[str, Depends(caller)]  # noqa: N806 - a type alias, used like a type in the routes

    def scenario_of(scenario: str) -> Scenario:
        if scenario not in available_scenarios():
            raise ApiError(
                404, "not_found", f"Unknown scenario {scenario!r}; available: {', '.join(available_scenarios())}."
            )
        return load_scenario(scenario)

    Incident = Annotated[Scenario, Depends(scenario_of)]  # noqa: N806 - a type alias, used like a type

    async def run_locked(incident: Scenario, work: Callable[[], T]) -> T:
        """Run `work` in a thread, with the incident's lock (409 if busy) and the request time limit (504)."""
        incident_id = incident.alert.id
        if not locks.acquire(incident_id):
            raise ApiError(409, "conflict", f"Incident {incident_id} is busy with another operation. Try again later.")

        def locked() -> T:
            try:
                return work()
            finally:
                locks.release(incident_id)  # only when the work really ends, even after a timeout

        future = asyncio.wrap_future(workers.submit(locked))
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=settings.api_request_timeout_seconds)
        except TimeoutError:
            raise ApiError(
                504,
                "timeout",
                f"No answer within {settings.api_request_timeout_seconds:g} s. The work goes on and is saved; "
                f"GET /v1/incidents/{incident.name} later.",
            ) from None

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready() -> JSONResponse:
        try:
            with open_checkpointer(checkpoint_path) as checkpointer:
                checkpointer.get_tuple({"configurable": {"thread_id": "readiness-check"}})
        except Exception as error:  # the type only: a message could contain a file path
            log.warning("api.not_ready", exc_info=True)
            return JSONResponse(
                {"status": "not_ready", "checks": {"checkpoints": f"error: {type(error).__name__}"}}, 503
            )
        return JSONResponse({"status": "ready", "checks": {"checkpoints": "ok"}})

    @app.get("/v1/scenarios")
    def scenarios(_: Caller) -> dict[str, list[str]]:
        return {"scenarios": available_scenarios()}

    @app.get("/v1/incidents/{scenario}")
    def get_incident(_: Caller, incident: Incident) -> InvestigationOut:
        with open_checkpointer(checkpoint_path) as checkpointer:
            found = load_investigation(model, incident.alert, checkpointer=checkpointer)
        if found is None:
            raise ApiError(404, "not_found", f"Incident {incident.alert.id} has not been investigated.")
        return InvestigationOut.of(found, incident.alert.id)

    @app.post("/v1/incidents/{scenario}/investigation", response_class=EventSourceResponse)
    async def investigate(
        request: Request, name: Caller, incident: Incident, fresh: bool = False
    ) -> AsyncIterator[ServerSentEvent]:
        """Investigate (or resume, or show the saved result). Streams `progress` events, then one `result` (the
        investigation) or `error` ({"error": …}). Leaving early doesn't stop it: it goes on and is saved."""
        request_id = request_id_of(request)
        incident_id = incident.alert.id
        if not locks.acquire(incident_id):
            message = f"Incident {incident_id} is busy with another operation. Try again later."
            yield ServerSentEvent(event="error", data=error_body("conflict", message, request_id))
            return
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def send(kind: str, data: Any) -> None:  # noqa: ANN401 - any JSON-able event payload
            with contextlib.suppress(RuntimeError):  # the event loop has closed (server stopping): nobody listens
                loop.call_soon_threadsafe(events.put_nowait, (kind, data))

        def work() -> None:
            try:
                with open_checkpointer(checkpoint_path) as checkpointer:
                    result = investigate_incident(
                        model,
                        incident.alert,
                        logs=incident.logs,
                        metrics=incident.metrics,
                        deploys=incident.deploys,
                        runbooks=EmbeddingRunbookSource(incident.runbooks, embeddings),
                        resilience=resilience,
                        checkpointer=checkpointer,
                        fresh=fresh,
                        remediation=incident.remediation(),
                        on_progress=lambda event: send("progress", event),
                    )
                send("result", InvestigationOut.of(result, incident_id).model_dump(mode="json"))
            except Exception:  # investigate_incident handles model failures itself; this is a bug or a setup error
                log.error("api.investigation_error", extra={"request_id": request_id}, exc_info=True)
                message = f"Internal error. Quote request id {request_id} to the operator."
                send("error", error_body("internal_error", message, request_id))
            finally:
                locks.release(incident_id)

        log.info("api.investigation", extra={"request_id": request_id, "incident_id": incident_id, "caller": name})
        # a plain thread, not the request's executor: an investigation may outlive the request (it keeps going)
        threading.Thread(target=work, name=f"investigation-{incident_id}", daemon=True).start()
        deadline = loop.time() + settings.api_investigation_timeout_seconds
        while True:
            try:
                kind, data = await asyncio.wait_for(events.get(), timeout=max(deadline - loop.time(), 0))
            except TimeoutError:
                message = (
                    f"No result within {settings.api_investigation_timeout_seconds:g} s. The investigation goes on "
                    f"and is saved; GET /v1/incidents/{incident.name} later."
                )
                yield ServerSentEvent(event="error", data=error_body("timeout", message, request_id))
                return
            yield ServerSentEvent(event=kind, data=data)
            if kind != "progress":
                return

    @app.post("/v1/incidents/{scenario}/questions")
    async def question(name: Caller, incident: Incident, body: QuestionIn) -> QuestionAnswerOut:
        def work() -> QuestionAnswerOut:
            with open_checkpointer(checkpoint_path) as checkpointer:
                answered = ask_about_incident(
                    model, incident.alert, body.question, checkpointer=checkpointer, resilience=resilience
                )
            return QuestionAnswerOut(question=answered.question, answer=answered.answer)

        try:
            return await run_locked(incident, work)
        except (NoInvestigationError, AwaitingApprovalError) as error:
            raise ApiError(409, "not_ready", _api_wording(str(error))) from None

    @app.post("/v1/incidents/{scenario}/approval")
    async def approval(name: Caller, incident: Incident, body: ApprovalIn) -> InvestigationOut:
        now = datetime.now(UTC)
        decisions = [Decision(**d.model_dump(), by=name, at=now) for d in body.decisions]

        def work() -> InvestigationOut:
            with open_checkpointer(checkpoint_path) as checkpointer:
                result = decide_on_actions(
                    model,
                    incident.alert,
                    decisions,
                    checkpointer=checkpointer,
                    remediation=incident.remediation(),
                    resilience=resilience,
                )
            return InvestigationOut.of(result, incident.alert.id)

        try:
            return await run_locked(incident, work)
        except NothingToApproveError as error:
            raise ApiError(409, "not_ready", str(error)) from None
        except InvalidDecisionError as error:
            raise ApiError(422, "invalid_decisions", f"{error} Nothing was run.") from None

    return app


def _api_wording(message: str) -> str:
    """The commander's messages name CLI commands; say the matching API calls instead."""
    return message.replace("`rootcause investigate`", "POST …/investigation").replace(
        "`rootcause approve`", "POST …/approval"
    )
