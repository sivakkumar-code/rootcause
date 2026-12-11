"""Errors as JSON: every error response is {"error": {"code", "message", "request_id"}}, with the right status.

No traceback, file path or secret is ever sent: unexpected errors are logged with the traceback (and the request
id), and the client gets the request id to quote.
"""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rootcause.logs import get_logger

CODES = {400: "bad_request", 401: "unauthorized", 404: "not_found", 405: "method_not_allowed", 409: "conflict"}


class ApiError(Exception):
    """An error with a status code and a message that is safe to show to the caller."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def error_body(code: str, message: str, request_id: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "request_id": request_id}}


def _json(request: Request, status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(error_body(code, message, request_id_of(request)), status_code=status)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        return _json(request, error.status, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'] if part != 'body')}: {e['msg']}" for e in error.errors()
        )
        return _json(request, 422, "invalid_request", f"The request is invalid: {problems}.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        message = error.detail if isinstance(error.detail, str) else "Request failed."
        return _json(request, error.status_code, CODES.get(error.status_code, "error"), message)


def internal_error(request: Request) -> JSONResponse:
    """For an unexpected exception (call it inside `except`): logged with its traceback, answered with the request
    id only."""
    request_id = request_id_of(request)
    get_logger().error("api.unexpected_error", extra={"request_id": request_id}, exc_info=True)
    return _json(request, 500, "internal_error", f"Internal error. Quote request id {request_id} to the operator.")
