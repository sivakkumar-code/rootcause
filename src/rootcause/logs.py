"""Structured logging: one JSON object per line, on stderr.

Privacy rule: log names, ids, counts, timings and error types, never prompts, model answers or incident data.
Logs often end up in shared systems; incident data can contain personal or secret information.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

LOGGER_NAME = "rootcause"
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Format a log record as a single JSON line: time, level, event, and any extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        entry.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str = "OFF") -> None:
    """Set up the shared "rootcause" logger: JSON lines on stderr (stdout stays clean for the report).

    "OFF" logs nothing. Returns nothing: every module gets this same logger by name with `get_logger()`.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.propagate = False
    if level == "OFF":
        logger.setLevel(logging.CRITICAL + 1)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)
