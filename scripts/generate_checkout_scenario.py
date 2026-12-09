"""Generate the synthetic incident "checkout_db_pool" (deterministic: same files on every run).

The story (all times UTC, 2026-11-18):
  14:20  payments-api v5.3.1 deployed (config: log verbosity)      ← red herring: harmless
  14:45  payments-api logs a slow fraud-check call                 ← red herring: unrelated
  14:55  checkout-api v2.14.0 deployed: worker concurrency 8 → 32,
         but the DB connection pool stays at 20                    ← the root cause
  14:56  checkout-api's pool is full (20/20)
  14:57  requests wait for a connection, time out → HTTP 503
  14:59  error rate above 5% … and stays there
  15:02  alert fires: error rate 11.8% for 3 minutes
  The database itself stays healthy (CPU and connections normal): the bottleneck is the app's pool.

Run from the project root:
    .venv/bin/python scripts/generate_checkout_scenario.py
"""

import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rootcause.domain.models import (
    Alert,
    ChangeType,
    Deploy,
    LogLevel,
    LogLine,
    MetricPoint,
    MetricSeries,
    Severity,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "rootcause" / "scenarios" / "checkout_db_pool"
SEED = 7
DAY = datetime(2026, 11, 18, tzinfo=UTC)


def at(hour: int, minute: int, second: int = 0) -> datetime:
    return DAY.replace(hour=hour, minute=minute, second=second)


START, END = at(14, 0), at(15, 10)
DEPLOY_AT = at(14, 55)
POOL_FULL_AT = at(14, 56)
ALERT_AT = at(15, 2)

# checkout-api after the pool is full, one value per minute from 14:56
ERROR_RATE_AFTER = [0.6, 1.8, 3.9, 6.2, 8.4, 10.1, 11.8, 12.6, 13.1, 13.4, 13.6, 13.5, 13.7, 13.6, 13.8]
P95_AFTER = [420, 1150, 1900, 2350, 2600, 2750, 2810, 2840, 2870, 2880, 2900, 2890, 2910, 2900, 2920]


def minutes() -> list[datetime]:
    count = int((END - START).total_seconds() // 60) + 1
    return [START + timedelta(minutes=i) for i in range(count)]


def build_metrics(rng: random.Random) -> list[MetricSeries]:
    values: dict[tuple[str, str], list[MetricPoint]] = {}

    def add(service: str, metric: str, t: datetime, value: float) -> None:
        values.setdefault((service, metric), []).append(MetricPoint(timestamp=t, value=round(value, 2)))

    for t in minutes():
        if t < POOL_FULL_AT:
            k = None
            error_rate, p95 = 0.3 + rng.uniform(0, 0.2), 170 + rng.uniform(0, 30)
            cpu, in_use, waiting = 35 + rng.uniform(0, 10), float(6 + rng.randint(0, 4)), 0.0
        else:
            k = int((t - POOL_FULL_AT).total_seconds() // 60)
            error_rate, p95 = ERROR_RATE_AFTER[k], P95_AFTER[k] + rng.uniform(-20, 20)
            cpu, in_use, waiting = 48 + rng.uniform(0, 10), 20.0, float(min(25, 4 * k))
        add("checkout-api", "error_rate", t, error_rate)
        add("checkout-api", "latency_p95", t, p95)
        add("checkout-api", "cpu", t, cpu)
        add("checkout-api", "db_pool_in_use", t, in_use)
        add("checkout-api", "db_pool_waiting", t, waiting)

        add("payments-api", "error_rate", t, 0.2 + rng.uniform(0, 0.15))
        add("payments-api", "latency_p95", t, 110 + rng.uniform(0, 30))
        add("payments-api", "cpu", t, 25 + rng.uniform(0, 10))

        add("postgres-orders", "active_connections", t, in_use + 14 + rng.randint(0, 3))
        add("postgres-orders", "cpu", t, 28 + rng.uniform(0, 8) + (4 if k is not None else 0))

    units = {
        "error_rate": "%",
        "latency_p95": "ms",
        "cpu": "%",
        "db_pool_in_use": "connections",
        "db_pool_waiting": "requests",
        "active_connections": "connections",
    }
    return [
        MetricSeries(service=service, metric=metric, unit=units[metric], points=tuple(points))
        for (service, metric), points in values.items()
    ]


def build_logs(rng: random.Random) -> list[LogLine]:
    logs: list[LogLine] = []

    def log(t: datetime, service: str, level: LogLevel, message: str, **attributes: str) -> None:
        logs.append(LogLine(timestamp=t, service=service, level=level, message=message, attributes=attributes))

    def trace_id() -> str:
        return f"{rng.getrandbits(64):016x}"

    for t in minutes():
        if t.minute % 5 == 0:
            ms = rng.randint(110, 140)
            log(
                t + timedelta(seconds=12),
                "payments-api",
                LogLevel.INFO,
                f"POST /payments 200 in {ms}ms",
                trace_id=trace_id(),
                http_status="200",
            )
        if t.minute % 10 == 0:
            log(
                t + timedelta(seconds=30),
                "postgres-orders",
                LogLevel.INFO,
                f"checkpoint complete: wrote {rng.randint(800, 1600)} buffers",
            )
        if t < DEPLOY_AT and t.minute % 3 == 0:
            ms = rng.randint(170, 200)
            log(
                t + timedelta(seconds=40),
                "checkout-api",
                LogLevel.INFO,
                f"POST /orders 201 in {ms}ms",
                trace_id=trace_id(),
                http_status="201",
            )
        if t >= at(14, 57):
            waiting = min(25, 4 * int((t - POOL_FULL_AT).total_seconds() // 60))
            log(
                t + timedelta(seconds=5),
                "checkout-api",
                LogLevel.ERROR,
                f"Timeout acquiring DB connection after 2000ms (pool_size=20, in_use=20, waiting={waiting})",
                trace_id=trace_id(),
            )
            log(
                t + timedelta(seconds=6),
                "checkout-api",
                LogLevel.ERROR,
                f"POST /orders 503 in {2000 + rng.randint(1, 40)}ms",
                trace_id=trace_id(),
                http_status="503",
            )
            if t.minute % 2 == 0:
                log(
                    t + timedelta(seconds=20),
                    "checkout-api",
                    LogLevel.WARNING,
                    "Retrying order insert (attempt 2/3)",
                    trace_id=trace_id(),
                )

    log(at(14, 20, 3), "payments-api", LogLevel.INFO, "Starting payments-api v5.3.1 (log_level=INFO)")
    log(
        at(14, 45, 10),
        "payments-api",
        LogLevel.WARNING,
        "Slow response from fraud-check provider: 850ms (threshold 800ms)",
        trace_id=trace_id(),
    )
    log(at(14, 54, 58), "checkout-api", LogLevel.INFO, "Received SIGTERM, draining in-flight requests")
    log(at(14, 55, 5), "checkout-api", LogLevel.INFO, "Starting checkout-api v2.14.0 (workers=32, db_pool_size=20)")
    log(at(14, 56, 20), "checkout-api", LogLevel.WARNING, "DB connection pool saturated: 20/20 in use")
    return sorted(logs, key=lambda line: (line.timestamp, line.service, line.message))


def build_deploys() -> list[Deploy]:
    return [
        Deploy(
            id="d-1039",
            service="checkout-api",
            version="v2.13.2",
            deployed_at=at(14, 0) - timedelta(hours=22, minutes=50),
            author="j.chen",
            change_type=ChangeType.CODE,
            summary="Fix rounding in tax calculation",
        ),
        Deploy(
            id="d-1041",
            service="payments-api",
            version="v5.3.1",
            deployed_at=at(14, 20),
            author="a.rivera",
            change_type=ChangeType.CONFIG,
            summary="Lower log verbosity from DEBUG to INFO",
        ),
        Deploy(
            id="d-1042",
            service="checkout-api",
            version="v2.14.0",
            deployed_at=DEPLOY_AT,
            author="j.chen",
            change_type=ChangeType.CODE,
            summary="Raise worker concurrency from 8 to 32 for holiday traffic; order repository now opens "
            "one DB transaction per request",
        ),
    ]


def build_alert() -> Alert:
    return Alert(
        id="alrt-7731",
        service="checkout-api",
        title="checkout-api 5xx error rate 11.8% (threshold 5% for 3m)",
        severity=Severity.CRITICAL,
        fired_at=ALERT_AT,
        description="HTTP 5xx responses from checkout-api have been above 5% for 3 consecutive minutes.",
        labels={"env": "production", "team": "checkout", "region": "eu-west-1"},
    )


def generate(out_dir: Path) -> None:
    """Write alert.json, logs.jsonl, metrics.json and deploys.json into out_dir (runbooks are hand-written)."""
    rng = random.Random(SEED)  # noqa: S311 - synthetic data, not security
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, logs = build_metrics(rng), build_logs(rng)
    (out_dir / "alert.json").write_text(build_alert().model_dump_json(indent=2) + "\n")
    (out_dir / "logs.jsonl").write_text("".join(line.model_dump_json() + "\n" for line in logs))
    (out_dir / "metrics.json").write_text(json.dumps([s.model_dump(mode="json") for s in metrics], indent=2) + "\n")
    (out_dir / "deploys.json").write_text(
        json.dumps([d.model_dump(mode="json") for d in build_deploys()], indent=2) + "\n"
    )


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR
    generate(target)
    print(f"wrote scenario files to {target}")
