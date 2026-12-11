"""Generate the golden incidents of step 15 (deterministic: same files on every run).

Each one tests a different kind of reasoning; together with checkout_db_pool they are the golden set.

orders_memory_leak (2026-11-20, alert 10:10)
  09:10  orders-worker v3.8.0 deployed: caches the product catalog in memory, never evicts  ← the root cause
  09:39  memory reaches the 1024 MB limit: OOMKilled (exit 137), restart, orders redelivered
  09:40  checkout-api v2.15.3 deployed (config: payments timeout 2s → 3s)        ← red herring, a minute after a restart
  10:08  OOMKilled again; queue lag spikes after each restart                                ← near miss: queue lag
  10:10  alert: orders-worker restarted twice in 31 minutes

payments_provider_outage (2026-11-22, alert 16:07)
  15:48  payments-api v5.4.0 deployed (receipt email wording)                                ← red herring: tempting
  16:00  the card provider (cardgate) starts answering 503 to ~40% of charges                ← the root cause
  16:00+ payments-api retries, errors and latency rise; checkout-api payment step fails
  16:07  alert: payments-api 5xx 17.6%.  No deploy is at fault: a rollback is the wrong action.

orders_db_overload (2026-11-24, alert 02:09)
  01:35  checkout-api v2.15.4 deployed (footer links)                                        ← red herring
  02:00  the nightly sales-report batch job runs a full-scan query on postgres-orders        ← the root cause
  02:00+ postgres CPU ~97%, connections near the limit, slow queries; checkout-api's pool fills and
         requests wait (looks like pool exhaustion, but the database itself is the bottleneck)  ← near miss
  02:09  alert: checkout-api p95 latency 3.1 s.  No deploy is at fault.

Run from the project root:
    .venv/bin/python scripts/generate_golden_scenarios.py
"""

import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rootcause.domain.models import Alert, ChangeType, Deploy, LogLevel, LogLine, MetricPoint, MetricSeries, Severity

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "src" / "rootcause" / "scenarios"
UNITS = {
    "error_rate": "%",
    "latency_p95": "ms",
    "cpu": "%",
    "memory_mb": "MB",
    "restarts": "restarts",
    "queue_lag_seconds": "s",
    "provider_error_rate": "%",
    "db_pool_in_use": "connections",
    "db_pool_waiting": "requests",
    "active_connections": "connections",
}


@dataclass
class Incident:
    """Collects the data of one incident while a builder writes its story."""

    rng: random.Random
    metrics: dict[tuple[str, str], list[MetricPoint]] = field(default_factory=dict)
    logs: list[LogLine] = field(default_factory=list)

    def metric(self, service: str, name: str, t: datetime, value: float) -> None:
        self.metrics.setdefault((service, name), []).append(MetricPoint(timestamp=t, value=round(value, 2)))

    def log(self, t: datetime, service: str, level: LogLevel, message: str, **attributes: str) -> None:
        self.logs.append(LogLine(timestamp=t, service=service, level=level, message=message, attributes=attributes))

    def trace_id(self) -> str:
        return f"{self.rng.getrandbits(64):016x}"

    def noise(self, low: float, high: float) -> float:
        return self.rng.uniform(low, high)


def minutes(start: datetime, end: datetime) -> list[datetime]:
    return [start + timedelta(minutes=i) for i in range(int((end - start).total_seconds() // 60) + 1)]


def deploy(
    deploy_id: str, service: str, version: str, at: datetime, author: str, kind: ChangeType, summary: str
) -> Deploy:
    return Deploy(
        id=deploy_id, service=service, version=version, deployed_at=at, author=author, change_type=kind, summary=summary
    )


# ---------- orders_memory_leak ----------

LEAK_DAY = datetime(2026, 11, 20, tzinfo=UTC)
LIMIT_MB = 1024


def leak_at(hour: int, minute: int, second: int = 0) -> datetime:
    return LEAK_DAY.replace(hour=hour, minute=minute, second=second)


def memory_leak(incident: Incident) -> tuple[Alert, list[Deploy]]:
    deployed, checkout_deploy, alert_at = leak_at(9, 10), leak_at(9, 40), leak_at(10, 10)
    memory, restarts_at, since_restart, lag = 310.0, [], 0, 2.0
    for t in minutes(leak_at(8, 40), leak_at(10, 20)):
        restarted = False
        if t < deployed:
            memory = 300 + incident.noise(0, 20)
        elif t == deployed:
            memory, since_restart = 320.0, 0
        else:
            since_restart += 1
            memory = 320 + 25 * since_restart + incident.noise(-5, 5)
            if memory >= LIMIT_MB:  # the kernel kills the process; it restarts with an empty cache
                restarted, memory, since_restart = True, 320.0, 0
                restarts_at.append(t)
        lag = 45.0 if restarted else max(2.0, lag * 0.65)
        incident.metric("orders-worker", "memory_mb", t, memory)
        incident.metric("orders-worker", "restarts", t, 1 if restarted else 0)
        incident.metric("orders-worker", "queue_lag_seconds", t, lag + incident.noise(0, 1))
        recently = any(timedelta(0) <= t - r <= timedelta(minutes=1) for r in restarts_at)
        incident.metric(
            "orders-worker", "error_rate", t, (6.5 if restarted else 3.0) if recently else 0.2 + incident.noise(0, 0.1)
        )
        incident.metric("orders-worker", "cpu", t, (70 if restarted else 30) + incident.noise(0, 6))
        incident.metric("checkout-api", "error_rate", t, 0.3 + incident.noise(0, 0.1))
        incident.metric("checkout-api", "latency_p95", t, 180 + incident.noise(0, 25))

        if t.minute % 2 == 0 and not restarted:
            orders = incident.rng.randint(110, 140)
            incident.log(
                t + timedelta(seconds=30), "orders-worker", LogLevel.INFO, f"Processed {orders} orders in the last 2m"
            )
        if t.minute % 3 == 0:
            ms = incident.rng.randint(170, 210)
            incident.log(
                t + timedelta(seconds=40),
                "checkout-api",
                LogLevel.INFO,
                f"POST /orders 201 in {ms}ms",
                trace_id=incident.trace_id(),
                http_status="201",
            )
        if t > deployed and since_restart and since_restart % 5 == 0:
            entries = 18240 + 3100 * since_restart
            incident.log(
                t + timedelta(seconds=15), "orders-worker", LogLevel.INFO, f"Catalog cache size: {entries} entries"
            )
        if restarted:
            incident.log(
                t,
                "orders-worker",
                LogLevel.ERROR,
                f"Process killed by the kernel: OOMKilled (exit code 137, memory limit {LIMIT_MB}Mi)",
            )
            for _ in range(2):
                order = incident.rng.randint(400000, 499999)
                incident.log(
                    t + timedelta(seconds=8),
                    "orders-worker",
                    LogLevel.WARNING,
                    f"Message redelivered after worker restart: order {order}",
                )
            incident.log(
                t + timedelta(seconds=4),
                "orders-worker",
                LogLevel.INFO,
                "Starting orders-worker v3.8.0 (catalog_cache=enabled)",
            )

    incident.log(deployed - timedelta(seconds=5), "orders-worker", LogLevel.INFO, "Received SIGTERM, shutting down")
    incident.log(
        deployed + timedelta(seconds=4),
        "orders-worker",
        LogLevel.INFO,
        "Starting orders-worker v3.8.0 (catalog_cache=enabled)",
    )
    incident.log(
        deployed + timedelta(seconds=20), "orders-worker", LogLevel.INFO, "Catalog cache warmed: 18240 products"
    )
    incident.log(
        checkout_deploy + timedelta(seconds=2),
        "checkout-api",
        LogLevel.INFO,
        "Starting checkout-api v2.15.3 (payments_timeout=3s)",
    )
    alert = Alert(
        id="alrt-8812",
        service="orders-worker",
        title="orders-worker restarted 2 times in 31 minutes (OOMKilled)",
        severity=Severity.HIGH,
        fired_at=alert_at,
        description="orders-worker containers were killed for exceeding their memory limit and restarted.",
        labels={"env": "production", "team": "orders", "region": "eu-west-1"},
    )
    deploys = [
        deploy(
            "d-2091",
            "orders-worker",
            "v3.7.4",
            leak_at(11, 20) - timedelta(days=2),
            "m.okafor",
            ChangeType.CODE,
            "Retry failed payment webhooks with backoff",
        ),
        deploy(
            "d-2098",
            "checkout-api",
            "v2.15.2",
            leak_at(16, 0) - timedelta(days=1),
            "j.chen",
            ChangeType.CODE,
            "Show delivery estimates in the cart",
        ),
        deploy(
            "d-2104",
            "orders-worker",
            "v3.8.0",
            deployed,
            "m.okafor",
            ChangeType.CODE,
            "Cache the product catalog in memory to speed up order validation",
        ),
        deploy(
            "d-2105",
            "checkout-api",
            "v2.15.3",
            checkout_deploy,
            "a.rivera",
            ChangeType.CONFIG,
            "Raise the HTTP client timeout to payments-api from 2s to 3s",
        ),
    ]
    return alert, deploys


# ---------- payments_provider_outage ----------

PAY_DAY = datetime(2026, 11, 22, tzinfo=UTC)


def pay_at(hour: int, minute: int, second: int = 0) -> datetime:
    return PAY_DAY.replace(hour=hour, minute=minute, second=second)


PAY_ERRORS = [3.1, 7.4, 10.2, 12.8, 14.9, 16.3, 17.1, 17.6, 17.9, 18.2, 18.0, 18.4, 18.1, 18.3, 18.2, 18.5]


def provider_outage(incident: Incident) -> tuple[Alert, list[Deploy]]:
    deployed, outage, alert_at = pay_at(15, 48), pay_at(16, 0), pay_at(16, 7)
    for t in minutes(pay_at(15, 20), pay_at(16, 15)):
        k = int((t - outage).total_seconds() // 60) if t >= outage else None
        if k is None:
            errors, p95, provider, checkout_errors = (
                0.3 + incident.noise(0, 0.15),
                120 + incident.noise(0, 30),
                incident.noise(0, 0.4),
                0.4 + incident.noise(0, 0.1),
            )
        else:
            errors, p95 = PAY_ERRORS[k], 2300 + incident.noise(0, 200)
            provider, checkout_errors = 38 + incident.noise(0, 6), min(6.0, 0.4 + 0.8 * k) + incident.noise(0, 0.3)
        incident.metric("payments-api", "error_rate", t, errors)
        incident.metric("payments-api", "latency_p95", t, p95)
        incident.metric("payments-api", "provider_error_rate", t, provider)
        incident.metric("payments-api", "cpu", t, 25 + incident.noise(0, 8))
        incident.metric("checkout-api", "error_rate", t, checkout_errors)
        incident.metric("checkout-api", "latency_p95", t, 190 + incident.noise(0, 30) + (900 if k is not None else 0))
        incident.metric("postgres-orders", "cpu", t, 28 + incident.noise(0, 6))

        if k is None and t.minute % 2 == 0:
            ms = incident.rng.randint(110, 150)
            incident.log(
                t + timedelta(seconds=12),
                "payments-api",
                LogLevel.INFO,
                f"POST /payments 200 in {ms}ms",
                trace_id=incident.trace_id(),
                http_status="200",
            )
        if k is not None:
            incident.log(
                t + timedelta(seconds=3),
                "payments-api",
                LogLevel.WARNING,
                "Retrying charge with card provider (attempt 2/3)",
                trace_id=incident.trace_id(),
            )
            incident.log(
                t + timedelta(seconds=5),
                "payments-api",
                LogLevel.ERROR,
                "Card provider error: 503 Service Unavailable (provider=cardgate, attempt 3/3)",
                trace_id=incident.trace_id(),
            )
            ms = incident.rng.randint(2380, 2460)
            incident.log(
                t + timedelta(seconds=6),
                "payments-api",
                LogLevel.ERROR,
                f"POST /payments 502 in {ms}ms",
                trace_id=incident.trace_id(),
                http_status="502",
            )
            if t.minute % 2 == 0:
                incident.log(
                    t + timedelta(seconds=9),
                    "checkout-api",
                    LogLevel.ERROR,
                    "Payment failed for order: upstream payments-api returned 502",
                    trace_id=incident.trace_id(),
                )
            if t.minute % 3 == 0:
                ms = incident.rng.randint(130, 160)
                incident.log(
                    t + timedelta(seconds=14),
                    "payments-api",
                    LogLevel.INFO,
                    f"POST /payments 200 in {ms}ms",
                    trace_id=incident.trace_id(),
                    http_status="200",
                )

    incident.log(
        deployed - timedelta(seconds=6), "payments-api", LogLevel.INFO, "Received SIGTERM, draining in-flight requests"
    )
    incident.log(
        deployed + timedelta(seconds=5),
        "payments-api",
        LogLevel.INFO,
        "Starting payments-api v5.4.0 (receipts: wallet wording)",
    )
    alert = Alert(
        id="alrt-9034",
        service="payments-api",
        title="payments-api 5xx error rate 17.6% (threshold 5% for 3m)",
        severity=Severity.CRITICAL,
        fired_at=alert_at,
        description="HTTP 5xx responses from payments-api have been above 5% for 3 consecutive minutes.",
        labels={"env": "production", "team": "payments", "region": "eu-west-1"},
    )
    deploys = [
        deploy(
            "d-2202",
            "payments-api",
            "v5.3.1",
            pay_at(10, 0) - timedelta(days=2),
            "a.rivera",
            ChangeType.CONFIG,
            "Lower log verbosity from DEBUG to INFO",
        ),
        deploy(
            "d-2207",
            "checkout-api",
            "v2.15.3",
            pay_at(14, 30) - timedelta(days=1),
            "j.chen",
            ChangeType.CODE,
            "Show delivery estimates in the cart",
        ),
        deploy(
            "d-2210",
            "payments-api",
            "v5.4.0",
            deployed,
            "s.ito",
            ChangeType.CODE,
            "Add wallet payment wording to receipt emails",
        ),
    ]
    return alert, deploys


# ---------- orders_db_overload ----------

DB_DAY = datetime(2026, 11, 24, tzinfo=UTC)
REPORT_QUERY = (
    "SELECT o.*, i.* FROM orders o JOIN order_items i ON i.order_id = o.id "
    "WHERE o.created_at > now() - interval '365 days'"
)


def db_at(hour: int, minute: int, second: int = 0) -> datetime:
    return DB_DAY.replace(hour=hour, minute=minute, second=second)


def database_overload(incident: Incident) -> tuple[Alert, list[Deploy]]:
    deployed, batch, alert_at = db_at(1, 35), db_at(2, 0), db_at(2, 9)
    for t in minutes(db_at(1, 25), db_at(2, 15)):
        k = int((t - batch).total_seconds() // 60) if t >= batch else None
        heavy = k is not None
        ramp = min(1.0, (k + 1) / 4) if heavy else 0.0  # the load builds up over the first minutes
        incident.metric("postgres-orders", "cpu", t, 30 + incident.noise(0, 6) + ramp * 64)
        incident.metric("postgres-orders", "active_connections", t, 38 + incident.rng.randint(0, 6) + ramp * 150)
        incident.metric("checkout-api", "latency_p95", t, 190 + incident.noise(0, 25) + ramp * 2900)
        incident.metric("checkout-api", "error_rate", t, 0.3 + incident.noise(0, 0.1) + ramp * 8.4)
        incident.metric(
            "checkout-api", "db_pool_in_use", t, 20.0 if ramp >= 0.75 else 7 + incident.rng.randint(0, 3) + ramp * 10
        )
        incident.metric("checkout-api", "db_pool_waiting", t, float(min(14, 3 * k)) if heavy and ramp >= 0.75 else 0.0)
        incident.metric("checkout-api", "cpu", t, 34 + incident.noise(0, 8))
        incident.metric("orders-worker", "queue_lag_seconds", t, 2 + incident.noise(0, 1) + ramp * 95)

        if t.minute % 3 == 0 and not heavy:
            ms = incident.rng.randint(170, 210)
            incident.log(
                t + timedelta(seconds=40),
                "checkout-api",
                LogLevel.INFO,
                f"POST /orders 201 in {ms}ms",
                trace_id=incident.trace_id(),
                http_status="201",
            )
        if t.minute % 10 == 0:
            incident.log(
                t + timedelta(seconds=30),
                "postgres-orders",
                LogLevel.INFO,
                f"checkpoint complete: wrote {incident.rng.randint(800, 1600)} buffers",
            )
        if heavy:
            duration = incident.rng.randint(38000, 52000)
            incident.log(
                t + timedelta(seconds=10),
                "postgres-orders",
                LogLevel.WARNING,
                f"duration: {duration} ms  statement: {REPORT_QUERY} (application_name=sales-report)",
            )
            if ramp >= 0.75:
                incident.log(
                    t + timedelta(seconds=5),
                    "checkout-api",
                    LogLevel.ERROR,
                    "canceling statement due to statement timeout (5000ms)",
                    trace_id=incident.trace_id(),
                )
                waiting = min(14, 3 * k)
                incident.log(
                    t + timedelta(seconds=7),
                    "checkout-api",
                    LogLevel.ERROR,
                    f"Timeout acquiring DB connection after 2000ms (pool_size=20, in_use=20, waiting={waiting})",
                    trace_id=incident.trace_id(),
                )
                ms = 3000 + incident.rng.randint(1, 400)
                incident.log(
                    t + timedelta(seconds=8),
                    "checkout-api",
                    LogLevel.ERROR,
                    f"POST /orders 503 in {ms}ms",
                    trace_id=incident.trace_id(),
                    http_status="503",
                )
                incident.log(
                    t + timedelta(seconds=20),
                    "orders-worker",
                    LogLevel.WARNING,
                    f"Slow DB query: {incident.rng.randint(4200, 5200)}ms (insert order_items)",
                )
            if k is not None and k >= 6:
                incident.log(
                    t + timedelta(seconds=25),
                    "postgres-orders",
                    LogLevel.ERROR,
                    "FATAL: remaining connection slots are reserved for non-replication superuser connections",
                )

    incident.log(
        deployed + timedelta(seconds=5),
        "checkout-api",
        LogLevel.INFO,
        "Starting checkout-api v2.15.4 (workers=8, db_pool_size=20)",
    )
    incident.log(
        batch + timedelta(seconds=4),
        "postgres-orders",
        LogLevel.INFO,
        "connection authorized: user=reporting database=orders application_name=sales-report",
    )
    alert = Alert(
        id="alrt-9317",
        service="checkout-api",
        title="checkout-api p95 latency 3.1s (threshold 1s for 5m)",
        severity=Severity.HIGH,
        fired_at=alert_at,
        description="The 95th percentile latency of checkout-api has been above 1 second for 5 consecutive minutes.",
        labels={"env": "production", "team": "checkout", "region": "eu-west-1"},
    )
    deploys = [
        deploy(
            "d-2290",
            "orders-worker",
            "v3.8.1",
            db_at(11, 0) - timedelta(days=3),
            "m.okafor",
            ChangeType.CODE,
            "Evict catalog cache entries after 1 hour",
        ),
        deploy(
            "d-2296",
            "checkout-api",
            "v2.15.3",
            db_at(15, 0) - timedelta(days=3),
            "a.rivera",
            ChangeType.CONFIG,
            "Raise the HTTP client timeout to payments-api from 2s to 3s",
        ),
        deploy(
            "d-2301",
            "checkout-api",
            "v2.15.4",
            deployed,
            "j.chen",
            ChangeType.CODE,
            "Update footer links on the order confirmation page",
        ),
    ]
    return alert, deploys


BUILDERS: dict[str, tuple[int, Callable[[Incident], tuple[Alert, list[Deploy]]]]] = {
    "orders_memory_leak": (11, memory_leak),
    "payments_provider_outage": (23, provider_outage),
    "orders_db_overload": (37, database_overload),
}


def generate(name: str, out_dir: Path) -> None:
    """Write alert.json, logs.jsonl, metrics.json and deploys.json for one golden incident (expected.json and the
    runbooks are written by hand)."""
    seed, build = BUILDERS[name]
    incident = Incident(rng=random.Random(seed))  # noqa: S311 - synthetic data, not security
    alert, deploys = build(incident)
    logs = sorted(incident.logs, key=lambda line: (line.timestamp, line.service, line.message))
    metrics = [
        MetricSeries(service=service, metric=metric, unit=UNITS[metric], points=tuple(points))
        for (service, metric), points in incident.metrics.items()
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "alert.json").write_text(alert.model_dump_json(indent=2) + "\n")
    (out_dir / "logs.jsonl").write_text("".join(line.model_dump_json() + "\n" for line in logs))
    (out_dir / "metrics.json").write_text(json.dumps([s.model_dump(mode="json") for s in metrics], indent=2) + "\n")
    (out_dir / "deploys.json").write_text(json.dumps([d.model_dump(mode="json") for d in deploys], indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else SCENARIOS_DIR
    for scenario in BUILDERS:
        generate(scenario, root / scenario)
        print(f"wrote {root / scenario}")
