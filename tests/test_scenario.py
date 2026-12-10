"""The checkout_db_pool scenario: loads, tells a consistent story, and matches its generator."""

import runpy
from datetime import timedelta
from pathlib import Path

import pytest

from rootcause.domain.models import LogLevel, TimeRange
from rootcause.scenarios import Scenario, available_scenarios, load_scenario

PROJECT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = PROJECT / "src" / "rootcause" / "scenarios" / "checkout_db_pool"
GENERATOR = PROJECT / "scripts" / "generate_checkout_scenario.py"


@pytest.fixture(scope="module")
def scenario() -> Scenario:
    return load_scenario("checkout_db_pool")


@pytest.fixture(scope="module")
def incident_window(scenario: Scenario) -> TimeRange:
    fired = scenario.alert.fired_at
    return TimeRange(start=fired - timedelta(hours=1), end=fired + timedelta(minutes=8))


def test_scenario_is_listed_and_unknown_names_fail() -> None:
    assert "checkout_db_pool" in available_scenarios()
    with pytest.raises(ValueError, match="unknown scenario 'nope'; available: checkout_db_pool"):
        load_scenario("nope")


def test_alert(scenario: Scenario) -> None:
    assert scenario.alert.service == "checkout-api"
    assert scenario.alert.severity == "critical"


def test_story_order_deploy_then_errors_then_alert(scenario: Scenario, incident_window: TimeRange) -> None:
    deploy = scenario.deploys.recent(incident_window, service="checkout-api")[0]
    errors = scenario.logs.search("checkout-api", incident_window, min_level=LogLevel.ERROR, keep="earliest").lines
    assert deploy.version == "v2.14.0"
    assert deploy.deployed_at < errors[0].timestamp < scenario.alert.fired_at


def test_error_rate_was_above_threshold_for_3_minutes_before_the_alert(scenario: Scenario) -> None:
    fired = scenario.alert.fired_at
    series = scenario.metrics.query(
        "checkout-api", "error_rate", TimeRange(start=fired - timedelta(minutes=3), end=fired - timedelta(minutes=1))
    )
    assert len(series.points) == 3
    assert all(p.value > 5 for p in series.points)


def test_pool_waiting_starts_only_after_the_deploy(scenario: Scenario, incident_window: TimeRange) -> None:
    deploy = scenario.deploys.recent(incident_window, service="checkout-api")[0]
    waiting = scenario.metrics.query("checkout-api", "db_pool_waiting", incident_window)
    assert all(p.value == 0 for p in waiting.points if p.timestamp <= deploy.deployed_at)
    assert any(p.value > 0 for p in waiting.points if p.timestamp > deploy.deployed_at)


def test_red_herrings_stay_healthy(scenario: Scenario, incident_window: TimeRange) -> None:
    payments_deploys = scenario.deploys.recent(incident_window, service="payments-api")
    assert [d.version for d in payments_deploys] == ["v5.3.1"]  # a deploy that changed nothing important
    payments_errors = scenario.metrics.query("payments-api", "error_rate", incident_window)
    assert max(p.value for p in payments_errors.points) < 1
    db_connections = scenario.metrics.query("postgres-orders", "active_connections", incident_window)
    assert max(p.value for p in db_connections.points) < 100  # the database itself is far from its limits


def test_runbooks_are_loaded_in_file_order(scenario: Scenario) -> None:
    assert [r.id for r in scenario.runbooks] == [
        "database-overload",
        "db-connection-pool-exhaustion",
        "disk-full",
        "high-latency-triage",
        "memory-leak-oom",
        "payment-provider-errors",
        "queue-consumer-lag",
        "rollback-a-deploy",
        "tls-certificate-expiry",
        "upstream-dependency-latency",
    ]


def test_committed_data_matches_the_generator(tmp_path: Path) -> None:
    """If someone edits the data by hand (or changes the generator without re-running it), this fails."""
    generate = runpy.run_path(str(GENERATOR))["generate"]
    generate(tmp_path)
    for name in ["alert.json", "logs.jsonl", "metrics.json", "deploys.json"]:
        assert (tmp_path / name).read_text() == (SCENARIO_DIR / name).read_text(), f"{name} is out of date"
