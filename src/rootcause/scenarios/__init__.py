"""Synthetic incidents: a fired alert plus the logs, metrics and deploys around it, and the team's runbooks.

Each scenario is a folder inside this package:
    alert.json      the alert that starts the investigation
    logs.jsonl      one LogLine per line
    metrics.json    a list of MetricSeries
    deploys.json    a list of Deploy
    expected.json   the golden answer the evals grade against (step 15)
The runbooks belong to the team, not to one incident: every scenario uses the same ones, in runbooks/*.md (TOML
front matter, then Markdown).
"""

from dataclasses import dataclass
from importlib import resources

from pydantic import TypeAdapter

from rootcause.connectors.base import DeploySource, LogSource, MetricSource
from rootcause.connectors.fixtures import (
    FixtureDeploySource,
    FixtureLogSource,
    FixtureMetricSource,
)
from rootcause.connectors.remediation import SimulatedRemediation
from rootcause.connectors.runbooks import runbook_from_markdown
from rootcause.domain.models import Alert, Deploy, LogLine, MetricSeries, Runbook

_ROOT = resources.files(__name__)
_METRICS = TypeAdapter(list[MetricSeries])
_DEPLOYS = TypeAdapter(list[Deploy])


@dataclass(frozen=True)
class Scenario:
    """An incident to investigate. The sources are typed as interfaces, so agents never see fixture classes.

    `runbooks` are the documents themselves: searching them needs an embeddings model, so the search index
    (`EmbeddingRunbookSource`) is built by whoever runs the investigation.
    """

    name: str
    alert: Alert
    logs: LogSource
    metrics: MetricSource
    deploys: DeploySource
    runbooks: tuple[Runbook, ...]

    def remediation(self) -> SimulatedRemediation:
        """Where approved actions run for this incident: a simulation of its services (versions from the deploy
        history of the 30 days before the alert). No real system is ever changed."""
        return SimulatedRemediation.from_history(self.deploys, until=self.alert.fired_at)


def available_scenarios() -> list[str]:
    return sorted(p.name for p in _ROOT.iterdir() if p.is_dir() and (p / "alert.json").is_file())


def load_scenario(name: str) -> Scenario:
    if name not in available_scenarios():
        raise ValueError(f"unknown scenario {name!r}; available: {', '.join(available_scenarios())}")
    folder = _ROOT / name
    logs = [LogLine.model_validate_json(line) for line in (folder / "logs.jsonl").read_text().splitlines() if line]
    runbook_files = sorted((p for p in (_ROOT / "runbooks").iterdir() if p.name.endswith(".md")), key=lambda p: p.name)
    return Scenario(
        name=name,
        alert=Alert.model_validate_json((folder / "alert.json").read_text()),
        logs=FixtureLogSource(logs),
        metrics=FixtureMetricSource(_METRICS.validate_json((folder / "metrics.json").read_text())),
        deploys=FixtureDeploySource(_DEPLOYS.validate_json((folder / "deploys.json").read_text())),
        runbooks=tuple(runbook_from_markdown(p.read_text()) for p in runbook_files),
    )
