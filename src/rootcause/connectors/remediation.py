"""A simulated remediation target: it remembers what it was asked to do and changes no real system."""

from collections.abc import Iterable
from datetime import datetime, timedelta

from rootcause.connectors.base import DeploySource, UnknownServiceError
from rootcause.domain.models import Deploy, TimeRange

DEFAULT_REPLICAS = 4


class SimulatedRemediation:
    """`RemediationTarget` over the scenario's deploy history. Versions come from the deploys; `executed` records
    every action run, in order. Nothing outside this object changes."""

    def __init__(self, deploys: Iterable[Deploy]) -> None:
        self._history: dict[str, list[str]] = {}  # service -> versions, oldest first
        for deploy in sorted(deploys, key=lambda d: d.deployed_at):
            self._history.setdefault(deploy.service, []).append(deploy.version)
        self._replicas = dict.fromkeys(self._history, DEFAULT_REPLICAS)
        self.executed: list[str] = []

    @classmethod
    def from_history(cls, deploys: DeploySource, *, until: datetime, days: int = 30) -> "SimulatedRemediation":
        """From the deploys of the `days` before `until` (e.g. the alert): what ran, and what ran before."""
        return cls(deploys.recent(TimeRange(start=until - timedelta(days=days), end=until)))

    def _versions(self, service: str) -> list[str]:
        if service not in self._history:
            raise UnknownServiceError(service, known=list(self._history))
        return self._history[service]

    def services(self) -> list[str]:
        return sorted(self._history)

    def current_version(self, service: str) -> str:
        return self._versions(service)[-1]

    def earlier_versions(self, service: str) -> list[str]:
        current = self.current_version(service)
        return list(dict.fromkeys(v for v in reversed(self._versions(service)) if v != current))

    def rollback(self, service: str, to_version: str) -> str:
        current = self.current_version(service)
        self._history[service].append(to_version)
        return self._record(f"rolled back {service} from {current} to {to_version}")

    def scale(self, service: str, replicas: int) -> str:
        self.current_version(service)  # unknown service → UnknownServiceError
        before = self._replicas[service]
        self._replicas[service] = replicas
        return self._record(f"scaled {service} from {before} to {replicas} replicas")

    def restart(self, service: str) -> str:
        self.current_version(service)  # unknown service → UnknownServiceError
        return self._record(f"restarted {service}")

    def _record(self, what: str) -> str:
        self.executed.append(what)
        return f"Simulated: {what} (no real system was changed)."
