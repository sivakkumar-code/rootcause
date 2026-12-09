"""Deploy tool for agents: `recent_deploys` answers "what changed?" before the alert."""

from datetime import datetime, timedelta

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from rootcause.connectors.base import DeploySource
from rootcause.domain.models import Deploy, TimeRange
from rootcause.tools.logs import shorten


class RecentDeploysInput(BaseModel):
    minutes_before_alert: int = Field(
        default=180, ge=1, le=10080, description="How far back to look, in minutes before the alert (max 7 days)."
    )
    minutes_after_alert: int = Field(
        default=5, ge=0, le=60, description="End of the window, in minutes after the alert."
    )
    service: str | None = Field(default=None, description="Only deploys of this service. Leave empty for all.")


def _relative(deployed_at: datetime, alert_time: datetime) -> str:
    """'7 min before the alert', '10h 0m before the alert', '3 min after the alert'."""
    minutes = round((alert_time - deployed_at).total_seconds() / 60)
    size = abs(minutes)
    amount = f"{size // 60}h {size % 60}m" if size >= 60 else f"{size} min"
    return f"{amount} {'before' if minutes >= 0 else 'after'} the alert"


def _format(deploy: Deploy, alert_time: datetime) -> str:
    return (
        f"{deploy.deployed_at:%Y-%m-%d %H:%M} UTC ({_relative(deploy.deployed_at, alert_time)})  "
        f"{deploy.service} {deploy.version}  [{deploy.change_type}]  by {deploy.author}  ({deploy.id})\n"
        f"    {shorten(deploy.summary)}"
    )


def make_recent_deploys_tool(deploys: DeploySource, *, alert_time: datetime) -> BaseTool:
    @tool(args_schema=RecentDeploysInput)
    def recent_deploys(
        minutes_before_alert: int = 180,
        minutes_after_alert: int = 5,
        service: str | None = None,
    ) -> str:
        """List production deploys (code, config and infrastructure changes) before the alert, newest first.
        Each shows when it happened relative to the alert, what changed, and who shipped it."""
        window = TimeRange(
            start=alert_time - timedelta(minutes=minutes_before_alert),
            end=alert_time + timedelta(minutes=minutes_after_alert),
        )
        found = deploys.recent(window, service=service)
        scope = f"service {service!r}" if service else "all services"
        span = f"{window.start:%Y-%m-%d %H:%M} to {window.end:%Y-%m-%d %H:%M} UTC"
        if not found:
            return f"No deploys found for {scope} ({span})."
        return "\n".join(
            [f"{len(found)} deploy(s) for {scope} ({span}), newest first:"] + [_format(d, alert_time) for d in found]
        )

    return recent_deploys
