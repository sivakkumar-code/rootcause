"""The HTTP API: investigate incidents, follow their progress live, ask about them, and approve actions."""

from rootcause.api.app import create_app

__all__ = ["create_app"]
