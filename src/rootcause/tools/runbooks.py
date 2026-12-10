"""Runbook tools for agents: `search_runbooks` finds the relevant sections by meaning, `read_runbook` reads one."""

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from rootcause.connectors.base import RunbookSource
from rootcause.domain.models import RunbookPassage


class SearchRunbooksInput(BaseModel):
    query: str = Field(
        min_length=3,
        max_length=500,
        description="What you are looking for, in your own words, e.g. 'requests time out waiting for a database "
        "connection after a deploy raised the worker count'. Describe symptoms and suspected cause.",
    )
    limit: int = Field(default=4, ge=1, le=10, description="How many runbook sections to return.")


class ReadRunbookInput(BaseModel):
    runbook_id: str = Field(description="The runbook id, as shown by search_runbooks, e.g. 'rollback-a-deploy'.")


def _format(rank: int, passage: RunbookPassage) -> str:
    return (
        f"[{rank}] {passage.runbook_id} — {passage.title} > {passage.section}  (similarity {passage.score:.2f})\n"
        f"{passage.text}"
    )


def make_search_runbooks_tool(runbooks: RunbookSource) -> BaseTool:
    @tool(args_schema=SearchRunbooksInput)
    def search_runbooks(query: str, limit: int = 4) -> str:
        """Search the team's runbooks by meaning and return the closest sections, best match first. Each result
        names its runbook id and section. A low similarity means no runbook covers this well."""
        found = runbooks.search(query, limit=limit)
        if not found:
            return "No runbooks found."
        return f"{len(found)} runbook section(s), best match first:\n\n" + "\n\n".join(
            _format(rank, passage) for rank, passage in enumerate(found, start=1)
        )

    return search_runbooks


def make_read_runbook_tool(runbooks: RunbookSource) -> BaseTool:
    @tool(args_schema=ReadRunbookInput)
    def read_runbook(runbook_id: str) -> str:
        """Read one whole runbook by id: every section, plus the services and tags it applies to."""
        runbook = runbooks.get(runbook_id)
        return (
            f"Runbook {runbook.id}: {runbook.title}\n"
            f"Services: {', '.join(runbook.services)}\n"
            f"Tags: {', '.join(runbook.tags)}\n\n"
            f"{runbook.body}"
        )

    return read_runbook
