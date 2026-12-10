"""Runbook search by meaning (embeddings), over runbooks split into their `## ` sections.

Why embeddings: measured on 11 questions worded differently from the runbooks (e.g. "the volume ran out of room"
for the disk-full runbook), keyword search found the right runbook first for 3, embeddings for 10.

Why sections: a question is usually about one part of a runbook (symptoms, checks, remediation), so the search
returns that part, and the agent reads the whole runbook only when it needs it. Each section is embedded together
with its runbook title and heading, because a section alone ("1. Roll back the deploy…") loses what it is about.
"""

import re
import threading
import tomllib
from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from rootcause.connectors.base import UnknownRunbookError
from rootcause.domain.models import Runbook, RunbookPassage

_FRONT_MATTER = re.compile(r"\A\+\+\+\n(?P<meta>.*?)\n\+\+\+\n(?P<body>.*)\Z", re.DOTALL)
_SECTION = re.compile(r"(?m)^## +(?P<heading>.+?) *$")
WHOLE_RUNBOOK = "(whole runbook)"  # the section name for a runbook with no "## " headings


def runbook_from_markdown(text: str) -> Runbook:
    """Parse a runbook file: TOML front matter between `+++` lines, then the Markdown body."""
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise ValueError("runbook must start with TOML front matter between '+++' lines")
    meta = tomllib.loads(match["meta"])
    return Runbook.model_validate({**meta, "body": match["body"].strip()})


def split_runbook(runbook: Runbook) -> list[tuple[str, str]]:
    """The runbook's sections as (heading, text). Text before the first `## ` heading (the `# title`) is dropped."""
    headings = list(_SECTION.finditer(runbook.body))
    if not headings:
        return [(WHOLE_RUNBOOK, runbook.body.strip())]
    sections = []
    for match, following in zip(headings, [*headings[1:], None], strict=True):
        end = following.start() if following else len(runbook.body)
        text = runbook.body[match.end() : end].strip()
        if text:
            sections.append((match["heading"], text))
    return sections


class EmbeddingRunbookSource:
    """`RunbookSource` that searches runbook sections by meaning.

    The index is built on the first search, not when the source is created: an investigation that never searches
    runbooks costs no embedding requests, and a failure to embed affects only the search that needs it (the agent
    gets an error message), not the start of every investigation. A lock makes sure parallel searches build it once.
    """

    def __init__(self, runbooks: Iterable[Runbook], embeddings: Embeddings) -> None:
        self._runbooks = {r.id: r for r in runbooks}
        self._embeddings = embeddings
        self._store: InMemoryVectorStore | None = None
        self._lock = threading.Lock()

    def get(self, runbook_id: str) -> Runbook:
        try:
            return self._runbooks[runbook_id]
        except KeyError:
            raise UnknownRunbookError(runbook_id, known=sorted(self._runbooks)) from None

    def search(self, query: str, *, limit: int = 4) -> list[RunbookPassage]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip():
            raise ValueError("query must not be empty")
        found = self._index().similarity_search_with_score(query, k=limit)
        return [
            RunbookPassage(
                runbook_id=doc.metadata["runbook_id"],
                title=doc.metadata["title"],
                section=doc.metadata["section"],
                text=doc.metadata["text"],
                score=round(score, 3),
            )
            for doc, score in found
        ]

    def _index(self) -> InMemoryVectorStore:
        with self._lock:
            if self._store is None:
                store = InMemoryVectorStore(self._embeddings)
                store.add_documents(
                    [
                        Document(
                            page_content=f"{runbook.title} — {heading}\n{text}",  # what gets embedded
                            metadata={
                                "runbook_id": runbook.id,
                                "title": runbook.title,
                                "section": heading,
                                "text": text,
                            },
                        )
                        for runbook in self._runbooks.values()
                        for heading, text in split_runbook(runbook)
                    ]
                )
                self._store = store  # only after every section was embedded: a failure leaves no half-built index
            return self._store
