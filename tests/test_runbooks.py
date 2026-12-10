"""Runbooks: loading and splitting, search by meaning, the embeddings cache, the tools and the Runbook Expert.

Search tests use WordEmbeddings (tests/fakes.py): vectors count a few vocabulary words, so rankings are
predictable without a network. How well the real Gemini embeddings retrieve was measured separately.
"""

import json
import re
import threading
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from fakes import FAST_RETRIES, ScriptedChatModel, WordEmbeddings, tool_call
from rootcause.agents import RUNBOOK_EXPERT_PROMPT, alert_to_message, consult_runbooks
from rootcause.config import MissingAPIKeyError, Settings
from rootcause.connectors import UnknownRunbookError
from rootcause.connectors.runbooks import (
    WHOLE_RUNBOOK,
    EmbeddingRunbookSource,
    runbook_from_markdown,
    split_runbook,
)
from rootcause.domain.models import Runbook, RunbookPassage
from rootcause.embeddings import CachedEmbeddings, cache_file_name
from rootcause.llm import build_embeddings
from rootcause.scenarios import load_scenario
from rootcause.tools.runbooks import make_read_runbook_tool, make_search_runbooks_tool

POOL = Runbook(
    id="pool",
    title="Connection pool exhaustion",
    services=("api",),
    tags=("database",),
    body="# Connection pool exhaustion\n\n## Symptoms\nRequests wait for a pool connection.\n\n"
    "## Remediation\n1. Rollback the deploy that raised concurrency.\n",
)
DISK = Runbook(id="disk", title="Disk full", services=("db",), tags=("disk",), body="## Symptoms\nThe disk is full.")
NO_HEADINGS = Runbook(id="plain", title="Plain", services=(), tags=(), body="Just restart it.")


# ---------- loading and splitting ----------


def test_runbook_from_markdown() -> None:
    parsed = runbook_from_markdown(
        '+++\nid = "pool"\ntitle = "Pool"\nservices = ["api"]\ntags = ["database"]\n+++\n\n# Pool\nWait.\n'
    )
    assert (parsed.id, parsed.services, parsed.tags, parsed.body) == ("pool", ("api",), ("database",), "# Pool\nWait.")


def test_runbook_without_front_matter_is_rejected() -> None:
    with pytest.raises(ValueError, match="TOML front matter"):
        runbook_from_markdown("# just markdown\n")


def test_a_runbook_splits_into_its_sections_without_the_title() -> None:
    assert split_runbook(POOL) == [
        ("Symptoms", "Requests wait for a pool connection."),
        ("Remediation", "1. Rollback the deploy that raised concurrency."),
    ]


def test_empty_sections_are_skipped_and_a_runbook_without_headings_is_one_section() -> None:
    empty = Runbook(id="e", title="E", services=(), tags=(), body="## Empty\n\n## Full\ntext")
    assert split_runbook(empty) == [("Full", "text")]
    assert split_runbook(NO_HEADINGS) == [(WHOLE_RUNBOOK, "Just restart it.")]


def test_every_scenario_runbook_has_sections_and_links_only_to_runbooks_that_exist() -> None:
    runbooks = load_scenario("checkout_db_pool").runbooks
    ids = {r.id for r in runbooks}
    assert len(ids) == len(runbooks) == 10
    for runbook in runbooks:
        assert len(split_runbook(runbook)) >= 2, runbook.id
        for linked in re.findall(r"see (?:runbook\s+)?`([a-z0-9-]+)`", runbook.body):
            assert linked in ids, f"{runbook.id} links to unknown runbook {linked}"


# ---------- search ----------


def test_search_returns_the_closest_sections_first() -> None:
    source = EmbeddingRunbookSource([POOL, DISK], WordEmbeddings())

    found = source.search("connection pool")

    assert found[0] == RunbookPassage(
        runbook_id="pool",
        title="Connection pool exhaustion",
        section="Symptoms",
        text="Requests wait for a pool connection.",
        score=found[0].score,
    )
    assert [(p.runbook_id, p.section) for p in found] == [
        ("pool", "Symptoms"),
        ("pool", "Remediation"),
        ("disk", "Symptoms"),
    ]
    assert found[0].score > found[-1].score
    assert [p.runbook_id for p in source.search("disk")][:1] == ["disk"]
    assert len(source.search("connection pool", limit=1)) == 1


def test_the_index_is_built_on_the_first_search_once_with_title_and_heading() -> None:
    embeddings = WordEmbeddings()
    source = EmbeddingRunbookSource([POOL, DISK], embeddings)
    assert embeddings.document_calls == []  # creating the source costs nothing

    source.search("pool")
    source.search("disk")

    assert embeddings.document_calls == [
        [
            "Connection pool exhaustion — Symptoms\nRequests wait for a pool connection.",
            "Connection pool exhaustion — Remediation\n1. Rollback the deploy that raised concurrency.",
            "Disk full — Symptoms\nThe disk is full.",
        ]
    ]
    assert embeddings.query_calls == ["pool", "disk"]


class FailingOnceEmbeddings(WordEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.document_calls:
            self.document_calls.append([])
            raise RuntimeError("embedding service unavailable")
        return super().embed_documents(texts)


def test_a_failed_index_build_is_tried_again_on_the_next_search() -> None:
    source = EmbeddingRunbookSource([POOL], FailingOnceEmbeddings())
    with pytest.raises(RuntimeError, match="embedding service unavailable"):
        source.search("pool")
    assert source.search("pool")[0].runbook_id == "pool"  # no half-built index was kept


class SlowEmbeddings(WordEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.release.wait(timeout=5)
        return super().embed_documents(texts)


def test_parallel_searches_build_the_index_once() -> None:
    embeddings = SlowEmbeddings()
    source = EmbeddingRunbookSource([POOL, DISK], embeddings)
    threads = [threading.Thread(target=source.search, args=("pool",)) for _ in range(4)]
    for thread in threads:
        thread.start()
    embeddings.release.set()
    for thread in threads:
        thread.join(timeout=5)
    assert len(embeddings.document_calls) == 1
    assert len(embeddings.query_calls) == 4


def test_bad_search_arguments_are_rejected() -> None:
    source = EmbeddingRunbookSource([POOL], WordEmbeddings())
    with pytest.raises(ValueError, match="limit must be at least 1"):
        source.search("pool", limit=0)
    with pytest.raises(ValueError, match="query must not be empty"):
        source.search("   ")


def test_get_a_runbook_and_an_unknown_id_lists_the_known_ones() -> None:
    source = EmbeddingRunbookSource([POOL, DISK], WordEmbeddings())
    assert source.get("disk") == DISK
    with pytest.raises(UnknownRunbookError, match="unknown runbook 'nope'; known runbooks: disk, pool"):
        source.get("nope")


# ---------- embeddings cache ----------


def test_cached_documents_are_not_embedded_again(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "embeddings.json"
    first = WordEmbeddings()
    vectors = CachedEmbeddings(first, path).embed_documents(["pool", "disk"])

    second = WordEmbeddings()
    assert CachedEmbeddings(second, path).embed_documents(["disk", "pool"]) == [vectors[1], vectors[0]]

    assert first.document_calls == [["pool", "disk"]]
    assert second.document_calls == []  # everything came from the file


def test_only_new_texts_are_embedded_and_each_once(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.json"
    CachedEmbeddings(WordEmbeddings(), path).embed_documents(["pool"])
    inner = WordEmbeddings()

    CachedEmbeddings(inner, path).embed_documents(["pool", "disk", "memory", "disk"])

    assert inner.document_calls == [["disk", "memory"]]


@pytest.mark.parametrize("content", ["not json", "[1, 2]"])
def test_an_unreadable_cache_is_rebuilt(tmp_path: Path, content: str) -> None:
    path = tmp_path / "embeddings.json"
    path.write_text(content)
    inner = WordEmbeddings()

    CachedEmbeddings(inner, path).embed_documents(["pool"])

    assert inner.document_calls == [["pool"]]
    assert list(json.loads(path.read_text())) == [_sha256("pool")]  # rewritten as a valid cache


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_queries_are_not_cached(tmp_path: Path) -> None:
    inner = WordEmbeddings()
    cached = CachedEmbeddings(inner, tmp_path / "embeddings.json")
    assert cached.embed_query("pool") == cached.embed_query("pool")
    assert inner.query_calls == ["pool", "pool"]
    assert not (tmp_path / "embeddings.json").exists()


def test_one_cache_file_per_embedding_model() -> None:
    assert cache_file_name("google_genai:gemini-embedding-2") == "embeddings-google_genai-gemini-embedding-2.json"


# ---------- building the embeddings model ----------


def test_gemini_embeddings_get_a_timeout_retries_and_a_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")  # a fake key: building the client makes no network call
    monkeypatch.setenv("ROOTCAUSE_CACHE_DIR", str(tmp_path))

    embeddings = build_embeddings(Settings())

    assert isinstance(embeddings, CachedEmbeddings)
    inner = embeddings._inner
    assert isinstance(inner, GoogleGenerativeAIEmbeddings)
    assert inner.model == "gemini-embedding-2"
    options = inner.client._api_client._http_options  # google-genai keeps them here (checked in version 3.8)
    assert options.timeout == 60_000  # milliseconds
    assert options.retry_options is not None
    assert (options.retry_options.attempts, options.retry_options.initial_delay, options.retry_options.max_delay) == (
        4,
        5,
        30,
    )
    assert embeddings._path == tmp_path / "embeddings-google_genai-gemini-embedding-2.json"


def test_gemini_embeddings_need_the_google_key() -> None:
    with pytest.raises(MissingAPIKeyError, match="GOOGLE_API_KEY is not set"):
        build_embeddings(Settings())


def test_other_embedding_models_are_passed_to_langchain(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_init_embeddings(model: str) -> WordEmbeddings:
        calls.append(model)
        return WordEmbeddings()

    monkeypatch.setattr("rootcause.llm.init_embeddings", fake_init_embeddings)
    monkeypatch.setenv("ROOTCAUSE_EMBEDDING_MODEL", "ollama:nomic-embed-text")

    build_embeddings(Settings())

    assert calls == ["ollama:nomic-embed-text"]


# ---------- tools ----------


def test_search_runbooks_tool_lists_sections_with_their_runbook_and_similarity() -> None:
    tool = make_search_runbooks_tool(EmbeddingRunbookSource([POOL, DISK], WordEmbeddings()))

    text = tool.invoke({"query": "disk", "limit": 1})

    assert text == (
        "1 runbook section(s), best match first:\n\n"
        "[1] disk — Disk full > Symptoms  (similarity 1.00)\nThe disk is full."
    )


class EmptySource:
    def search(self, query: str, *, limit: int = 4) -> list[RunbookPassage]:
        return []

    def get(self, runbook_id: str) -> Runbook:
        raise UnknownRunbookError(runbook_id, known=[])


def test_search_runbooks_tool_with_no_results() -> None:
    assert make_search_runbooks_tool(EmptySource()).invoke({"query": "anything"}) == "No runbooks found."


def test_read_runbook_tool_returns_the_whole_runbook() -> None:
    tool = make_read_runbook_tool(EmbeddingRunbookSource([DISK], WordEmbeddings()))
    assert tool.invoke({"runbook_id": "disk"}) == (
        "Runbook disk: Disk full\nServices: db\nTags: disk\n\n## Symptoms\nThe disk is full."
    )


# ---------- the Runbook Expert ----------


def test_runbook_expert_searches_reads_and_answers_from_the_runbooks() -> None:
    scenario = load_scenario("checkout_db_pool")
    source = EmbeddingRunbookSource(scenario.runbooks, WordEmbeddings())
    model = ScriptedChatModel(
        [
            tool_call("search_runbooks", "s1", query="requests wait for a database connection pool"),
            tool_call("read_runbook", "s2", runbook_id="nope"),  # a wrong id comes back as an error message
            AIMessage("Summary: follow db-connection-pool-exhaustion, then rollback-a-deploy."),
        ]
    )

    result = consult_runbooks(
        model, source, scenario.alert, question="Pool is full after a deploy. What do we do?", resilience=FAST_RETRIES
    )

    assert model.bound_tools == ["search_runbooks", "read_runbook"]
    system, asked = model.received[0][:2]
    assert isinstance(system, SystemMessage)
    assert system.text == RUNBOOK_EXPERT_PROMPT
    assert asked.text == (
        alert_to_message(scenario.alert)
        + "\n\nQuestion from the Incident Commander: Pool is full after a deploy. What do we do?"
    )
    search, read = (m for m in result.messages if isinstance(m, ToolMessage))
    assert search.text.startswith("4 runbook section(s), best match first:\n\n[1] ")
    assert "db-connection-pool-exhaustion — Database connection pool exhaustion >" in search.text  # ranking: fake's
    assert "unknown runbook 'nope'; known runbooks: database-overload, db-connection-pool-exhaustion" in read.text
    assert result.answer == "Summary: follow db-connection-pool-exhaustion, then rollback-a-deploy."
