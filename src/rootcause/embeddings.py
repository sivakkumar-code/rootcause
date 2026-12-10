"""Embeddings with a disk cache for documents.

Measured on the Gemini free tier: `gemini-embedding-2` allows 100 embed requests per minute, and every text
counts as one request, even when many texts are sent in one batch call. Indexing the runbooks embeds every
section, so without a cache each investigation would spend a third of that minute's quota on the same, unchanged
text. The cache stores each document vector under a hash of its text, in one file per embedding model, so a
changed section is embedded again and an unchanged one never is. Queries are not cached: each one is new.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from langchain_core.embeddings import Embeddings

from rootcause.logs import get_logger


class CachedEmbeddings(Embeddings):
    """Wraps an embeddings model; `embed_documents` only sends texts that aren't in the cache file yet."""

    def __init__(self, inner: Embeddings, path: Path) -> None:
        self._inner = inner
        self._path = path

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        cache = self._load()
        missing = list(dict.fromkeys(t for t in texts if _key(t) not in cache))  # each new text once, in order
        if missing:
            for text, vector in zip(missing, self._inner.embed_documents(missing), strict=True):
                cache[_key(text)] = vector
            self._save(cache)
        get_logger().info(
            "embeddings.documents", extra={"texts": len(texts), "embedded": len(missing), "cache": str(self._path)}
        )
        return [cache[_key(t)] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)

    def _load(self) -> dict[str, list[float]]:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):  # unreadable or corrupt: start again rather than fail the investigation
            get_logger().warning("embeddings.cache_unreadable", extra={"cache": str(self._path)}, exc_info=True)
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, cache: dict[str, list[float]]) -> None:
        """Write to a temporary file, then rename it: a crash mid-write never leaves a half-written cache."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self._path.parent, prefix=self._path.name, suffix=".tmp")
        with os.fdopen(handle, "w") as file:
            json.dump(cache, file)
        Path(temporary).replace(self._path)


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cache_file_name(model: str) -> str:
    """One cache file per embedding model, e.g. "embeddings-google_genai-gemini-embedding-2.json".

    Vectors from different models can't be mixed, so a model change starts a new file.
    """
    safe = "".join(c if c.isalnum() or c in "._-" else "-" for c in model)
    return f"embeddings-{safe}.json"
