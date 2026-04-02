"""
tools/vector_store_writer.py — Tool 5: Vector Store Writer

Responsibility:
    Upsert embedded chunks into a ChromaDB collection.  Each namespace maps to
    one Chroma collection, making multi-document / multi-tenant setups trivial.

    The module exposes a thin ``VectorStore`` class so the provider can be
    swapped (e.g. Qdrant, Weaviate) with minimal changes to the rest of the code.

Independently testable:
    store = VectorStore(namespace="test")
    store.upsert(embedded_chunks)
    results = store.query(vector, top_k=3)
"""

import logging

import chromadb
from chromadb.config import Settings

import config

logger = logging.getLogger(__name__)


# ── Vector Store abstraction ──────────────────────────────────────────────────

class VectorStore:
    """
    Thin wrapper around a ChromaDB persistent client.

    One ``VectorStore`` instance = one ChromaDB collection = one namespace.
    """

    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self._client = chromadb.PersistentClient(
            path=str(config.CHROMA_PERSIST_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=_safe_collection_name(namespace),
            metadata={"hnsw:space": "cosine"},
        )
        logger.debug(
            "[VectorStore] Opened collection '%s' in %s",
            self._collection.name,
            config.CHROMA_PERSIST_DIR,
        )

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert(self, embedded_chunks: list[dict]) -> int:
        """
        Insert or update chunks in the collection.

        Args:
            embedded_chunks: List of dicts with at least:
                             ``chunk_id``, ``text``, ``embedding``, ``metadata``.

        Returns:
            Number of chunks upserted.
        """
        if not embedded_chunks:
            logger.warning("[VectorStore] upsert called with empty list — skipping")
            return 0

        ids = [c["chunk_id"] for c in embedded_chunks]
        texts = [c["text"] for c in embedded_chunks]
        embeddings = [c["embedding"] for c in embedded_chunks]
        metadatas = [c.get("metadata", {}) for c in embedded_chunks]

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info(
            "[VectorStore] Upserted %d chunks into collection '%s'",
            len(ids),
            self._collection.name,
        )
        return len(ids)

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_vector: list[float],
        top_k: int | None = None,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Retrieve the top-k most similar chunks.

        Args:
            query_vector: Embedding of the query.
            top_k:        Number of results (defaults to config.TOP_K).
            where:        Optional Chroma metadata filter dict.

        Returns:
            List of dicts, each containing ``chunk_id``, ``text``,
            ``distance``, and ``metadata``.
        """
        k = top_k or config.TOP_K

        kwargs: dict = {
            "query_embeddings": [query_vector],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        hits = []
        for chunk_id, text, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "distance": dist,
                    "metadata": meta,
                }
            )

        logger.info(
            "[VectorStore] Query returned %d hits from collection '%s'",
            len(hits),
            self._collection.name,
        )
        return hits

    def count(self) -> int:
        return self._collection.count()


# ── Public ingestion tool ─────────────────────────────────────────────────────

def write_to_vector_store(
    embedded_chunks: list[dict],
    *,
    file_id: str = "",
    namespace: str = "default",
) -> dict:
    """
    Tool 5 entry point — called by the Inngest ingestion pipeline step.

    Args:
        embedded_chunks: Output of Tool 4 (EmbeddingGenerator).
        file_id:         Correlation ID for logging.
        namespace:       Target collection namespace.

    Returns:
        {
            "file_id":     str,
            "namespace":   str,
            "chunks_stored": int,
            "collection":  str,
        }
    """
    logger.info(
        "[VectorStoreWriter] Starting | file_id=%s | n_chunks=%d | namespace=%s",
        file_id,
        len(embedded_chunks),
        namespace,
    )

    store = VectorStore(namespace=namespace)
    n = store.upsert(embedded_chunks)

    result = {
        "file_id": file_id,
        "namespace": namespace,
        "chunks_stored": n,
        "collection": _safe_collection_name(namespace),
    }

    logger.info(
        "[VectorStoreWriter] Done | file_id=%s | stored=%d", file_id, n
    )
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_collection_name(name: str) -> str:
    """Chroma collection names must be 3-63 chars, alphanumeric + hyphens."""
    safe = "".join(c if c.isalnum() or c == "-" else "-" for c in name.lower())
    safe = safe.strip("-")
    return (safe or "default")[:63] or "default"
