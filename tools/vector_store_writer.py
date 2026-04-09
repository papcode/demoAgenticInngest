"""
tools/vector_store_writer.py — Tool 5: Vector Store Writer (pgvector backend)

Responsibility:
    Upsert embedded chunks into a PostgreSQL table with the pgvector extension.
    Each namespace is stored as a value in the ``namespace`` column, so a single
    table serves multiple document collections / tenants.

    The module exposes a thin ``VectorStore`` class so the provider can be
    swapped with minimal changes to the rest of the code.

Schema (auto-created on first use):
    CREATE TABLE IF NOT EXISTS documents (
        chunk_id    TEXT PRIMARY KEY,
        namespace   TEXT NOT NULL,
        text        TEXT NOT NULL,
        embedding   vector(<EMBEDDING_DIM>),
        metadata    JSONB DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS documents_embedding_idx
        ON documents USING ivfflat (embedding vector_cosine_ops);

Independently testable:
    store = VectorStore(namespace="test")
    store.upsert(embedded_chunks)
    results = store.query(vector, top_k=3)
"""

import json
import logging

import psycopg2
import psycopg2.extras
from psycopg2.extensions import register_adapter, AsIs

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Register the pgvector list → vector adapter so psycopg2 sends the right type
# ---------------------------------------------------------------------------

def _adapt_list_to_vector(lst):
    """Convert a Python list of floats to a pgvector-compatible literal."""
    return AsIs(f"'{lst}'::vector")


register_adapter(list, _adapt_list_to_vector)


# ── Schema DDL ─────────────────────────────────────────────────────────────────

_CREATE_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector;"

_CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS documents (
    chunk_id  TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    text      TEXT NOT NULL,
    embedding vector({config.EMBEDDING_DIM}),
    metadata  JSONB DEFAULT '{{}}'::jsonb
);
"""

_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
"""

_CREATE_NS_INDEX = """
CREATE INDEX IF NOT EXISTS documents_namespace_idx
    ON documents (namespace);
"""


# ── Connection helper ──────────────────────────────────────────────────────────

def _get_conn():
    """Open a new psycopg2 connection using the DSN from config."""
    return psycopg2.connect(config.PGVECTOR_DSN)


def _ensure_schema(conn) -> None:
    """Idempotently create the pgvector extension + documents table + indices."""
    with conn.cursor() as cur:
        cur.execute(_CREATE_EXTENSION)
        cur.execute(_CREATE_TABLE)
        cur.execute(_CREATE_INDEX)
        cur.execute(_CREATE_NS_INDEX)
    conn.commit()


# ── Vector Store abstraction ───────────────────────────────────────────────────

class VectorStore:
    """
    Thin wrapper around a PostgreSQL/pgvector connection.

    One ``VectorStore`` instance = one namespace inside the ``documents`` table.
    """

    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self._conn = _get_conn()
        _ensure_schema(self._conn)
        logger.debug("[VectorStore] Connected | namespace=%s", namespace)

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert(self, embedded_chunks: list[dict]) -> int:
        """
        Insert or update chunks in the documents table.

        Args:
            embedded_chunks: List of dicts with at least:
                             ``chunk_id``, ``text``, ``embedding``, ``metadata``.

        Returns:
            Number of chunks upserted.
        """
        if not embedded_chunks:
            logger.warning("[VectorStore] upsert called with empty list — skipping")
            return 0

        rows = [
            (
                c["chunk_id"],
                self.namespace,
                c["text"],
                c["embedding"],
                json.dumps(c.get("metadata", {})),
            )
            for c in embedded_chunks
        ]

        upsert_sql = """
            INSERT INTO documents (chunk_id, namespace, text, embedding, metadata)
            VALUES %s
            ON CONFLICT (chunk_id) DO UPDATE
                SET namespace = EXCLUDED.namespace,
                    text      = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    metadata  = EXCLUDED.metadata;
        """

        with self._conn.cursor() as cur:
            psycopg2.extras.execute_values(cur, upsert_sql, rows, template=None)
        self._conn.commit()

        logger.info(
            "[VectorStore] Upserted %d chunks | namespace=%s",
            len(rows),
            self.namespace,
        )
        return len(rows)

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_vector: list[float],
        top_k: int | None = None,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Retrieve the top-k most similar chunks using cosine distance.

        Args:
            query_vector: Embedding of the query.
            top_k:        Number of results (defaults to config.TOP_K).
            where:        Optional dict for metadata filtering (JSONB containment).
                          Example: {"file_id": "abc123"}

        Returns:
            List of dicts: {chunk_id, text, distance, metadata}.
        """
        k = top_k or config.TOP_K

        if where:
            sql = """
                SELECT
                    chunk_id,
                    text,
                    embedding <=> %s::vector AS distance,
                    metadata
                FROM documents
                WHERE namespace = %s
                  AND metadata @> %s::jsonb
                ORDER BY distance
                LIMIT %s;
            """
            params = [query_vector, self.namespace, json.dumps(where), k]
        else:
            sql = """
                SELECT
                    chunk_id,
                    text,
                    embedding <=> %s::vector AS distance,
                    metadata
                FROM documents
                WHERE namespace = %s
                ORDER BY distance
                LIMIT %s;
            """
            params = [query_vector, self.namespace, k]

        with self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        hits = [
            {
                "chunk_id": row["chunk_id"],
                "text":     row["text"],
                "distance": float(row["distance"]),
                "metadata": (
                    row["metadata"]
                    if isinstance(row["metadata"], dict)
                    else json.loads(row["metadata"])
                ),
            }
            for row in rows
        ]

        logger.info(
            "[VectorStore] Query returned %d hits | namespace=%s",
            len(hits),
            self.namespace,
        )
        return hits

    def count(self) -> int:
        """Return number of chunks stored for this namespace."""
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM documents WHERE namespace = %s;",
                (self.namespace,),
            )
            return cur.fetchone()[0]

    def close(self) -> None:
        """Explicitly close the underlying DB connection."""
        try:
            self._conn.close()
        except Exception:
            pass


# ── Public ingestion tool ──────────────────────────────────────────────────────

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
            "file_id":       str,
            "namespace":     str,
            "chunks_stored": int,
            "table":         str,
        }
    """
    logger.info(
        "[VectorStoreWriter] Starting | file_id=%s | n_chunks=%d | namespace=%s",
        file_id,
        len(embedded_chunks),
        namespace,
    )

    store = VectorStore(namespace=namespace)
    try:
        n = store.upsert(embedded_chunks)
    finally:
        store.close()

    result = {
        "file_id":       file_id,
        "namespace":     namespace,
        "chunks_stored": n,
        "table":         "documents",
    }

    logger.info(
        "[VectorStoreWriter] Done | file_id=%s | stored=%d", file_id, n
    )
    return result
