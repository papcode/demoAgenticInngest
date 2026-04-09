"""
config.py — Centralised settings loaded from .env
All tools and workflows import from here; nothing reads os.environ directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────────────────────
MISTRAL_API_KEY: str = os.environ["MISTRAL_API_KEY"]
MISTRAL_CHAT_MODEL: str = "mistral-medium-latest"
MISTRAL_EMBED_MODEL: str = "mistral-embed"

# Mistral's `mistral-embed` model produces 1024-dimensional vectors.
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", 1024))

# ── Storage ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR: Path = BASE_DIR / os.getenv("UPLOAD_DIR", "uploads")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── pgVector / PostgreSQL ──────────────────────────────────────────────────────
# Provide either a full DSN or individual components.
# DSN takes precedence if set.
#   PGVECTOR_DSN=postgresql://user:pass@host:5432/dbname
#
# Individual components (used when PGVECTOR_DSN is absent):
#   PGVECTOR_HOST, PGVECTOR_PORT, PGVECTOR_USER, PGVECTOR_PASSWORD, PGVECTOR_DB
PGVECTOR_DSN: str = os.getenv(
    "PGVECTOR_DSN",
    "postgresql://{user}:{password}@{host}:{port}/{db}".format(
        user=os.getenv("PGVECTOR_USER", "postgres"),
        password=os.getenv("PGVECTOR_PASSWORD", "postgres"),
        host=os.getenv("PGVECTOR_HOST", "localhost"),
        port=os.getenv("PGVECTOR_PORT", "5432"),
        db=os.getenv("PGVECTOR_DB", "ragdb"),
    ),
)

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 100))

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", 5))
