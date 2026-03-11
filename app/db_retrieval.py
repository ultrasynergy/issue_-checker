"""
PostgreSQL retrieval schema: embedding (JSONB) and fts_doc columns, indexes.
Uses JSONB for embeddings so pgvector is not required. Safe to run repeatedly.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Engine


def ensure_retrieval_schema(eng: Engine) -> None:
    """Add embedding (JSONB), embedding_model, fts_doc columns and FTS index if missing."""
    if eng.dialect.name != "postgresql":
        return
    with eng.connect() as conn:
        # PostgreSQL 9.5+ ADD COLUMN IF NOT EXISTS avoids DuplicateColumn when column already exists
        conn.execute(text("ALTER TABLE issues ADD COLUMN IF NOT EXISTS embedding jsonb"))
        conn.execute(text("ALTER TABLE issues ADD COLUMN IF NOT EXISTS embedding_model varchar(64)"))
        conn.execute(text("ALTER TABLE issues ADD COLUMN IF NOT EXISTS fts_doc tsvector"))
        conn.commit()
    with eng.connect() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_issues_fts_doc ON issues USING gin(fts_doc) WHERE fts_doc IS NOT NULL"))
        conn.commit()
