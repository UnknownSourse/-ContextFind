"""SQLite database management for documents, passages, search history, and settings."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import config


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thread-safe SQLite repository for ContextFind metadata."""

    def __init__(self, db_path: Path = config.DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and automatic commit/rollback."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and default settings if they do not exist."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'processing',
                    error_message TEXT,
                    passage_count INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER,
                    chunk_size INTEGER NOT NULL DEFAULT 300,
                    chunk_overlap INTEGER NOT NULL DEFAULT 50,
                    uploaded_at TEXT NOT NULL,
                    indexed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    passage_number INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_passages_document_id
                    ON passages(document_id);

                CREATE TABLE IF NOT EXISTS search_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    min_similarity REAL NOT NULL,
                    result_count INTEGER NOT NULL,
                    top_score REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

            defaults = {
                "top_k": str(config.DEFAULT_TOP_K),
                "min_similarity": str(config.DEFAULT_MIN_SIMILARITY),
                "chunk_size": str(config.DEFAULT_CHUNK_SIZE),
                "chunk_overlap": str(config.DEFAULT_CHUNK_OVERLAP),
            }
            for key, value in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?);",
                    (key, value),
                )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        """Return persisted search and chunking settings."""
        with self.connection() as conn:
            rows = conn.execute("SELECT key, value FROM settings;").fetchall()
        raw = {row["key"]: row["value"] for row in rows}
        return {
            "top_k": int(raw.get("top_k", config.DEFAULT_TOP_K)),
            "min_similarity": float(raw.get("min_similarity", config.DEFAULT_MIN_SIMILARITY)),
            "chunk_size": int(raw.get("chunk_size", config.DEFAULT_CHUNK_SIZE)),
            "chunk_overlap": int(raw.get("chunk_overlap", config.DEFAULT_CHUNK_OVERLAP)),
        }

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Update allowed settings keys and return the updated settings."""
        allowed = {"top_k", "min_similarity", "chunk_size", "chunk_overlap"}
        with self.connection() as conn:
            for key, value in updates.items():
                if key in allowed:
                    conn.execute(
                        """
                        INSERT INTO settings (key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                        """,
                        (key, str(value)),
                    )
        return self.get_settings()

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def get_document_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        """Fetch a document record by its SHA-256 content hash."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?;",
                (file_hash,),
            ).fetchone()
        return dict(row) if row else None

    def get_document(self, doc_id: int) -> Optional[dict[str, Any]]:
        """Fetch a document record by primary key ID."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?;",
                (doc_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all documents ordered newest first."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY id DESC;"
            ).fetchall()
        return [dict(row) for row in rows]

    def create_document(
        self,
        filename: str,
        stored_filename: str,
        file_path: str,
        file_type: str,
        file_size: int,
        file_hash: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> int:
        """Insert a new document in processing state and return its ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    filename, stored_filename, file_path, file_type,
                    file_size, file_hash, status, chunk_size, chunk_overlap, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'processing', ?, ?, ?);
                """,
                (
                    filename,
                    stored_filename,
                    file_path,
                    file_type,
                    file_size,
                    file_hash,
                    chunk_size,
                    chunk_overlap,
                    utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def mark_document_indexed(
        self,
        doc_id: int,
        passage_count: int,
        page_count: Optional[int],
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        """Update document status to indexed with passage and page counts."""
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'indexed',
                    error_message = NULL,
                    passage_count = ?,
                    page_count = ?,
                    chunk_size = ?,
                    chunk_overlap = ?,
                    indexed_at = ?
                WHERE id = ?;
                """,
                (passage_count, page_count, chunk_size, chunk_overlap, utc_now_iso(), doc_id),
            )

    def mark_document_error(self, doc_id: int, error_message: str) -> None:
        """Record an extraction or indexing failure for a document."""
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'error',
                    error_message = ?,
                    passage_count = 0
                WHERE id = ?;
                """,
                (error_message, doc_id),
            )

    def delete_document(self, doc_id: int) -> Optional[dict[str, Any]]:
        """Delete a document (cascading passages) and return the deleted record."""
        doc = self.get_document(doc_id)
        if not doc:
            return None
        with self.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?;", (doc_id,))
        return doc

    # ------------------------------------------------------------------
    # Passages
    # ------------------------------------------------------------------

    def get_passage_ids_for_document(self, doc_id: int) -> list[int]:
        """Return all passage IDs belonging to a document."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM passages WHERE document_id = ? ORDER BY id ASC;",
                (doc_id,),
            ).fetchall()
        return [int(row["id"]) for row in rows]

    def replace_passages(
        self, doc_id: int, chunks: list[dict[str, Any]]
    ) -> list[int]:
        """Replace all passages for a document and return their newly inserted IDs."""
        with self.connection() as conn:
            conn.execute("DELETE FROM passages WHERE document_id = ?;", (doc_id,))
            inserted_ids: list[int] = []
            for chunk in chunks:
                cursor = conn.execute(
                    """
                    INSERT INTO passages (document_id, passage_number, page_number, text, word_count)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        doc_id,
                        chunk["passage_number"],
                        chunk.get("page_number"),
                        chunk["text"],
                        chunk["word_count"],
                    ),
                )
                inserted_ids.append(int(cursor.lastrowid))
        return inserted_ids

    def get_passages_by_ids(self, passage_ids: list[int]) -> dict[int, dict[str, Any]]:
        """Fetch passages joined with their document metadata, keyed by passage ID."""
        if not passage_ids:
            return {}
        placeholders = ",".join("?" for _ in passage_ids)
        query = f"""
            SELECT
                p.id AS passage_id,
                p.document_id,
                p.passage_number,
                p.page_number,
                p.text,
                p.word_count,
                d.filename,
                d.file_type
            FROM passages p
            JOIN documents d ON d.id = p.document_id
            WHERE p.id IN ({placeholders});
        """
        with self.connection() as conn:
            rows = conn.execute(query, passage_ids).fetchall()
        return {int(row["passage_id"]): dict(row) for row in rows}

    # ------------------------------------------------------------------
    # Search history & Stats
    # ------------------------------------------------------------------

    def add_search_history(
        self,
        query: str,
        top_k: int,
        min_similarity: float,
        result_count: int,
        top_score: Optional[float],
    ) -> int:
        """Persist a search query entry and return its ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO search_history (query, top_k, min_similarity, result_count, top_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (query, top_k, min_similarity, result_count, top_score, utc_now_iso()),
            )
            return int(cursor.lastrowid)

    def get_search_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent search queries ordered newest first."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM search_history ORDER BY id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def clear_search_history(self) -> int:
        """Delete all search history entries and return count removed."""
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM search_history;")
            return cursor.rowcount

    def get_stats(self) -> dict[str, Any]:
        """Aggregate dashboard statistics from SQLite."""
        with self.connection() as conn:
            doc_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    COALESCE(SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END), 0) AS indexed_documents,
                    COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) AS error_documents
                FROM documents;
                """
            ).fetchone()
            passage_count = conn.execute(
                "SELECT COUNT(*) AS total_passages FROM passages;"
            ).fetchone()["total_passages"]
            search_count = conn.execute(
                "SELECT COUNT(*) AS total_searches FROM search_history;"
            ).fetchone()["total_searches"]
            last_doc = conn.execute(
                """
                SELECT id, filename, indexed_at, passage_count
                FROM documents
                WHERE status = 'indexed'
                ORDER BY indexed_at DESC, id DESC
                LIMIT 1;
                """
            ).fetchone()

        return {
            "total_documents": int(doc_stats["total_documents"]),
            "indexed_documents": int(doc_stats["indexed_documents"]),
            "error_documents": int(doc_stats["error_documents"]),
            "total_passages": int(passage_count),
            "total_searches": int(search_count),
            "last_indexed_document": dict(last_doc) if last_doc else None,
        }
