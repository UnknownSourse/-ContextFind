"""Search history service backed by SQLite."""

from __future__ import annotations

from typing import Any, Optional

from backend.database import Database


class SearchHistoryService:
    """Manages retrieval, logging, and clearing of local search history."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record(
        self,
        query: str,
        top_k: int,
        min_similarity: float,
        result_count: int,
        top_score: Optional[float],
    ) -> int:
        """Store a completed search query in history."""
        return self.db.add_search_history(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            result_count=result_count,
            top_score=top_score,
        )

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent search history entries."""
        return self.db.get_search_history(limit=limit)

    def clear(self) -> int:
        """Clear all saved search history entries."""
        return self.db.clear_search_history()
