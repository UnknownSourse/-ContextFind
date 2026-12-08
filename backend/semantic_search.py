"""Semantic search engine using cosine similarity over normalized embeddings."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config
from backend.database import Database
from backend.embedding_engine import EmbeddingEngine, VectorStore
from backend.search_history import SearchHistoryService

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "in", "is",
    "it", "its", "may", "might", "more", "most", "much", "must", "not", "of",
    "on", "or", "should", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your", "about", "explain", "describe", "tell",
    "give", "list", "between", "into", "through",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]{3,}")


def _extract_highlight_terms(query: str, passage_text: str) -> list[str]:
    """
    Identify query-relevant words present in the passage for UI highlighting.

    Matches exact content words and shared 4+ character prefixes (simple stemming)
    without influencing semantic ranking.
    """
    query_tokens = [
        tok.lower() for tok in _TOKEN_RE.findall(query) if tok.lower() not in _STOPWORDS
    ]
    if not query_tokens:
        return []

    passage_words = _TOKEN_RE.findall(passage_text)
    matched: list[str] = []
    seen: set[str] = set()

    for word in passage_words:
        lower_word = word.lower()
        if lower_word in seen or lower_word in _STOPWORDS:
            continue
        is_match = False
        for q_tok in query_tokens:
            if lower_word == q_tok:
                is_match = True
                break
            if len(q_tok) >= 4 and len(lower_word) >= 4:
                prefix = q_tok[:4]
                if lower_word.startswith(prefix) and abs(len(lower_word) - len(q_tok)) <= 5:
                    is_match = True
                    break
        if is_match:
            seen.add(lower_word)
            matched.append(word)
            if len(matched) >= 12:
                break
    return matched


def _build_snippet(text: str, highlight_terms: list[str], max_chars: int = 320) -> tuple[str, bool]:
    """Create a concise preview snippet and indicate whether the passage was truncated."""
    if len(text) <= max_chars:
        return text, False

    start_idx = 0
    if highlight_terms:
        lower_text = text.lower()
        first_pos = len(text)
        for term in highlight_terms:
            pos = lower_text.find(term.lower())
            if pos != -1 and pos < first_pos:
                first_pos = pos
        if first_pos < len(text) and first_pos > 120:
            start_idx = max(0, first_pos - 90)
            # Snap forward to word boundary
            space_pos = text.find(" ", start_idx)
            if space_pos != -1 and space_pos - start_idx < 25:
                start_idx = space_pos + 1

    end_idx = min(len(text), start_idx + max_chars)
    if end_idx < len(text):
        last_space = text.rfind(" ", start_idx, end_idx)
        if last_space > start_idx + max_chars // 2:
            end_idx = last_space

    snippet = text[start_idx:end_idx].strip()
    if start_idx > 0:
        snippet = "..." + snippet
    if end_idx < len(text):
        snippet = snippet + "..."
    return snippet, True


class SemanticSearchEngine:
    """Performs semantic similarity search across locally indexed passages."""

    def __init__(
        self,
        db: Database,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore,
        history_service: SearchHistoryService,
    ) -> None:
        self.db = db
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store
        self.history_service = history_service

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """
        Embed query, compute cosine similarity with stored vectors, and return ranked passages.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")

        settings = self.db.get_settings()
        effective_top_k = int(top_k if top_k is not None else settings["top_k"])
        effective_top_k = max(1, min(effective_top_k, config.MAX_TOP_K))

        effective_min_sim = float(
            min_similarity if min_similarity is not None else settings["min_similarity"]
        )
        effective_min_sim = max(0.0, min(effective_min_sim, 1.0))

        passage_ids, doc_embeddings = self.vector_store.get_all()
        if len(passage_ids) == 0:
            if record_history:
                self.history_service.record(
                    query=cleaned_query,
                    top_k=effective_top_k,
                    min_similarity=effective_min_sim,
                    result_count=0,
                    top_score=None,
                )
            return {
                "query": cleaned_query,
                "top_k": effective_top_k,
                "min_similarity": effective_min_sim,
                "total_indexed_passages": 0,
                "result_count": 0,
                "results": [],
            }

        query_vec = self.embedding_engine.encode_query(cleaned_query)
        scores = cosine_similarity(query_vec, doc_embeddings)[0]

        # Filter by threshold and sort highest to lowest
        matching_indices = np.where(scores >= effective_min_sim)[0]
        if len(matching_indices) == 0:
            if record_history:
                self.history_service.record(
                    query=cleaned_query,
                    top_k=effective_top_k,
                    min_similarity=effective_min_sim,
                    result_count=0,
                    top_score=None,
                )
            return {
                "query": cleaned_query,
                "top_k": effective_top_k,
                "min_similarity": effective_min_sim,
                "total_indexed_passages": int(len(passage_ids)),
                "result_count": 0,
                "results": [],
            }

        sorted_order = matching_indices[np.argsort(scores[matching_indices])[::-1]]
        top_indices = sorted_order[:effective_top_k]

        matched_passage_ids = [int(passage_ids[idx]) for idx in top_indices]
        passage_map = self.db.get_passages_by_ids(matched_passage_ids)

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            pid = int(passage_ids[idx])
            meta = passage_map.get(pid)
            if not meta:
                continue
            raw_score = float(np.clip(scores[idx], 0.0, 1.0))
            highlight_terms = _extract_highlight_terms(cleaned_query, meta["text"])
            snippet, is_truncated = _build_snippet(meta["text"], highlight_terms)
            results.append(
                {
                    "passage_id": pid,
                    "document_id": int(meta["document_id"]),
                    "filename": meta["filename"],
                    "file_type": meta["file_type"],
                    "passage_number": int(meta["passage_number"]),
                    "page_number": meta["page_number"],
                    "word_count": int(meta["word_count"]),
                    "similarity": round(raw_score, 4),
                    "similarity_percent": round(raw_score * 100.0, 1),
                    "snippet": snippet,
                    "text": meta["text"],
                    "is_truncated": is_truncated,
                    "highlight_terms": highlight_terms,
                }
            )

        top_score = results[0]["similarity"] if results else None
        if record_history:
            self.history_service.record(
                query=cleaned_query,
                top_k=effective_top_k,
                min_similarity=effective_min_sim,
                result_count=len(results),
                top_score=top_score,
            )

        return {
            "query": cleaned_query,
            "top_k": effective_top_k,
            "min_similarity": effective_min_sim,
            "total_indexed_passages": int(len(passage_ids)),
            "result_count": len(results),
            "results": results,
        }
