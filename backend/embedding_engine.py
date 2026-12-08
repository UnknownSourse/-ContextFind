"""Local Sentence Transformer embedding engine and NumPy vector storage."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

import config


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 embeddings with zero-vector safety."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class EmbeddingEngine:
    """Loads the SentenceTransformer model once and generates normalized embeddings."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._lock = threading.Lock()

    def load_model(self) -> SentenceTransformer:
        """Load and cache the SentenceTransformer model in memory (offline-first)."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        self._model = SentenceTransformer(
                            self.model_name, local_files_only=True
                        )
                    except Exception:
                        self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def is_loaded(self) -> bool:
        """Return True if the embedding model is currently loaded in memory."""
        return self._model is not None

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Generate normalized float32 embeddings for a batch of passages."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        model = self.load_model()
        embeddings = model.encode(
            texts,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return _l2_normalize(embeddings)

    def encode_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding vector of shape (1, D) for a query."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")
        model = self.load_model()
        embedding = model.encode(
            [cleaned],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return _l2_normalize(embedding)


class VectorStore:
    """Thread-safe local NumPy vector store persisted as compressed .npz."""

    def __init__(self, index_path: Path = config.VECTOR_INDEX_PATH) -> None:
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._passage_ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self._embeddings: np.ndarray = np.empty((0, 384), dtype=np.float32)
        self._id_set: set[int] = set()
        self._load()

    def _load(self) -> None:
        """Load persisted passage IDs and normalized embeddings from disk."""
        with self._lock:
            if not self.index_path.exists():
                return
            try:
                with np.load(str(self.index_path), allow_pickle=False) as data:
                    passage_ids = np.asarray(data["passage_ids"], dtype=np.int64)
                    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                if passage_ids.ndim != 1 or embeddings.ndim != 2 or len(passage_ids) != len(embeddings):
                    raise ValueError("Corrupted vector store dimensions.")
                self._passage_ids = passage_ids
                self._embeddings = _l2_normalize(embeddings)
                self._id_set = {int(pid) for pid in passage_ids.tolist()}
            except Exception:
                # Reset to empty store if index file is empty or malformed
                self._passage_ids = np.empty((0,), dtype=np.int64)
                self._embeddings = np.empty((0, 384), dtype=np.float32)
                self._id_set = set()

    def _save(self) -> None:
        """Persist current passage IDs and embeddings atomically."""
        tmp_path = self.index_path.with_name(f"{self.index_path.stem}.tmp.npz")
        np.savez(
            str(tmp_path),
            passage_ids=self._passage_ids,
            embeddings=self._embeddings,
        )
        os.replace(str(tmp_path), str(self.index_path))

    def count(self) -> int:
        """Return total number of stored passage vectors."""
        with self._lock:
            return int(len(self._passage_ids))

    def has_all_passage_ids(self, passage_ids: Iterable[int]) -> bool:
        """Check whether every given passage ID is present in the vector store."""
        with self._lock:
            return all(int(pid) in self._id_set for pid in passage_ids)

    def add_embeddings(self, passage_ids: list[int], embeddings: np.ndarray) -> None:
        """Add or replace embeddings for the specified passage IDs."""
        if not passage_ids:
            return
        ids_arr = np.asarray(passage_ids, dtype=np.int64)
        vecs_arr = _l2_normalize(embeddings)
        if len(ids_arr) != len(vecs_arr):
            raise ValueError("Mismatch between passage_ids length and embeddings rows.")

        with self._lock:
            if len(self._passage_ids) > 0:
                remove_set = {int(pid) for pid in passage_ids}
                keep_mask = np.array(
                    [int(pid) not in remove_set for pid in self._passage_ids.tolist()],
                    dtype=bool,
                )
                kept_ids = self._passage_ids[keep_mask]
                kept_vecs = self._embeddings[keep_mask]
                if len(kept_ids) > 0:
                    self._passage_ids = np.concatenate([kept_ids, ids_arr])
                    self._embeddings = np.vstack([kept_vecs, vecs_arr]).astype(np.float32)
                else:
                    self._passage_ids = ids_arr
                    self._embeddings = vecs_arr
            else:
                self._passage_ids = ids_arr
                self._embeddings = vecs_arr

            self._id_set = {int(pid) for pid in self._passage_ids.tolist()}
            self._save()

    def remove_by_passage_ids(self, passage_ids: Iterable[int]) -> int:
        """Remove embeddings matching any of the given passage IDs."""
        remove_set = {int(pid) for pid in passage_ids}
        if not remove_set:
            return 0
        with self._lock:
            if len(self._passage_ids) == 0:
                return 0
            keep_mask = np.array(
                [int(pid) not in remove_set for pid in self._passage_ids.tolist()],
                dtype=bool,
            )
            removed_count = int((~keep_mask).sum())
            if removed_count == 0:
                return 0
            self._passage_ids = self._passage_ids[keep_mask]
            self._embeddings = self._embeddings[keep_mask]
            self._id_set = {int(pid) for pid in self._passage_ids.tolist()}
            self._save()
            return removed_count

    def get_all(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a snapshot copy of (passage_ids, embeddings)."""
        with self._lock:
            return self._passage_ids.copy(), self._embeddings.copy()
