"""Document upload validation, incremental indexing, deletion, and re-indexing."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any, Optional

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

import config
from backend.database import Database
from backend.embedding_engine import EmbeddingEngine, VectorStore
from backend.text_chunker import chunk_segments
from backend.text_extractor import DocumentExtractionError, extract_text


def _safe_upload_path(stored_filename: str) -> Path:
    """Resolve stored file path inside UPLOAD_FOLDER and guard against path traversal."""
    root = config.UPLOAD_FOLDER.resolve()
    candidate = (root / stored_filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Invalid target path outside upload directory.") from exc
    return candidate


def _sanitize_filename(raw_name: str) -> tuple[str, str]:
    """
    Validate extension and sanitize filename safely.

    Returns (display_filename, extension_without_dot).
    """
    if not raw_name or not raw_name.strip():
        raise ValueError("Uploaded file is missing a filename.")

    base_name = Path(raw_name).name
    ext = Path(base_name).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext or 'unknown'}'. Allowed: {allowed_str}")

    safe = secure_filename(base_name)
    if not safe or safe == ext.lstrip("."):
        safe = f"document_{uuid.uuid4().hex[:8]}{ext}"
    elif not safe.lower().endswith(ext):
        safe = f"{safe}{ext}"

    return safe, ext.lstrip(".")


class DocumentProcessor:
    """Coordinates document ingestion, chunking, embedding, and lifecycle management."""

    def __init__(
        self,
        db: Database,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore,
    ) -> None:
        self.db = db
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store
        config.ensure_directories()

    def _index_document_record(
        self,
        doc_id: int,
        file_path: Path,
        file_type: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> int:
        """Extract, chunk, embed, and store vectors for an existing document record."""
        extraction = extract_text(file_path, file_type)
        chunks = chunk_segments(
            extraction.segments,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_words=config.MIN_CHUNK_WORDS,
        )
        if not chunks:
            raise DocumentExtractionError(
                "Document contains no meaningful passages after cleaning and chunking."
            )

        texts = [c.text for c in chunks]
        embeddings = self.embedding_engine.encode_passages(texts)

        old_passage_ids = self.db.get_passage_ids_for_document(doc_id)
        if old_passage_ids:
            self.vector_store.remove_by_passage_ids(old_passage_ids)

        chunk_dicts = [
            {
                "passage_number": c.passage_number,
                "page_number": c.page_number,
                "text": c.text,
                "word_count": c.word_count,
            }
            for c in chunks
        ]
        new_passage_ids = self.db.replace_passages(doc_id, chunk_dicts)
        self.vector_store.add_embeddings(new_passage_ids, embeddings)
        self.db.mark_document_indexed(
            doc_id=doc_id,
            passage_count=len(new_passage_ids),
            page_count=extraction.page_count,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return len(new_passage_ids)

    def process_uploads(
        self,
        files: list[FileStorage],
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Validate, deduplicate, save, and index one or more uploaded documents."""
        settings = self.db.get_settings()
        eff_chunk_size = int(chunk_size if chunk_size is not None else settings["chunk_size"])
        eff_chunk_overlap = int(
            chunk_overlap if chunk_overlap is not None else settings["chunk_overlap"]
        )

        if eff_chunk_size < 10 or eff_chunk_overlap < 0 or eff_chunk_overlap >= eff_chunk_size:
            raise ValueError(
                "Invalid chunking configuration: chunk_size must be >= 10 and 0 <= chunk_overlap < chunk_size."
            )

        results: list[dict[str, Any]] = []
        for storage in files:
            raw_name = storage.filename or ""
            try:
                display_name, file_type = _sanitize_filename(raw_name)
                payload = storage.read()
                file_size = len(payload)

                if file_size == 0:
                    results.append(
                        {
                            "filename": display_name,
                            "file_size": 0,
                            "status": "error",
                            "message": "File is empty (0 bytes).",
                        }
                    )
                    continue

                if file_size > config.MAX_FILE_SIZE_BYTES:
                    results.append(
                        {
                            "filename": display_name,
                            "file_size": file_size,
                            "status": "error",
                            "message": f"File exceeds maximum allowed size of {config.MAX_FILE_SIZE_MB} MB.",
                        }
                    )
                    continue

                file_hash = hashlib.sha256(payload).hexdigest()
                existing = self.db.get_document_by_hash(file_hash)
                if existing:
                    if existing["status"] == "indexed":
                        results.append(
                            {
                                "filename": display_name,
                                "document_id": existing["id"],
                                "file_size": file_size,
                                "passage_count": existing["passage_count"],
                                "status": "duplicate",
                                "message": f"Duplicate content: already indexed as '{existing['filename']}'.",
                            }
                        )
                        continue
                    # Remove previous failed attempt so the user can retry cleanly
                    self.delete_document(int(existing["id"]))

                stored_filename = f"{uuid.uuid4().hex[:12]}_{display_name}"
                dest_path = _safe_upload_path(stored_filename)
                dest_path.write_bytes(payload)

                doc_id = self.db.create_document(
                    filename=display_name,
                    stored_filename=stored_filename,
                    file_path=str(dest_path),
                    file_type=file_type,
                    file_size=file_size,
                    file_hash=file_hash,
                    chunk_size=eff_chunk_size,
                    chunk_overlap=eff_chunk_overlap,
                )

                try:
                    passage_count = self._index_document_record(
                        doc_id=doc_id,
                        file_path=dest_path,
                        file_type=file_type,
                        chunk_size=eff_chunk_size,
                        chunk_overlap=eff_chunk_overlap,
                    )
                    doc_record = self.db.get_document(doc_id)
                    results.append(
                        {
                            "filename": display_name,
                            "document_id": doc_id,
                            "file_size": file_size,
                            "file_type": file_type,
                            "passage_count": passage_count,
                            "page_count": doc_record["page_count"] if doc_record else None,
                            "status": "indexed",
                            "message": f"Indexed {passage_count} passage(s).",
                        }
                    )
                except DocumentExtractionError as exc:
                    self.db.mark_document_error(doc_id, str(exc))
                    results.append(
                        {
                            "filename": display_name,
                            "document_id": doc_id,
                            "file_size": file_size,
                            "status": "error",
                            "message": str(exc),
                        }
                    )
                except Exception as exc:
                    self.db.mark_document_error(doc_id, f"Unexpected indexing error: {exc}")
                    results.append(
                        {
                            "filename": display_name,
                            "document_id": doc_id,
                            "file_size": file_size,
                            "status": "error",
                            "message": f"Indexing failed: {exc}",
                        }
                    )

            except ValueError as exc:
                results.append(
                    {
                        "filename": Path(raw_name).name if raw_name else "unknown",
                        "file_size": 0,
                        "status": "error",
                        "message": str(exc),
                    }
                )

        return results

    def delete_document(self, doc_id: int) -> Optional[dict[str, Any]]:
        """Delete a document, its passages, its vector embeddings, and its uploaded file."""
        doc = self.db.get_document(doc_id)
        if not doc:
            return None

        passage_ids = self.db.get_passage_ids_for_document(doc_id)
        if passage_ids:
            self.vector_store.remove_by_passage_ids(passage_ids)

        deleted = self.db.delete_document(doc_id)
        if deleted:
            try:
                file_path = _safe_upload_path(deleted["stored_filename"])
                if file_path.is_file():
                    file_path.unlink()
            except Exception:
                pass
        return deleted

    def reindex_documents(
        self,
        document_id: Optional[int] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Incrementally re-index all documents or a specific document.

        Unchanged documents with intact embeddings are skipped unless force=True
        or chunking settings changed.
        """
        settings = self.db.get_settings()
        eff_chunk_size = int(chunk_size if chunk_size is not None else settings["chunk_size"])
        eff_chunk_overlap = int(
            chunk_overlap if chunk_overlap is not None else settings["chunk_overlap"]
        )

        if eff_chunk_size < 10 or eff_chunk_overlap < 0 or eff_chunk_overlap >= eff_chunk_size:
            raise ValueError(
                "Invalid chunking configuration: chunk_size must be >= 10 and 0 <= chunk_overlap < chunk_size."
            )

        if document_id is not None:
            doc = self.db.get_document(document_id)
            if not doc:
                raise LookupError(f"Document with ID {document_id} not found.")
            docs = [doc]
        else:
            docs = self.db.list_documents()

        summary: list[dict[str, Any]] = []
        reindexed_count = 0
        skipped_count = 0
        error_count = 0

        for doc in docs:
            doc_id = int(doc["id"])
            passage_ids = self.db.get_passage_ids_for_document(doc_id)
            unchanged = (
                not force
                and doc["status"] == "indexed"
                and int(doc["chunk_size"]) == eff_chunk_size
                and int(doc["chunk_overlap"]) == eff_chunk_overlap
                and len(passage_ids) > 0
                and self.vector_store.has_all_passage_ids(passage_ids)
            )
            if unchanged:
                skipped_count += 1
                summary.append(
                    {
                        "document_id": doc_id,
                        "filename": doc["filename"],
                        "status": "skipped",
                        "passage_count": doc["passage_count"],
                        "message": "Unchanged; reused cached embeddings.",
                    }
                )
                continue

            try:
                file_path = _safe_upload_path(doc["stored_filename"])
                passage_count = self._index_document_record(
                    doc_id=doc_id,
                    file_path=file_path,
                    file_type=doc["file_type"],
                    chunk_size=eff_chunk_size,
                    chunk_overlap=eff_chunk_overlap,
                )
                reindexed_count += 1
                summary.append(
                    {
                        "document_id": doc_id,
                        "filename": doc["filename"],
                        "status": "reindexed",
                        "passage_count": passage_count,
                        "message": f"Re-indexed {passage_count} passage(s).",
                    }
                )
            except Exception as exc:
                self.db.mark_document_error(doc_id, str(exc))
                error_count += 1
                summary.append(
                    {
                        "document_id": doc_id,
                        "filename": doc["filename"],
                        "status": "error",
                        "passage_count": 0,
                        "message": str(exc),
                    }
                )

        return {
            "reindexed": reindexed_count,
            "skipped": skipped_count,
            "errors": error_count,
            "details": summary,
        }
