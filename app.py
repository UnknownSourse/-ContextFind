"""Flask entry point and REST API for ContextFind – Intelligent Semantic Document Search."""

from __future__ import annotations

import logging
import os
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

import config
from backend.database import Database
from backend.document_processor import DocumentProcessor
from backend.embedding_engine import EmbeddingEngine, VectorStore
from backend.search_history import SearchHistoryService
from backend.semantic_search import SemanticSearchEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("contextfind")


def create_app(preload_model: bool = True) -> Flask:
    """Create and configure the ContextFind Flask application."""
    config.ensure_directories()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    db = Database(config.DATABASE_PATH)
    embedding_engine = EmbeddingEngine(config.EMBEDDING_MODEL_NAME)
    vector_store = VectorStore(config.VECTOR_INDEX_PATH)
    history_service = SearchHistoryService(db)
    document_processor = DocumentProcessor(db, embedding_engine, vector_store)
    search_engine = SemanticSearchEngine(db, embedding_engine, vector_store, history_service)

    if preload_model:
        # Avoid loading twice if Flask debug reloader is active
        should_load = (not config.DEBUG) or (os.environ.get("WERKZEUG_RUN_MAIN") == "true")
        if should_load:
            logger.info("Loading embedding model '%s'...", config.EMBEDDING_MODEL_NAME)
            embedding_engine.load_model()
            logger.info(
                "Embedding model loaded. Vector store contains %d passage(s).",
                vector_store.count(),
            )

    # ------------------------------------------------------------------
    # Error handlers
    # ------------------------------------------------------------------

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify(
                {
                    "error": f"Upload exceeds maximum batch limit ({config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB)."
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return err

    @app.errorhandler(405)
    def handle_method_not_allowed(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405
        return err

    @app.errorhandler(500)
    def handle_internal_error(err):
        logger.exception("Unhandled server error: %s", err)
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred."}), 500
        return err

    # ------------------------------------------------------------------
    # Web UI
    # ------------------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    # ------------------------------------------------------------------
    # API Endpoints
    # ------------------------------------------------------------------

    @app.route("/api/health", methods=["GET"])
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model": config.EMBEDDING_MODEL_NAME,
                "model_loaded": embedding_engine.is_loaded,
                "indexed_vectors": vector_store.count(),
            }
        )

    @app.route("/api/upload", methods=["POST"])
    def api_upload():
        uploaded_files = request.files.getlist("files")
        if not uploaded_files:
            single = request.files.get("file")
            if single:
                uploaded_files = [single]

        # Filter empty file inputs with no filename
        uploaded_files = [f for f in uploaded_files if f and f.filename]
        if not uploaded_files:
            return jsonify({"error": "No files were provided for upload."}), 400

        chunk_size_raw = request.form.get("chunk_size")
        chunk_overlap_raw = request.form.get("chunk_overlap")
        try:
            chunk_size = int(chunk_size_raw) if chunk_size_raw not in (None, "") else None
            chunk_overlap = int(chunk_overlap_raw) if chunk_overlap_raw not in (None, "") else None
        except ValueError:
            return jsonify({"error": "chunk_size and chunk_overlap must be valid integers."}), 400

        try:
            results = document_processor.process_uploads(
                uploaded_files,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        summary = {
            "total": len(results),
            "indexed": sum(1 for r in results if r["status"] == "indexed"),
            "duplicate": sum(1 for r in results if r["status"] == "duplicate"),
            "error": sum(1 for r in results if r["status"] == "error"),
        }

        if summary["indexed"] == 0 and summary["duplicate"] == 0 and summary["error"] > 0:
            return (
                jsonify(
                    {
                        "error": results[0]["message"],
                        "results": results,
                        "summary": summary,
                    }
                ),
                400,
            )

        status_code = 201 if summary["indexed"] > 0 and summary["error"] == 0 else 200
        return jsonify({"results": results, "summary": summary}), status_code

    @app.route("/api/search", methods=["POST"])
    def api_search():
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return jsonify({"error": "Search query cannot be empty."}), 400

        top_k = payload.get("top_k")
        min_similarity = payload.get("min_similarity")
        record_history = bool(payload.get("record_history", True))

        try:
            parsed_top_k = int(top_k) if top_k is not None else None
            if parsed_top_k is not None and (parsed_top_k < 1 or parsed_top_k > config.MAX_TOP_K):
                return (
                    jsonify({"error": f"top_k must be between 1 and {config.MAX_TOP_K}."}),
                    400,
                )
        except (TypeError, ValueError):
            return jsonify({"error": "top_k must be an integer."}), 400

        try:
            parsed_min_sim = float(min_similarity) if min_similarity is not None else None
            if parsed_min_sim is not None and not (0.0 <= parsed_min_sim <= 1.0):
                return jsonify({"error": "min_similarity must be between 0.0 and 1.0."}), 400
        except (TypeError, ValueError):
            return jsonify({"error": "min_similarity must be a number."}), 400

        try:
            response = search_engine.search(
                query=query,
                top_k=parsed_top_k,
                min_similarity=parsed_min_sim,
                record_history=record_history,
            )
            return jsonify(response), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/documents", methods=["GET"])
    def api_list_documents():
        docs = db.list_documents()
        total_passages = sum(int(d.get("passage_count") or 0) for d in docs)
        return (
            jsonify(
                {
                    "documents": docs,
                    "total_documents": len(docs),
                    "total_passages": total_passages,
                }
            ),
            200,
        )

    @app.route("/api/documents/<int:doc_id>", methods=["DELETE"])
    def api_delete_document(doc_id: int):
        deleted = document_processor.delete_document(doc_id)
        if not deleted:
            return jsonify({"error": f"Document with ID {doc_id} not found."}), 404
        return (
            jsonify(
                {
                    "message": f"Deleted '{deleted['filename']}' and its associated embeddings.",
                    "deleted": deleted,
                }
            ),
            200,
        )

    @app.route("/api/reindex", methods=["POST"])
    def api_reindex():
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        doc_id = payload.get("document_id")
        chunk_size = payload.get("chunk_size")
        chunk_overlap = payload.get("chunk_overlap")
        force = bool(payload.get("force", False))

        try:
            parsed_doc_id = int(doc_id) if doc_id is not None else None
            parsed_chunk_size = int(chunk_size) if chunk_size is not None else None
            parsed_chunk_overlap = int(chunk_overlap) if chunk_overlap is not None else None
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid numeric parameter for reindex."}), 400

        try:
            result = document_processor.reindex_documents(
                document_id=parsed_doc_id,
                chunk_size=parsed_chunk_size,
                chunk_overlap=parsed_chunk_overlap,
                force=force,
            )
            return jsonify(result), 200
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/stats", methods=["GET"])
    def api_stats():
        stats = db.get_stats()
        stats["vector_count"] = vector_store.count()
        stats["model_name"] = config.EMBEDDING_MODEL_NAME
        stats["model_loaded"] = embedding_engine.is_loaded
        return jsonify(stats), 200

    @app.route("/api/history", methods=["GET"])
    def api_get_history():
        raw_limit = request.args.get("limit", "50")
        try:
            limit = max(1, min(int(raw_limit), 200))
        except ValueError:
            return jsonify({"error": "limit must be an integer."}), 400
        history = history_service.list_history(limit=limit)
        return jsonify({"history": history}), 200

    @app.route("/api/history", methods=["DELETE"])
    def api_clear_history():
        cleared = history_service.clear()
        return (
            jsonify(
                {
                    "cleared": cleared,
                    "message": f"Cleared {cleared} search history item(s).",
                }
            ),
            200,
        )

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "GET":
            return jsonify(db.get_settings()), 200

        payload: dict[str, Any] = request.get_json(silent=True) or {}
        current = db.get_settings()
        updates: dict[str, Any] = {}

        if "top_k" in payload:
            try:
                val = int(payload["top_k"])
                if not (1 <= val <= config.MAX_TOP_K):
                    return jsonify({"error": f"top_k must be between 1 and {config.MAX_TOP_K}."}), 400
                updates["top_k"] = val
            except (TypeError, ValueError):
                return jsonify({"error": "top_k must be an integer."}), 400

        if "min_similarity" in payload:
            try:
                val_f = float(payload["min_similarity"])
                if not (0.0 <= val_f <= 1.0):
                    return jsonify({"error": "min_similarity must be between 0.0 and 1.0."}), 400
                updates["min_similarity"] = round(val_f, 3)
            except (TypeError, ValueError):
                return jsonify({"error": "min_similarity must be a number."}), 400

        new_chunk_size = current["chunk_size"]
        new_chunk_overlap = current["chunk_overlap"]
        if "chunk_size" in payload:
            try:
                new_chunk_size = int(payload["chunk_size"])
                updates["chunk_size"] = new_chunk_size
            except (TypeError, ValueError):
                return jsonify({"error": "chunk_size must be an integer."}), 400

        if "chunk_overlap" in payload:
            try:
                new_chunk_overlap = int(payload["chunk_overlap"])
                updates["chunk_overlap"] = new_chunk_overlap
            except (TypeError, ValueError):
                return jsonify({"error": "chunk_overlap must be an integer."}), 400

        if new_chunk_size < 10 or new_chunk_overlap < 0 or new_chunk_overlap >= new_chunk_size:
            return (
                jsonify(
                    {
                        "error": "chunk_size must be >= 10 and chunk_overlap must be between 0 and chunk_size - 1."
                    }
                ),
                400,
            )

        updated = db.update_settings(updates)
        return jsonify(updated), 200

    return app


if __name__ == "__main__":
    application = create_app(preload_model=True)
    application.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
