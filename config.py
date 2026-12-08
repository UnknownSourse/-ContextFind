"""Configuration settings for ContextFind."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "contextfind.db"
VECTOR_INDEX_PATH = VECTOR_STORE_DIR / "embeddings.npz"

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_CONTENT_LENGTH = MAX_FILE_SIZE_BYTES * 10  # Allow multi-file upload batch

# NLP & Chunking defaults
EMBEDDING_MODEL_NAME = os.environ.get("CONTEXTFIND_MODEL", "all-MiniLM-L6-v2")
DEFAULT_CHUNK_SIZE = 300       # words
DEFAULT_CHUNK_OVERLAP = 50     # words
MIN_CHUNK_WORDS = 3            # ignore empty/meaningless chunks
EMBEDDING_BATCH_SIZE = 32

# Search defaults
DEFAULT_TOP_K = 5
MAX_TOP_K = 50
DEFAULT_MIN_SIMILARITY = 0.20

# Server settings
HOST = os.environ.get("CONTEXTFIND_HOST", "127.0.0.1")
PORT = int(os.environ.get("CONTEXTFIND_PORT", "5000"))
DEBUG = os.environ.get("CONTEXTFIND_DEBUG", "false").lower() == "true"


def ensure_directories() -> None:
    """Create required local storage directories if they do not exist."""
    for directory in (UPLOAD_FOLDER, VECTOR_STORE_DIR, DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)
