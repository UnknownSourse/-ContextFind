# ContextFind – Intelligent Semantic Document Search

**ContextFind** is a 100% local, privacy-first semantic document search engine powered by Python, Flask, Sentence Transformers (`all-MiniLM-L6-v2`), scikit-learn, and NumPy. Upload PDF, Word (`.docx`), and plain text (`.txt`) documents, and search across their passages by meaning and context rather than exact keyword matching.

---

## Features

- **Multi-Format Document Ingestion**: Upload multiple `.pdf` (via PyMuPDF with page tracking), `.docx` (via python-docx), and `.txt` files via drag-and-drop or file picker.
- **Duplicate & Error Protection**: SHA-256 content hashing prevents duplicate indexing; file extension, size limits (25 MB/file), path traversal checks, and corrupted-file handling are built in.
- **Smart Text Cleaning & Chunking**: Normalizes whitespace and splits documents into configurable overlapping word chunks (default: 300 words with 50-word overlap), filtering empty or meaningless chunks.
- **Local Semantic Embeddings**: Uses `all-MiniLM-L6-v2` (loaded once at startup) with batch encoding and L2-normalized vectors persisted locally in NumPy `.npz` format.
- **Cosine Similarity Retrieval & Ranking**: Computes cosine similarity via `scikit-learn`, filters by minimum similarity threshold, ranks highest to lowest, highlights relevant terms safely, and supports expanding full passages.
- **Document Management**: View all indexed documents, inspect status and passage counts, incrementally re-index unchanged or updated documents, and delete documents along with their stored vectors.
- **Search History & Settings**: Automatically logs recent searches in SQLite for one-click replay or clearing; configure Top-K, minimum similarity threshold, chunk size, overlap, and Light/Dark theme.

---

## Project Structure

```text
Day_2_Semantic_Search/
├── app.py                      # Flask application & REST API endpoints
├── config.py                   # Centralized paths, limits, and NLP defaults
├── requirements.txt            # Python dependencies
├── README.md
├── backend/
│   ├── __init__.py
│   ├── database.py             # SQLite persistence (documents, passages, history, settings)
│   ├── text_extractor.py       # Safe PDF, DOCX, and TXT extraction & cleaning
│   ├── text_chunker.py         # Configurable overlapping word chunker
│   ├── embedding_engine.py     # SentenceTransformer singleton & NumPy VectorStore
│   ├── semantic_search.py      # Cosine similarity search, ranking & highlighting
│   ├── document_processor.py   # Upload pipeline, deduplication, delete & re-index
│   └── search_history.py       # Search history service
├── templates/
│   └── index.html              # Responsive SaaS dashboard UI
├── static/
│   ├── css/style.css           # Light/Dark themes and responsive layout
│   ├── js/script.js            # Fetch API integration & safe DOM rendering
│   └── assets/logo.svg
├── tests/
│   └── test_contextfind.py     # End-to-end automated test suite
├── uploads/                    # Locally stored uploaded documents
├── vector_store/               # NumPy embedding index (embeddings.npz)
└── data/                       # SQLite metadata database (contextfind.db)
```

---

## Setup & Local Execution

1. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**

   ```bash
   python app.py
   ```

4. **Open in your browser:**

   Navigate to `http://127.0.0.1:5000`.

> **Note:** On the very first launch, `sentence-transformers` downloads the `all-MiniLM-L6-v2` model weights (~90 MB) into your local Hugging Face cache. Afterward, document processing and semantic search operate completely offline.

---

## REST API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/upload` | Upload and index `.pdf`, `.docx`, `.txt` documents |
| `POST` | `/api/search` | Perform semantic search (`query`, `top_k`, `min_similarity`) |
| `GET` | `/api/documents` | List all uploaded documents and indexing status |
| `DELETE` | `/api/documents/<id>` | Delete a document, its passages, and its embeddings |
| `POST` | `/api/reindex` | Incrementally or forcefully re-index documents |
| `GET` | `/api/stats` | Retrieve dashboard statistics & model status |
| `GET` | `/api/history` | Retrieve recent search history |
| `DELETE` | `/api/history` | Clear saved search history |
| `GET`/`POST` | `/api/settings` | Read or update Top-K, similarity threshold, and chunking settings |
| `GET` | `/api/health` | Health check and model/vector count status |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
