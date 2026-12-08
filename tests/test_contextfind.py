"""Comprehensive integration tests for ContextFind Semantic Search Engine."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

import config
from app import create_app


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory PDF with one paragraph per page."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Create an in-memory Word (.docx) document."""
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class ContextFindTestCase(unittest.TestCase):
    """End-to-end API and NLP tests covering all required scenarios."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp_dir = Path(tempfile.mkdtemp(prefix="contextfind_test_"))
        cls._orig_upload = config.UPLOAD_FOLDER
        cls._orig_vector = config.VECTOR_STORE_DIR
        cls._orig_data = config.DATA_DIR
        cls._orig_db = config.DATABASE_PATH
        cls._orig_index = config.VECTOR_INDEX_PATH

        config.UPLOAD_FOLDER = cls._temp_dir / "uploads"
        config.VECTOR_STORE_DIR = cls._temp_dir / "vector_store"
        config.DATA_DIR = cls._temp_dir / "data"
        config.DATABASE_PATH = config.DATA_DIR / "test_contextfind.db"
        config.VECTOR_INDEX_PATH = config.VECTOR_STORE_DIR / "embeddings.npz"

        cls.app = create_app(preload_model=True)
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        config.UPLOAD_FOLDER = cls._orig_upload
        config.VECTOR_STORE_DIR = cls._orig_vector
        config.DATA_DIR = cls._orig_data
        config.DATABASE_PATH = cls._orig_db
        config.VECTOR_INDEX_PATH = cls._orig_index
        shutil.rmtree(cls._temp_dir, ignore_errors=True)

    def _clear_all_documents(self) -> None:
        docs_res = self.client.get("/api/documents").get_json()
        for doc in docs_res["documents"]:
            self.client.delete(f"/api/documents/{doc['id']}")
        self.client.delete("/api/history")

    def test_01_ui_and_health(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"ContextFind", res.data)

        health = self.client.get("/api/health").get_json()
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["model_loaded"])

    def test_02_multi_format_upload_and_semantic_search(self) -> None:
        self._clear_all_documents()

        pdf1 = _make_pdf_bytes(
            [
                "Artificial intelligence enables machines to perform tasks that normally require human intelligence.",
                "Operating systems manage CPU scheduling, process isolation, and virtual memory allocation.",
            ]
        )
        pdf2 = _make_pdf_bytes(
            [
                "Cloud computing provides on-demand scalability, pay-as-you-go pricing, and global availability."
            ]
        )
        docx1 = _make_docx_bytes(
            [
                "Deep neural networks learn hierarchical representations from raw data using backpropagation."
            ]
        )
        txt1 = b"Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plants."

        data = {
            "files": [
                (io.BytesIO(pdf1), "ai_and_os.pdf"),
                (io.BytesIO(pdf2), "cloud_guide.pdf"),
                (io.BytesIO(docx1), "neural_nets.docx"),
                (io.BytesIO(txt1), "biology.txt"),
            ]
        }
        upload_res = self.client.post(
            "/api/upload", data=data, content_type="multipart/form-data"
        )
        self.assertEqual(upload_res.status_code, 201, upload_res.get_json())
        upload_json = upload_res.get_json()
        self.assertEqual(upload_json["summary"]["indexed"], 4)

        # Semantic query without exact keyword overlap:
        # "Artificial intelligence enables machines..." vs "How can computers think like humans?"
        search_res = self.client.post(
            "/api/search",
            json={"query": "How can computers think like humans?", "top_k": 5, "min_similarity": 0.2},
        )
        self.assertEqual(search_res.status_code, 200)
        results = search_res.get_json()["results"]
        self.assertGreater(len(results), 0)
        top_result = results[0]
        self.assertEqual(top_result["filename"], "ai_and_os.pdf")
        self.assertEqual(top_result["page_number"], 1)
        self.assertIn("Artificial intelligence", top_result["text"])

        # Verify descending sort order
        sims = [r["similarity"] for r in results]
        self.assertEqual(sims, sorted(sims, reverse=True))

    def test_03_irrelevant_query_and_empty_query(self) -> None:
        # Empty query validation
        empty_res = self.client.post("/api/search", json={"query": "   "})
        self.assertEqual(empty_res.status_code, 400)

        # Unrelated query with reasonable threshold should return 0 results
        unrelated = self.client.post(
            "/api/search",
            json={
                "query": "Grandma's secret recipe for baking strawberry cheesecake with whipped cream",
                "top_k": 5,
                "min_similarity": 0.30,
            },
        )
        self.assertEqual(unrelated.status_code, 200)
        self.assertEqual(unrelated.get_json()["result_count"], 0)

    def test_04_duplicate_upload_prevented(self) -> None:
        content = b"Semantic vector databases store dense embeddings for fast similarity retrieval."
        res1 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(content), "vectors_a.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res1.status_code, 201)

        res2 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(content), "vectors_copy.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res2.status_code, 200)
        res2_json = res2.get_json()
        self.assertEqual(res2_json["summary"]["duplicate"], 1)
        self.assertEqual(res2_json["results"][0]["status"], "duplicate")

    def test_05_large_document_chunking_and_incremental_reindex(self) -> None:
        # 750+ words -> should create multiple overlapping chunks at chunk_size=300, overlap=50
        sentence = "Distributed consensus protocols ensure fault tolerance across replicated state machines. "
        large_text = (sentence * 75).encode("utf-8")

        res = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(large_text), "large_distributed_systems.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 201)
        doc_info = res.get_json()["results"][0]
        self.assertGreaterEqual(doc_info["passage_count"], 3)

        # Incremental reindex should skip unchanged docs
        reindex_res = self.client.post("/api/reindex", json={"force": False})
        self.assertEqual(reindex_res.status_code, 200)
        self.assertEqual(reindex_res.get_json()["reindexed"], 0)
        self.assertGreater(reindex_res.get_json()["skipped"], 0)

    def test_06_corrupted_and_invalid_files(self) -> None:
        # Corrupted PDF
        bad_pdf = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"not a real pdf binary"), "corrupted.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_pdf.status_code, 400)
        self.assertEqual(bad_pdf.get_json()["results"][0]["status"], "error")

        # Corrupted DOCX
        bad_docx = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"not a valid zip docx"), "corrupted.docx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_docx.status_code, 400)

        # Disallowed extension
        bad_ext = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"print('hello')"), "malicious.py")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

    def test_07_document_deletion_and_history(self) -> None:
        docs_before = self.client.get("/api/documents").get_json()["documents"]
        self.assertGreater(len(docs_before), 0)
        target_doc = next(d for d in docs_before if d["filename"] == "biology.txt")

        del_res = self.client.delete(f"/api/documents/{target_doc['id']}")
        self.assertEqual(del_res.status_code, 200)

        # Deleted document passages should no longer appear in search
        search_after = self.client.post(
            "/api/search",
            json={"query": "How do plants produce glucose from sunlight?", "top_k": 5, "min_similarity": 0.1},
        ).get_json()
        returned_files = {r["filename"] for r in search_after["results"]}
        self.assertNotIn("biology.txt", returned_files)

        # History populated and clearable
        hist = self.client.get("/api/history").get_json()["history"]
        self.assertGreater(len(hist), 0)
        clear_res = self.client.delete("/api/history")
        self.assertEqual(clear_res.status_code, 200)
        hist_after = self.client.get("/api/history").get_json()["history"]
        self.assertEqual(len(hist_after), 0)


if __name__ == "__main__":
    unittest.main()
