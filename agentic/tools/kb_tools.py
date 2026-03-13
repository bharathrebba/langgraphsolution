"""
agentic/tools/kb_tools.py

Knowledge base search using ChromaDB with built-in ONNX embeddings.
No API key, no PyTorch required.
"""

import sqlite3
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

_ROOT = Path(__file__).resolve().parent.parent.parent
_CORE_DB = _ROOT / "data" / "core" / "core.db"
_CHROMA_PATH = str(_ROOT / "data" / "models" / "chroma_db")
_COLLECTION = "support_kb"

_EMBED_FN = DefaultEmbeddingFunction()

# Confidence threshold — below this, escalate
KB_CONFIDENCE_THRESHOLD = 0.45


class KBTools:
    """Knowledge base search and retrieval."""

    def __init__(self):
        self._chroma = chromadb.PersistentClient(path=_CHROMA_PATH)
        try:
            self._collection = self._chroma.get_collection(
                _COLLECTION, embedding_function=_EMBED_FN
            )
        except Exception:
            self._collection = None

    def _embed(self, text: str) -> list:
        return _EMBED_FN([text])[0]

    # ── search_kb ─────────────────────────────────────────────────────────────

    @property
    def search_kb_schema(self):
        return {
            "name": "search_kb",
            "description": "Semantic search over the CultPass support knowledge base. Returns relevant articles with confidence scores.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query":           {"type": "string"},
                    "n_results":       {"type": "integer", "description": "Number of results (default 4)"},
                    "category_filter": {"type": "string", "description": "Optional: billing, access, technical, etc."},
                },
                "required": ["query"],
            },
        }

    def search_kb(self, query: str, n_results: int = 4,
                  category_filter: Optional[str] = None) -> dict:
        if self._collection is None:
            return {"articles": [], "top_confidence": 0.0, "sufficient": False}

        where = {"category": category_filter} if category_filter else None
        results = self._collection.query(
            query_embeddings=[self._embed(query)],
            n_results=min(n_results, max(1, self._collection.count())),
            where=where,
            include=["metadatas", "distances", "documents"],
        )

        articles = []
        if results and results["ids"] and results["ids"][0]:
            for i, aid in enumerate(results["ids"][0]):
                similarity = 1 - results["distances"][0][i]
                if similarity < 0.2:
                    continue
                meta = results["metadatas"][0][i]
                articles.append({
                    "article_id":       aid,
                    "title":            meta.get("title", ""),
                    "category":         meta.get("category", ""),
                    "subcategory":      meta.get("subcategory", ""),
                    "summary":          meta.get("summary", ""),
                    "resolution_type":  meta.get("resolution_type", ""),
                    "escalate_if_unresolved": meta.get("escalate_if_unresolved", "false") == "true",
                    "confidence":       round(similarity, 4),
                    "excerpt":          (results["documents"][0][i] or "")[:400],
                })

        top_confidence = articles[0]["confidence"] if articles else 0.0
        return {
            "articles": articles,
            "top_confidence": top_confidence,
            "sufficient": top_confidence >= KB_CONFIDENCE_THRESHOLD,
        }

    # ── get_article ───────────────────────────────────────────────────────────

    @property
    def get_article_schema(self):
        return {
            "name": "get_article",
            "description": "Retrieve full content of a specific KB article by ID.",
            "input_schema": {
                "type": "object",
                "properties": {"article_id": {"type": "string"}},
                "required": ["article_id"],
            },
        }

    def get_article(self, article_id: str) -> dict:
        conn = sqlite3.connect(str(_CORE_DB))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM kb_articles WHERE article_id=?", (article_id,)
        ).fetchone()
        conn.close()
        if not row:
            return {"status": "not_found"}
        return {"status": "found", "article": dict(row)}

    def run(self, tool_name: str, tool_input: dict):
        return {
            "search_kb": lambda i: self.search_kb(**i),
            "get_article": lambda i: self.get_article(**i),
        }[tool_name](tool_input)
