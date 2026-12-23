"""Configuration for the layout-aware local RAG pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = Path(os.getenv("RAG_DOCUMENTS", ROOT / "data/documents/uploads")).resolve()
STORAGE = Path(os.getenv("RAG_STORAGE", ROOT / "data/chroma_v2")).resolve()
EMBED = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")
MODEL = os.getenv("RAG_MODEL", "qwen3:4b")
VISION = os.getenv("RAG_VISION_MODEL", "qwen3-vl:2b").strip()
LANG = os.getenv("RAG_OCR_LANGUAGE", "eng")
REFUSAL = "I don't have enough information in the document."
CHILD_WORDS = int(os.getenv("RAG_CHUNK_WORDS", "165"))
CONTEXT_CHARS = int(os.getenv("RAG_CONTEXT_CHARS", "14500"))
RERANK_LIMIT = int(os.getenv("RAG_RERANK_LIMIT", "12"))
if CHILD_WORDS < 24 or CONTEXT_CHARS < 1000 or RERANK_LIMIT < 1:
    raise ValueError("Invalid RAG chunk, context or reranking limits.")
