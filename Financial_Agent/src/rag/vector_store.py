"""Loads the curated knowledge base, chunks it, and builds/queries a FAISS
vector index. Embeddings are injected so this module can be unit-tested
without calling a real embedding API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.core.config import Settings, get_settings

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass(frozen=True)
class Citation:
    title: str
    category: str
    source: str


def _parse_markdown(path: Path) -> tuple[dict, str]:
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {"title": path.stem, "category": "uncategorized", "source": "unknown"}, raw
    front, body = match.groups()
    meta = {}
    for line in front.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body.strip()


def load_documents(knowledge_base_dir: Path) -> list[Document]:
    """Reads every .md file in the knowledge base into a Document with
    title/category/source metadata (used later for citations)."""
    docs = []
    for path in sorted(knowledge_base_dir.glob("*.md")):
        meta, body = _parse_markdown(path)
        docs.append(
            Document(
                page_content=body,
                metadata={
                    "title": meta.get("title", path.stem),
                    "category": meta.get("category", "uncategorized"),
                    "source": meta.get("source", "unknown"),
                    "file": path.name,
                },
            )
        )
    return docs


def chunk_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


class KnowledgeBase:
    """Thin wrapper around a FAISS index built from the curated KB."""

    def __init__(self, embeddings, settings: Settings | None = None):
        self.embeddings = embeddings
        self.settings = settings or get_settings()
        self._store = None

    def build(self, persist: bool = True):
        docs = load_documents(self.settings.knowledge_base_dir)
        if not docs:
            raise ValueError(
                f"No knowledge base articles found in {self.settings.knowledge_base_dir}"
            )
        chunks = chunk_documents(
            docs, self.settings.chunk_size, self.settings.chunk_overlap
        )
        from langchain_community.vectorstores import FAISS

        self._store = FAISS.from_documents(chunks, self.embeddings)
        if persist:
            self.settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
            self._store.save_local(str(self.settings.faiss_index_dir))
        return self

    def load(self):
        from langchain_community.vectorstores import FAISS

        self._store = FAISS.load_local(
            str(self.settings.faiss_index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return self

    def load_or_build(self):
        index_file = self.settings.faiss_index_dir / "index.faiss"
        if index_file.exists():
            return self.load()
        return self.build()

    def ensure_ready(self):
        """Lazily loads/builds the index on first use, so constructing a
        KnowledgeBase doesn't require an embeddings API call up front."""
        if self._store is None:
            self.load_or_build()
        return self

    def retrieve(self, query: str, k: int | None = None) -> list[tuple[Document, Citation]]:
        if self._store is None:
            raise RuntimeError("Call build()/load()/load_or_build() before retrieve().")
        k = k or self.settings.rag_top_k
        results = self._store.similarity_search(query, k=k)
        return [
            (
                doc,
                Citation(
                    title=doc.metadata["title"],
                    category=doc.metadata["category"],
                    source=doc.metadata["source"],
                ),
            )
            for doc in results
        ]
