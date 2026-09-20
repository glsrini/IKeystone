from langchain_core.embeddings import Embeddings

from src.core.config import get_settings
from src.rag.vector_store import KnowledgeBase, chunk_documents, load_documents


class FakeEmbeddings(Embeddings):
    """Deterministic, hash-based embeddings - no network/API calls."""

    def _vector(self, text: str) -> list[float]:
        h = abs(hash(text))
        return [((h >> (8 * i)) & 0xFF) / 255.0 for i in range(16)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_load_documents_parses_frontmatter():
    settings = get_settings()
    docs = load_documents(settings.knowledge_base_dir)

    assert len(docs) >= 15
    for doc in docs:
        assert doc.metadata["title"]
        assert doc.metadata["category"]
        assert doc.metadata["source"]
        assert doc.page_content.strip()


def test_chunking_splits_long_articles():
    settings = get_settings()
    docs = load_documents(settings.knowledge_base_dir)
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > len(docs)
    for chunk in chunks:
        assert len(chunk.page_content) <= 260  # allows splitter overshoot at boundaries
        assert chunk.metadata["title"]


def test_knowledge_base_retrieve_returns_citations():
    settings = get_settings()
    kb = KnowledgeBase(embeddings=FakeEmbeddings(), settings=settings)
    kb.build(persist=False)

    results = kb.retrieve("diversification and asset allocation", k=3)

    assert len(results) == 3
    for doc, citation in results:
        assert citation.title
        assert citation.source
        assert doc.page_content
