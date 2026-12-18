"""Vector-store access (Chroma, persisted on disk by the ingestion script)."""
from functools import lru_cache

from arag.config import settings


@lru_cache
def get_store():
    from langchain_chroma import Chroma

    from arag.llm import get_embeddings

    if not settings.chroma_dir.exists():
        raise RuntimeError("Vector store not found. Run: python -m arag.ingestion.ingest")
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def search(query: str, k: int) -> list[dict]:
    hits = get_store().similarity_search_with_relevance_scores(query, k=k)
    return [
        {"doc_id": d.metadata["doc_id"], "title": d.metadata["title"], "content": d.page_content, "score": round(s, 3)}
        for d, s in hits
    ]
