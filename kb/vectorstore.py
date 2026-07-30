"""Vector store for the verified cultural-norm knowledge base (reused from
Task 3). Chroma locally (course requirement); Qdrant adapter kept for the
deployment story. app/agent code only calls retrieve(), so the backend swaps
via VECTOR_BACKEND in .env with zero code changes.
"""
from __future__ import annotations

from config import (COLLECTION_NAME, EMBEDDING_FOLDER, QDRANT_API_KEY,
                    QDRANT_URL, RELEVANCE_THRESHOLD, TOP_K, VECTOR_BACKEND)


class ChromaStore:
    """Local persistent ChromaDB with its default all-MiniLM-L6-v2 embeddings."""

    def __init__(self):
        import chromadb
        self._client = chromadb.PersistentClient(path=EMBEDDING_FOLDER)
        self._col = self._client.get_or_create_collection(COLLECTION_NAME)

    def add(self, ids, documents, metadatas):
        self._col.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, text, top_k=TOP_K):
        res = self._col.query(query_texts=[text], n_results=top_k)
        return [{"text": d, "metadata": m, "distance": dist}
                for d, m, dist in zip(res["documents"][0],
                                      res["metadatas"][0],
                                      res["distances"][0])]

    def count(self):
        return self._col.count()


class QdrantStore:
    """Qdrant Cloud adapter (deployment); fastembed embeds locally."""

    def __init__(self):
        from qdrant_client import QdrantClient
        self._client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        self._name = COLLECTION_NAME

    def add(self, ids, documents, metadatas):
        self._client.add(collection_name=self._name, documents=documents,
                         metadata=metadatas,
                         ids=[abs(hash(i)) % (10 ** 12) for i in ids])

    def query(self, text, top_k=TOP_K):
        res = self._client.query(collection_name=self._name, query_text=text,
                                 limit=top_k)
        return [{"text": p.document, "metadata": p.metadata or {},
                 "distance": 1 - (p.score or 0)} for p in res]

    def count(self):
        return self._client.count(self._name).count


_store = None


def get_store():
    global _store
    if _store is None:
        _store = QdrantStore() if VECTOR_BACKEND == "qdrant" else ChromaStore()
    return _store


def retrieve(question: str, top_k: int = TOP_K) -> tuple[str, list[dict]]:
    """Query the KB; return (prompt-ready context, structured citations).
    Hits farther than RELEVANCE_THRESHOLD are dropped so an India query does
    not get Amsterdam cards stuffed in."""
    hits = get_store().query(question, top_k=top_k)
    hits = [h for h in hits if h.get("distance", 0.0) <= RELEVANCE_THRESHOLD]
    blocks, sources = [], []
    for i, hit in enumerate(hits, start=1):
        meta = hit["metadata"] or {}
        tag = f"S{i}"
        header = f"[{tag}] source={meta.get('source', '?')}"
        if meta.get("culture") and meta["culture"] != "Global":
            header += f" | culture={meta['culture']}"
        if meta.get("effective_date"):
            header += f" | effective_date={meta['effective_date']}"
        blocks.append(f"{header}\n{hit['text']}")
        sources.append({
            "tag": tag,
            "source": meta.get("source", "?"),
            "culture": meta.get("culture", ""),
            "effective_date": meta.get("effective_date", ""),
            "snippet": hit["text"][:200],
            "distance": round(hit.get("distance", 0.0), 4),
        })
    context = "\n\n".join(blocks) if blocks else "(no verified norms found)"
    return context, sources
