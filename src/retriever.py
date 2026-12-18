"""Lazy, read-only retrieval compatible with the existing normalized FAISS IndexFlatIP."""
from functools import lru_cache
from threading import RLock
import json
import pickle
import numpy as np
from config import FAISS_FILE, METADATA_FILE, METADATA_DIR, MODEL_NAME

_MODEL_LOCK = RLock()

class _PlainDataUnpickler(pickle.Unpickler):
    """Existing store is a list of plain dicts; forbid arbitrary class loading."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unexpected object in metadata; only plain data is supported.")

def load_metadata(path=METADATA_FILE):
    with path.open("rb") as f:
        rows = _PlainDataUnpickler(f).load()
    if not isinstance(rows, list) or not rows:
        raise ValueError("Metadata must contain a nonempty list of chunks.")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not all(k in row for k in ("chunk_id", "paper_id", "title", "source", "page", "text")):
            raise ValueError("Metadata contains a malformed chunk.")
        if row["chunk_id"] in ids or not isinstance(row["text"], str):
            raise ValueError("Metadata contains duplicate chunk IDs or invalid text.")
        if not isinstance(row["page"], int) or row["page"] < 1:
            raise ValueError("Metadata contains an invalid page number.")
        ids.add(row["chunk_id"])
    return rows

@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)

def encode(texts):
    with _MODEL_LOCK:
        return np.ascontiguousarray(get_encoder().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ), dtype=np.float32)

class VectorStore:
    def __init__(self, index, metadata):
        if index.ntotal != len(metadata):
            raise ValueError("FAISS index and metadata counts differ.")
        self.index, self.metadata = index, metadata

    def search_embedding(self, embedding, top_k):
        if not self.index.ntotal:
            return []
        if embedding.ndim != 2 or embedding.shape != (1, self.index.d):
            raise ValueError("Embedding dimension does not match the index.")
        scores, indices = self.index.search(embedding, min(top_k, self.index.ntotal))
        return [dict(self.metadata[int(i)], score=float(s))
                for s, i in zip(scores[0], indices[0]) if 0 <= i < len(self.metadata)]

@lru_cache(maxsize=1)
def get_corpus():
    import faiss
    if not FAISS_FILE.is_file() or not METADATA_FILE.is_file():
        raise FileNotFoundError("Local vector store not found. Use PDF upload or restore Data/vector_store.")
    idx = faiss.read_index(str(FAISS_FILE))
    if idx.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Expected the original inner-product FAISS index.")
    store = VectorStore(idx, load_metadata())
    return store

def retrieve(question, top_k=5, uploaded_stores=(), include_corpus=True):
    question = question.strip()
    if not question or not 1 <= top_k <= 50:
        raise ValueError("Enter a question and choose top_k between 1 and 50.")
    stores = ([get_corpus()] if include_corpus else []) + list(uploaded_stores)
    if not stores:
        return []
    vector = encode([question])
    candidates = [r for store in stores for r in store.search_embedding(vector, top_k)]
    unique = {}
    for result in sorted(candidates, key=lambda r: r["score"], reverse=True):
        unique.setdefault(result["chunk_id"], result)
    return list(unique.values())[:top_k]

def paper_library(metadata):
    """Aggregate the indexed metadata; no chunks.jsonl or PDFs needed."""
    catalog = {}
    path = METADATA_DIR / "papers.json"
    if path.is_file():
        try:
            records = json.loads(path.read_text(encoding="utf-8-sig"))
            for row in records:
                if isinstance(row, dict):
                    pid = str(row.get("id") or row.get("paper_id") or "")
                    if pid:
                        catalog[pid] = row
        except (OSError, ValueError, TypeError):
            pass
    papers = {}
    for chunk in metadata:
        pid = chunk["paper_id"]
        if pid not in papers:
            record = catalog.get(pid, {})
            year = str(record.get("published") or "")[:4]
            papers[pid] = dict(
                paper_id=pid, title=record.get("title") or chunk.get("title") or pid,
                authors=record.get("authors") or chunk.get("authors") or [],
                year=year if year.isdigit() else chunk.get("year"),
                source=chunk.get("source"), chunks=0,
            )
        papers[pid]["chunks"] += 1
    return sorted(papers.values(), key=lambda p: str(p["title"]).casefold())

if __name__ == "__main__":
    while (q := input("Research question (blank to exit): ").strip()):
        for r in retrieve(q):
            print(f"{r['title']} | page {r['page']} | {r['score']:.3f}\n{r['text'][:400]}\n")
