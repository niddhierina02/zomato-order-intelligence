"""Retrieval over the help-centre corpus: dense (cosine, ChromaDB), BM25, hybrid (RRF), re-ranker.

Backend note (see README): sentence-embedding and cross-encoder models could not be downloaded in the
build environment, so the "dense" vectors are L2-normalised TF-IDF vectors (the documented fallback).
Every function below works the same with real embeddings; only `Embedder` would change.
"""
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
STORE = str(ROOT / "chroma_store")
COLLECTION = "help_center"
EMBEDDING_BACKEND = "tfidf-standin"          # label used in the reports
RRF_K = 60
REFUSAL = "I don't have information about that. Please contact support."


def load_docs():
    raw = json.load(open(ROOT / "data" / "help_center.json"))
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f'{d["doc_id"]}: {d["text"]}',
             "category": d["doc_id"].split("-")[1]} for d in raw]


DOCS = load_docs()
IDS = [d["doc_id"] for d in DOCS]
INDEXED = [d["indexed"] for d in DOCS]


class Embedder:
    """Fit on the corpus once; documents and queries go through the same object."""
    def __init__(self, texts):
        self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", sublinear_tf=True, stop_words="english").fit(texts)
        self.dim = len(self.vec.vocabulary_)

    def embed(self, texts):
        return self.vec.transform(texts).toarray()      # TfidfVectorizer output is already L2-normalised


EMB = Embedder(INDEXED)


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(store=STORE):
    """(Re)build the persisted cosine collection. Returns (collection, vectors)."""
    client = chromadb.PersistentClient(path=store, settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine", "ef_search": 100}})
    vecs = EMB.embed(INDEXED)
    col.add(ids=IDS, embeddings=vecs.tolist(), documents=INDEXED,
            metadatas=[{"category": d["category"]} for d in DOCS])
    return col, vecs


_COL = None
def get_collection(store=STORE):
    """Open the persisted collection, building it first when the folder is missing (e.g. in a fresh container)."""
    global _COL
    if _COL is None:
        client = chromadb.PersistentClient(path=store, settings=Settings(anonymized_telemetry=False))
        try:
            _COL = client.get_collection(COLLECTION)
        except Exception:
            _COL, _ = build_index(store)
    return _COL


def dense_search(query, k=10, where=None):
    """[(doc_id, cosine similarity)] best first. Similarity = 1 - Chroma cosine distance.
    All documents are fetched and sorted here (ties, e.g. several documents with similarity 0, are broken by
    doc_id) so the ranking is identical on every run; the index only holds 18 vectors."""
    col = get_collection()
    n = col.count() if where is None else len(col.get(where=where)["ids"])
    r = col.query(query_embeddings=EMB.embed([query]).tolist(), n_results=n, where=where)
    pairs = [(i, round(1.0 - d, 9)) for i, d in zip(r["ids"][0], r["distances"][0])]
    pairs.sort(key=lambda t: (-t[1], t[0]))
    return pairs[:k]


_BM25 = BM25Okapi([tokenize(t) for t in INDEXED])
def bm25_search(query, k=10):
    scores = _BM25.get_scores(tokenize(query))
    order = np.argsort(-scores, kind="stable")[:k]
    return [(IDS[i], float(scores[i])) for i in order if scores[i] > 0]


def rrf(rankings, k=RRF_K):
    """Reciprocal rank fusion of several ranked id lists: sum of 1/(k + rank)."""
    score = {}
    for ranking in rankings:
        for r, doc_id in enumerate(ranking, 1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))


def hybrid_search(query, k=10):
    d = [i for i, _ in dense_search(query, 10)]
    b = [i for i, _ in bm25_search(query, 10)]
    return rrf([d, b])[:k]


def rerank_search(query, k=10):
    """Cross-encoder re-ranking of the hybrid top 10. No cross-encoder could be downloaded in the build
    environment, so this returns the hybrid order unchanged (row (d) == row (c), stated in the README)."""
    return hybrid_search(query, k)


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}


def retrieve(query, method="hybrid", k=10):
    return [i for i, _ in RETRIEVERS[method](query, k)]


def doc_text(doc_id):
    return next(d["text"] for d in DOCS if d["doc_id"] == doc_id)
