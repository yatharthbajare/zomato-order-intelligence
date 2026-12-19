"""Help-centre retrieval for Part D: embeddings, persisted cosine Chroma collection, BM25, hybrid RRF and re-ranking.

Every document is indexed as the string "<doc_id>: <text>" for every retriever and for the threshold guardrail.

Embedding backend (environment variable EMBEDDING_BACKEND):
  * "minilm" (default) -> sentence-transformers/all-MiniLM-L6-v2 (384-d, normalize_embeddings=True); falls back to
                          TF-IDF (and says so) if the model cannot be downloaded or loaded.
  * "tfidf"            -> TF-IDF (word 1-2 grams + character 3-5 grams), L2-normalised, fitted on the 18 indexed strings.
                          This is the brief's documented stand-in for the sentence-embedding model when the Hugging Face hub
                          cannot be reached; it is deterministic, so the index and every figure in the report reproduce exactly.
Re-ranker (environment variable RERANKER): a cross-encoder model id (default cross-encoder/ms-marco-MiniLM-L-6-v2) or
"none" (row (d) then equals row (c)); falls back to "none" if the model cannot be loaded.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_K = 10
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def corpus() -> list[dict]:
    docs = json.load(open(CORPUS_PATH))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]            # the two letters after ZPOL-
    return docs


def doc_ids() -> list[str]:
    return [d["doc_id"] for d in corpus()]


# ------------------------------------------------------------------ embeddings
class TfidfEmbedder:
    name = "tfidf-word1-2+char3-5 (stand-in for all-MiniLM-L6-v2)"

    def __init__(self, texts: list[str]):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._hstack = hstack
        self.word = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        X = self._hstack([self.word.transform(texts), self.char.transform(texts)]).toarray()
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms == 0, 1, norms)


class MiniLMEmbedder:
    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, texts=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=float)


@lru_cache(maxsize=1)
def embedder():
    texts = [d["indexed"] for d in corpus()]
    if os.environ.get("EMBEDDING_BACKEND", "minilm").lower() == "minilm":
        try:
            return MiniLMEmbedder(texts)
        except Exception as exc:
            print(f"[retrieval] all-MiniLM-L6-v2 unavailable ({type(exc).__name__}); using the TF-IDF stand-in")
    return TfidfEmbedder(texts)


def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts)


# ------------------------------------------------------------------ Chroma (cosine)
def build_collection(path: str = CHROMA_DIR):
    import chromadb
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    docs = corpus()
    vecs = embed([d["indexed"] for d in docs])
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vecs.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    return col, vecs


@lru_cache(maxsize=1)
def collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION)


def dense_search(query: str, k: int = TOP_K, where: dict | None = None) -> list[tuple[str, float]]:
    """[(doc_id, cosine similarity = 1 - distance)] from the cosine Chroma collection."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def top_similarity(query: str) -> float:
    hits = dense_search(query, k=1)
    return hits[0][1] if hits else 0.0


# ------------------------------------------------------------------ BM25 (own implementation)
def bm25_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [bm25_tokens(t) for t in texts]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.N
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}   # always > 0
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = bm25_tokens(query)
        out = np.zeros(self.N)
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            out[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


@lru_cache(maxsize=1)
def bm25_index() -> BM25:
    return BM25([d["indexed"] for d in corpus()])


def bm25_search(query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    s = bm25_index().scores(query)
    order = sorted(range(len(s)), key=lambda i: (-s[i], i))
    return [(doc_ids()[i], float(s[i])) for i in order[:k] if s[i] > 0]


# ------------------------------------------------------------------ hybrid + re-rank
def hybrid_search(query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion of the dense and BM25 top 10: 1/(60 + rank_dense) + 1/(60 + rank_bm25)."""
    fused: dict[str, float] = {}
    for hits in (dense_search(query, TOP_K), bm25_search(query, TOP_K)):
        for rank, (doc, _) in enumerate(hits, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (RRF_K + rank)
    order = sorted(fused.items(), key=lambda kv: (-kv[1], doc_ids().index(kv[0])))
    return order[:k]


@lru_cache(maxsize=1)
def cross_encoder():
    name = os.environ.get("RERANKER", DEFAULT_RERANKER)
    if name.lower() == "none":
        return None
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name)
    except Exception as exc:
        print(f"[retrieval] cross-encoder {name} unavailable ({type(exc).__name__}); re-ranked list = hybrid list")
        return None


def reranker_name() -> str:
    return os.environ.get("RERANKER", DEFAULT_RERANKER) if cross_encoder() is not None else "none (identical to hybrid)"


def rerank_search(query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    cands = hybrid_search(query, TOP_K)
    ce = cross_encoder()
    if ce is None:
        return cands[:k]
    text = {d["doc_id"]: d["indexed"] for d in corpus()}
    scores = ce.predict([(query, text[c]) for c, _ in cands])
    order = sorted(zip([c for c, _ in cands], scores), key=lambda kv: -kv[1])
    return [(c, float(s)) for c, s in order[:k]]


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}


def doc_text(doc_id: str) -> str:
    return next(d["indexed"] for d in corpus() if d["doc_id"] == doc_id)
