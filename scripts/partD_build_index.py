"""Rebuild the persisted cosine Chroma collection of the help-centre corpus (chroma_store/ is gitignored).

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np

from app.retrieval import CHROMA_DIR, build_collection, corpus, dense_search, embedder

col, vecs = build_collection(CHROMA_DIR)
dim = vecs.shape[1]
assert vecs.shape == (len(corpus()), dim)
assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-6), "vectors are not unit length"
print(f"embedding backend: {embedder().name}; dimension {dim}; all {len(vecs)} vectors unit length (within 1e-6)")
print(f"collection '{col.name}' count = {col.count()} (space: cosine) persisted in {CHROMA_DIR}/")
q = "How long does a refund take?"
hits = dense_search(q, k=3, where={"category": "RF"})
print(f"metadata-filtered query (category = RF): {q!r}")
for doc, sim in hits:
    print(f"  {doc}  similarity {sim:.4f}")
