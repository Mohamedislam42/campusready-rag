"""Explicit NumPy cosine similarity and Top-K retrieval."""
import numpy as np

def cosine_similarity(query_vector, document_matrix):
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    matrix = np.asarray(document_matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != q.shape[0]:
        raise ValueError("Query and document embedding dimensions do not match.")
    q_norm = np.linalg.norm(q)
    d_norms = np.linalg.norm(matrix, axis=1)
    denominator = d_norms * q_norm
    scores = np.zeros(matrix.shape[0], dtype=np.float32)
    valid = denominator > 1e-12
    if q_norm > 1e-12:
        scores[valid] = (matrix[valid] @ q) / denominator[valid]
    return np.clip(scores, -1.0, 1.0)

def retrieve(query, chunks, document_matrix, embedding_service, top_k=4):
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not chunks:
        return []
    query_vector = embedding_service.encode([query])[0]
    scores = cosine_similarity(query_vector, document_matrix)
    order = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    return [{**chunks[int(i)], "score": float(scores[int(i)])} for i in order]
