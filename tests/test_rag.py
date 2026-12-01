import numpy as np
import pytest
from pathlib import Path
from src.chunking import chunk_documents
from src.document_loader import load_documents
from src.embeddings import load_or_create_embeddings
from src.retrieval import cosine_similarity, retrieve


def test_chunking_preserves_source_and_overlap():
    docs = [{"source": "a.txt", "text": "one two three four five six"}]
    chunks = chunk_documents(docs, chunk_size=4, overlap=1)
    assert len(chunks) == 2
    assert chunks[0]["source"] == "a.txt"
    assert chunks[1]["text"].startswith("four")


def test_paragraph_aware_chunking_splits_multi_paragraph_docs():
    p1 = " ".join(f"alpha{i}" for i in range(6))
    p2 = " ".join(f"beta{i}" for i in range(6))
    p3 = " ".join(f"gamma{i}" for i in range(6))
    docs = [{"source": "multi.md", "text": f"{p1}\n\n{p2}\n\n{p3}"}]
    chunks = chunk_documents(docs, chunk_size=10, overlap=2)
    assert len(chunks) == 3
    assert chunks[0]["text"] == p1
    assert chunks[1]["text"].startswith("alpha4 alpha5 beta0")
    assert chunks[2]["text"].startswith("beta4 beta5 gamma0")


def test_knowledge_base_has_at_least_20_docs_and_splits_into_chunks():
    docs_dir = Path(__file__).resolve().parents[1] / "data/documents"
    docs = load_documents(docs_dir)
    assert len(docs) >= 20
    chunks = chunk_documents(docs)
    assert len(chunks) > len(docs)


def test_embedding_cache_invalidates_on_text_change(tmp_path):
    class CountingEmbedder:
        model_name = "fake-model"

        def __init__(self):
            self.calls = 0

        def encode(self, texts):
            self.calls += 1
            return np.ones((len(texts), 3), dtype=np.float32) * self.calls

    cache_file = tmp_path / "emb.npy"
    embedder = CountingEmbedder()
    c1 = [{"text": "hello world"}]
    v1 = load_or_create_embeddings(c1, embedder, cache_file)
    v1_cached = load_or_create_embeddings(c1, embedder, cache_file)
    assert embedder.calls == 1
    assert np.allclose(v1, v1_cached)

    c2 = [{"text": "changed text"}]
    v2 = load_or_create_embeddings(c2, embedder, cache_file)
    assert embedder.calls == 2
    assert not np.allclose(v1, v2)


def test_cosine_similarity_known_values_and_zero_vector():
    matrix = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
    scores = cosine_similarity(np.array([1, 0]), matrix)
    assert np.allclose(scores, [1, 0, 0])


def test_cosine_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], np.ones((3, 3)))


class FakeEmbedder:
    def encode(self, texts):
        return np.array([[1, 0]], dtype=np.float32)


def test_top_k_retrieval_orders_by_similarity():
    chunks = [
        {"source": "a", "chunk_id": "a0", "text": "first"},
        {"source": "b", "chunk_id": "b0", "text": "second"},
    ]
    matrix = np.array([[0, 1], [1, 0]], dtype=np.float32)
    result = retrieve("query", chunks, matrix, FakeEmbedder(), top_k=1)
    assert len(result) == 1
    assert result[0]["source"] == "b"
    assert result[0]["score"] == pytest.approx(1.0)
