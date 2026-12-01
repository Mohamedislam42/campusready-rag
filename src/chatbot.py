"""Orchestrate retrieval-augmented and baseline responses."""
from .document_loader import load_documents
from .chunking import chunk_documents
from .embeddings import EmbeddingService, load_or_create_embeddings
from .retrieval import retrieve
from .llm import HuggingFaceLLM


class CampusReadyBot:
    """End-to-end RAG chatbot orchestrating loading, chunking, embedding, retrieval, and LLM generation."""

    def __init__(
        self,
        documents_dir="data/documents",
        cache_path=".cache/document_embeddings.npy",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 120,
        overlap: int = 25,
        llm=None,
    ):
        self.documents = load_documents(documents_dir)
        self.chunks = chunk_documents(self.documents, chunk_size=chunk_size, overlap=overlap)
        self.embedder = EmbeddingService(embedding_model)
        self.matrix = load_or_create_embeddings(self.chunks, self.embedder, cache_path)
        self.llm = llm or HuggingFaceLLM()

    def answer(self, question, use_rag=True, top_k=4):
        """Answer a user question with RAG enabled or as a baseline LLM call."""
        question = (question or "").strip()
        if not question:
            raise ValueError("Please enter a question.")
        if use_rag:
            hits = retrieve(question, self.chunks, self.matrix, self.embedder, top_k)
            context = "\n\n".join(
                f"[Source: {h['source']} ({h['chunk_id']}) | similarity: {h['score']:.3f}]\n{h['text']}"
                for h in hits
            )
            answer = self.llm.generate(question, context=context)
            return {"answer": answer, "sources": hits, "rag_enabled": True}
        answer = self.llm.generate(question, context=None)
        return {"answer": answer, "sources": [], "rag_enabled": False}
