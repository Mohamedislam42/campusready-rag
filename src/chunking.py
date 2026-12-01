"""Paragraph-aware text chunking with word overlap."""
import re
from typing import Dict, List


def _split_long_words(words: List[str], chunk_size: int, overlap: int) -> List[List[str]]:
    """Split a word list exceeding chunk_size into overlapping windows."""
    windows: List[List[str]] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        windows.append(words[start:end])
        if end == len(words):
            break
        start = end - overlap
    return windows


def chunk_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = 120,
    overlap: int = 25,
) -> List[Dict[str, str]]:
    """Split documents into overlapping, paragraph-aware word chunks."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks: List[Dict[str, str]] = []
    for doc in documents:
        raw_text = doc.get("text", "").strip()
        if not raw_text:
            continue

        paragraphs = [
            " ".join(p.split())
            for p in re.split(r"\n\s*\n", raw_text)
            if p.strip()
        ]
        if not paragraphs:
            continue

        doc_chunks: List[List[str]] = []
        buffer: List[str] = []

        for para in paragraphs:
            para_words = para.split()
            if len(para_words) > chunk_size:
                if buffer:
                    doc_chunks.append(buffer)
                    buffer = []
                windows = _split_long_words(para_words, chunk_size, overlap)
                doc_chunks.extend(windows[:-1])
                buffer = windows[-1]
                continue

            if buffer and len(buffer) + len(para_words) > chunk_size:
                doc_chunks.append(buffer)
                carry = min(overlap, chunk_size - len(para_words))
                prefix = buffer[-carry:] if carry > 0 else []
                buffer = prefix + para_words
            else:
                buffer.extend(para_words)

        if buffer:
            doc_chunks.append(buffer)

        for index, words in enumerate(doc_chunks):
            chunks.append({
                "source": doc["source"],
                "chunk_id": f'{doc["source"]}::chunk-{index}',
                "text": " ".join(words),
            })

    return chunks
