"""Sentence-transformer embeddings with hash-validated local caching."""
import hashlib
import json
from pathlib import Path
import numpy as np


class EmbeddingService:
    """Wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install -r requirements.txt") from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        """Encode an iterable of strings into a float32 NumPy matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.asarray(
            self.model.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


def _corpus_fingerprint(texts, model_name: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for text in texts:
        hasher.update(b"\x00")
        hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def load_or_create_embeddings(chunks, service, cache_path):
    """Load cached chunk embeddings if corpus & model match, otherwise recompute."""
    cache = Path(cache_path)
    meta_path = cache.with_suffix(".meta.json")
    cache.parent.mkdir(parents=True, exist_ok=True)

    texts = [c["text"] for c in chunks]
    model_name = getattr(service, "model_name", "unknown")
    fingerprint = _corpus_fingerprint(texts, model_name)

    if cache.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            saved = np.load(cache, allow_pickle=False)
            if (
                meta.get("fingerprint") == fingerprint
                and meta.get("count") == len(texts)
                and saved.shape[0] == len(texts)
            ):
                return saved.astype(np.float32)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    vectors = service.encode(texts)
    np.save(cache, vectors)
    meta_path.write_text(
        json.dumps({"model": model_name, "count": len(texts), "fingerprint": fingerprint}, indent=2),
        encoding="utf-8",
    )
    return vectors
