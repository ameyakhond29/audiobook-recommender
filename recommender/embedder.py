"""Embedding utilities powered by sentence-transformers."""

from __future__ import annotations

from typing import Iterable

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_text(text: str) -> list[float]:
    """Embed a single text string into a dense vector."""
    model = get_model()
    vector = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return vector.tolist()


def embed_batch(texts: list[str] | Iterable[str]) -> list[list[float]]:
    """Embed a batch of text strings into dense vectors."""
    model = get_model()
    text_list = list(texts)
    vectors = model.encode(
        text_list,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return vectors.tolist()
