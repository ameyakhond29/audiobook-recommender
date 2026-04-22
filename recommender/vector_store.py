"""ChromaDB vector store helpers for audiobook retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "audiobooks"


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def get_client() -> chromadb.PersistentClient:
    """
    Return a persistent ChromaDB client.

    Prefer the project-local DB, but if it is empty and a parent-folder DB exists
    (from earlier runs), use the populated one so recommendations still work.
    """
    preferred = PROJECT_ROOT / "chroma_db"
    fallback_parent = PROJECT_ROOT.parent / "chroma_db"

    def _count_books(db_path: Path) -> int:
        if not db_path.exists():
            return 0
        try:
            client = chromadb.PersistentClient(path=str(db_path))
            return client.get_or_create_collection(name=COLLECTION_NAME).count()
        except Exception:
            return 0

    preferred_count = _count_books(preferred)
    if preferred_count > 0:
        return chromadb.PersistentClient(path=str(preferred))

    fallback_count = _count_books(fallback_parent)
    if fallback_count > 0:
        return chromadb.PersistentClient(path=str(fallback_parent))

    return chromadb.PersistentClient(path=str(preferred))


def get_collection() -> chromadb.Collection:
    """Return (or create) the audiobook collection."""
    client = get_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)


def insert_books(books_df: pd.DataFrame, batch_size: int = 100) -> None:
    """
    Insert audiobooks with precomputed embeddings into ChromaDB.

    Expected columns:
    - id
    - content
    - embedding
    - title, author, genre, description, rating, num_reviews
    """
    required_columns = {"id", "content", "embedding", "title", "author", "genre", "description"}
    missing = required_columns - set(books_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for insert: {sorted(missing)}")

    collection = get_collection()

    for start in range(0, len(books_df), batch_size):
        chunk = books_df.iloc[start : start + batch_size]

        ids = chunk["id"].astype(str).tolist()
        documents = chunk["content"].astype(str).tolist()
        embeddings = chunk["embedding"].tolist()

        metadatas = []
        for _, row in chunk.iterrows():
            metadatas.append(
                {
                    "title": str(row.get("title", "")),
                    "author": str(row.get("author", "")),
                    "genre": str(row.get("genre", "")),
                    "description": str(row.get("description", "")),
                    "rating": _to_float(row.get("rating")),
                    "num_reviews": int(_to_float(row.get("num_reviews"), default=0)),
                }
            )

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )


def query_similar(query_embedding: list[float], n_results: int = 10) -> list[dict]:
    """Query the collection by embedding and return normalized book dictionaries."""
    collection = get_collection()
    fetch_k = max(n_results * 5, 50)
    results = collection.query(query_embeddings=[query_embedding], n_results=fetch_k)

    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output: list[dict] = []
    for metadata, distance in zip(metadatas, distances):
        output.append(
            {
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "genre": metadata.get("genre", ""),
                "description": metadata.get("description", ""),
                "rating": metadata.get("rating", 0.0),
                "num_reviews": metadata.get("num_reviews", 0),
                "distance": float(distance),
            }
        )

    # Prefer candidates with social proof (ratings/reviews), then backfill.
    with_reviews = [x for x in output if int(x.get("num_reviews", 0)) > 0]
    without_reviews = [x for x in output if int(x.get("num_reviews", 0)) <= 0]
    ranked = with_reviews + without_reviews
    return ranked[:n_results]
