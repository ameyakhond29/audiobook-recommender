"""One-time data ingestion script for audiobook recommendations."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.embedder import embed_batch
from recommender.vector_store import insert_books

REQUIRED_TARGET_COLUMNS = ["title", "author", "description", "genre", "rating", "num_reviews"]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _pick_column(df: pd.DataFrame, candidates: list[str], default: str = "") -> pd.Series:
    lower_map = {col.lower().strip(): col for col in df.columns}
    for key in candidates:
        if key in lower_map:
            return df[lower_map[key]]
    return pd.Series([default] * len(df), index=df.index)


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["title"] = _pick_column(df, ["title", "book_title", "name"])
    out["author"] = _pick_column(df, ["author", "authors", "book_author"])
    out["description"] = _pick_column(
        df, ["description", "summary", "synopsis", "blurb", "narrator"], default=""
    )
    out["genre"] = _pick_column(df, ["genre", "genres", "category", "categories"], default="unknown")
    out["rating"] = _pick_column(df, ["rating", "average_rating", "stars"], default=0.0)
    out["num_reviews"] = _pick_column(
        df, ["num_reviews", "ratings_count", "review_count", "reviews", "ratings"], default=0
    )
    return out


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_schema(df)
    df = df.replace({np.nan: None})
    df = df.dropna(subset=["title", "description"])

    for col in ["title", "author", "description", "genre"]:
        df[col] = df[col].astype(str).map(clean_text)

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0).astype(float)
    df["num_reviews"] = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)

    df["content"] = (
        "title: " + df["title"] + " | genre: " + df["genre"] + " | description: " + df["description"]
    )
    df = df[df["content"].str.len() > 20].reset_index(drop=True)
    df["id"] = [f"book_{i}" for i in range(len(df))]
    return df


def build_embeddings(df: pd.DataFrame, batch_size: int = 100) -> pd.DataFrame:
    all_embeddings: list[list[float]] = []
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        vectors = embed_batch(chunk["content"].tolist())
        all_embeddings.extend(vectors)
    df = df.copy()
    df["embedding"] = all_embeddings
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest audiobook data into ChromaDB.")
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to source CSV (Goodreads/Audible style).",
    )
    parser.add_argument(
        "--save-processed",
        type=str,
        default="data/processed/cleaned_books.csv",
        help="Where to save cleaned tabular data.",
    )
    args = parser.parse_args()

    source = Path(args.input_csv)
    if not source.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {source}")

    raw_df = pd.read_csv(source)
    processed = preprocess(raw_df)
    embedded = build_embeddings(processed, batch_size=100)

    save_path = Path(args.save_processed)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    embedded.drop(columns=["embedding"]).to_csv(save_path, index=False)

    insert_books(embedded)

    print(f"Ingestion complete. Inserted {len(embedded)} books into ChromaDB.")
    print(f"Processed CSV saved to: {save_path}")
    print(f"Columns available: {', '.join(REQUIRED_TARGET_COLUMNS)}")


if __name__ == "__main__":
    main()
