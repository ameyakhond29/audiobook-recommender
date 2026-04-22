"""Main RAG recommendation pipeline."""

from __future__ import annotations

from recommender.embedder import embed_text
from recommender.llm import generate_reasoning
from recommender.vector_store import query_similar


def recommend(user_query: str) -> list[dict]:
    """Return final top-5 recommendations with LLM reasoning."""
    query_embedding = embed_text(user_query)
    candidates = query_similar(query_embedding=query_embedding, n_results=10)
    final_recommendations = generate_reasoning(user_query=user_query, candidates=candidates)
    return final_recommendations
