"""Gemini-powered reranking and recommendation explanations."""

from __future__ import annotations

import json
import os
import re

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

MODEL_CANDIDATES = [
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
    "gemini-2.0-flash",
]


def _serialize_candidates(candidates: list[dict]) -> str:
    payload = []
    for item in candidates:
        payload.append(
            {
                "title": item.get("title", ""),
                "author": item.get("author", ""),
                "genre": item.get("genre", ""),
                "description": item.get("description", ""),
                "rating": item.get("rating", 0.0),
                "num_reviews": item.get("num_reviews", 0),
                "distance": item.get("distance", 0.0),
            }
        )
    return json.dumps(payload, ensure_ascii=True)


def _fallback_recommendations(candidates: list[dict]) -> list[dict]:
    top = sorted(candidates, key=lambda x: x.get("distance", 9999.0))[:5]
    fallback = []
    for item in top:
        genre = item.get("genre", "unknown")
        rating = item.get("rating", 0.0)
        num_reviews = int(item.get("num_reviews", 0))
        distance = item.get("distance", 0.0)
        fallback.append(
            {
                "title": item.get("title", ""),
                "author": item.get("author", ""),
                "genre": genre,
                "rating": rating,
                "num_reviews": num_reviews,
                "reason": (
                    f"This title ranked highly by semantic similarity to your request. "
                    f"It is tagged as {genre} with rating {rating}, {num_reviews} reviews, and similarity distance {distance:.3f}."
                ),
            }
        )
    return fallback


def _extract_json_array(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    if text.startswith("[") and text.endswith("]"):
        return text
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _resolve_model_name() -> str:
    try:
        available = {m.name.split("/")[-1] for m in genai.list_models()}
    except Exception:
        available = set()

    for name in MODEL_CANDIDATES:
        if not available or name in available:
            return name
    return MODEL_CANDIDATES[0]


def generate_reasoning(user_query: str, candidates: list[dict]) -> list[dict]:
    """
    Ask Gemini to rerank candidates and provide short match explanations.

    Returns 5 dictionaries:
    {title, author, genre, rating, reason}
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _fallback_recommendations(candidates)

    prompt = f"""
You are an audiobook recommendation assistant.
Given a user query and candidate audiobooks, choose the best 5 matches.
For each pick, include exactly:
- title
- author
- genre
- rating
- num_reviews
- reason (exactly 2 sentences about why it matches)

Rules:
- Respond ONLY in JSON.
- No markdown.
- No backticks.
- Output format must be a JSON array of exactly 5 objects.
- Use only items from the provided candidate list.

User query:
{user_query}

Candidate books:
{_serialize_candidates(candidates)}
""".strip()

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(_resolve_model_name())
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"},
        )
        raw_text = (response.text or "").strip()
        parsed = json.loads(_extract_json_array(raw_text))
        if not isinstance(parsed, list):
            raise ValueError("Gemini response is not a list.")

        cleaned = []
        for item in parsed[:5]:
            cleaned.append(
                {
                    "title": str(item.get("title", "")),
                    "author": str(item.get("author", "")),
                    "genre": str(item.get("genre", "")),
                    "rating": item.get("rating", 0.0),
                    "num_reviews": int(item.get("num_reviews", 0)),
                    "reason": str(item.get("reason", "")),
                }
            )

        if len(cleaned) < 5:
            return _fallback_recommendations(candidates)
        return cleaned
    except Exception:
        return _fallback_recommendations(candidates)
