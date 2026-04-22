"""Evaluation utilities for recommendation quality."""

from __future__ import annotations

import math

import pandas as pd

from recommender.pipeline import recommend


def precision_at_k(recommended: list[str], relevant: set[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int = 5) -> float:
    top_k = recommended[:k]
    if not top_k:
        return 0.0

    dcg = 0.0
    for idx, item in enumerate(top_k):
        rel = 1.0 if item in relevant else 0.0
        dcg += rel / math.log2(idx + 2)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


TEST_QUERIES = [
    {
        "query": "Dark wizard school fantasy for adults",
        "relevant_titles": {"the name of the wind", "the magicians", "assassin s apprentice"},
    },
    {
        "query": "Feel-good romantic comedy with witty banter",
        "relevant_titles": {"the hating game", "beach read", "red white royal blue"},
    },
    {
        "query": "Fast-paced detective thriller with twists",
        "relevant_titles": {"gone girl", "the girl on the train", "the silent patient"},
    },
    {
        "query": "Epic fantasy with kingdoms and political intrigue",
        "relevant_titles": {"a game of thrones", "the way of kings", "the blade itself"},
    },
    {
        "query": "Science fiction about first contact",
        "relevant_titles": {"project hail mary", "the three body problem", "contact"},
    },
    {
        "query": "Personal growth nonfiction and better habits",
        "relevant_titles": {"atomic habits", "deep work", "the power of habit"},
    },
    {
        "query": "Historical fiction set in wartime with emotional depth",
        "relevant_titles": {"all the light we cannot see", "the book thief", "the nightingale"},
    },
    {
        "query": "Cozy mystery in a small town",
        "relevant_titles": {"still life", "the thursday murder club", "arsenic and adobo"},
    },
    {
        "query": "Horror with psychological tension",
        "relevant_titles": {"the shining", "mexican gothic", "bird box"},
    },
    {
        "query": "Accessible introductory economics audiobook",
        "relevant_titles": {"freakonomics", "naked economics", "basic economics"},
    },
]


def run_evaluation(k: int = 5) -> pd.DataFrame:
    rows = []
    for item in TEST_QUERIES:
        query = item["query"]
        relevant = {title.lower() for title in item["relevant_titles"]}
        recs = recommend(query)
        recommended_titles = [x.get("title", "").lower() for x in recs]

        p_at_k = precision_at_k(recommended_titles, relevant, k=k)
        ndcg = ndcg_at_k(recommended_titles, relevant, k=k)
        rows.append({"query": query, f"precision@{k}": p_at_k, f"ndcg@{k}": ndcg})

    return pd.DataFrame(rows)


def main() -> None:
    df = run_evaluation(k=5)
    avg_precision = df["precision@5"].mean()
    avg_ndcg = df["ndcg@5"].mean()

    print("Evaluation Summary")
    print(df.to_string(index=False))
    print("\nOverall Metrics")
    print(f"Average Precision@5: {avg_precision:.4f}")
    print(f"Average NDCG@5: {avg_ndcg:.4f}")


if __name__ == "__main__":
    main()
