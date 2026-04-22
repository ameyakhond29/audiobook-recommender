"""Streamlit frontend for the audiobook recommendation engine."""

from __future__ import annotations

import streamlit as st

from recommender.embedder import get_model
from recommender.pipeline import recommend
from recommender.vector_store import get_collection

st.set_page_config(page_title="Audiobook Recommender", page_icon="🎧", layout="wide")


@st.cache_resource
def load_embedder():
    """Cache sentence-transformers model across reruns."""
    return get_model()


@st.cache_resource
def load_chroma_collection():
    """Cache ChromaDB collection across reruns."""
    return get_collection()


def _warm_resources() -> None:
    load_embedder()
    load_chroma_collection()


def render_sidebar() -> None:
    st.sidebar.title("Try a vibe")
    examples = [
        "I want something like Harry Potter but darker and for adults.",
        "Give me a feel-good romance with witty characters.",
        "Recommend a thriller with unreliable narrators.",
        "I want epic fantasy with political intrigue and big worldbuilding.",
        "Suggest a short nonfiction audiobook about productivity.",
    ]

    for i, example in enumerate(examples):
        if st.sidebar.button(example, key=f"example_{i}"):
            st.session_state["query"] = example


def render_results(results: list[dict]) -> None:
    for item in results:
        with st.container(border=True):
            st.markdown(f"### **{item.get('title', 'Untitled')}**")
            st.caption(f"{item.get('author', 'Unknown author')} • {item.get('genre', 'Unknown genre')}")
            rating = item.get("rating", "N/A")
            num_reviews = item.get("num_reviews", 0)
            st.write(f"⭐ {rating}  •  🗣️ {num_reviews} reviews")
            st.markdown("**Why this book**")
            st.markdown(f"*{item.get('reason', 'No explanation available.')}*")


def main() -> None:
    _warm_resources()
    render_sidebar()

    st.title("🎧 Audiobook Recommender")
    st.subheader("Describe what you're in the mood for...")

    query = st.text_area(
        "Your query",
        value=st.session_state.get("query", ""),
        placeholder="I want something atmospheric like The Night Circus, but with mystery...",
        height=140,
        label_visibility="collapsed",
    )

    if st.button("Find My Next Listen", type="primary"):
        if not query.strip():
            st.warning("Please describe what you are looking for.")
            return
        with st.spinner("Finding your next listen..."):
            try:
                results = recommend(query)
            except Exception as exc:
                st.error(f"Could not generate recommendations: {exc}")
                return
        if not results:
            st.info("No recommendations found. Try a different query.")
            return
        render_results(results)


if __name__ == "__main__":
    main()
