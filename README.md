# Audiobook Recommendation Engine (RAG + NLP + LLM)

This project is an end-to-end audiobook recommendation system that combines:
- semantic retrieval (Sentence Transformers + ChromaDB),
- LLM reasoning and reranking (Google Gemini 1.5 Flash),
- and a Streamlit UI for natural-language recommendations.

Example query:
`I want something like Harry Potter but darker and for adults.`

The app returns the top 5 recommendations with short reasoning for each match.

## Project Structure

```text
audiobook-recommender/
├── app.py
├── recommender/
│   ├── __init__.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── llm.py
│   └── pipeline.py
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
│   └── ingest.py
├── evaluation/
│   └── evaluate.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Setup

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Gemini API key in `.env`:

```bash
GEMINI_API_KEY=your_api_key_here
```

4. Put your dataset CSV in `data/raw/`.

## Dataset

Use either:
- [Audible Dataset (Kaggle)](https://www.kaggle.com/)
- [Goodreads Books Dataset (Kaggle)](https://www.kaggle.com/)

Your CSV should contain at least these logical fields:
`title`, `author`, `description`, `genre`, `rating`  
The ingestion script automatically maps common variant column names (for example `average_rating`, `authors`, `categories`).

## Ingest Data into ChromaDB

Run from project root:

```bash
python scripts/ingest.py --input-csv data/raw/your_books.csv
```

This will:
- clean and normalize text,
- build `content = title + genre + description`,
- batch-embed in chunks of 100,
- and upsert to persistent ChromaDB collection `audiobooks` in `./chroma_db/`.

## Run Streamlit App

```bash
streamlit run app.py
```

## Evaluate Retrieval Quality

```bash
python evaluation/evaluate.py
```

This prints:
- per-query `Precision@5`
- per-query `NDCG@5`
- averages across 10 test queries

## Example Queries

- I want something like Harry Potter but darker and for adults.
- Give me a cozy mystery with smart humor.
- Recommend a fast-paced psychological thriller with twists.
- I want romantic fantasy with emotional depth.
- Suggest an inspiring nonfiction audiobook about habits.

## Architecture (ASCII)

```text
User Query
   |
   v
Streamlit UI (app.py)
   |
   v
RAG Pipeline (pipeline.py)
   |
   +--> Embed Query (embedder.py, all-MiniLM-L6-v2)
   |
   +--> Retrieve Top-10 Similar (vector_store.py, ChromaDB)
   |
   +--> Rerank + Explain Top-5 (llm.py, Gemini 1.5 Flash)
   |
   v
Recommendations + Reasons in UI
```

## Notes

- ChromaDB storage is persistent, so embeddings survive restarts.
- If Gemini fails or API key is missing, the system falls back to top-5 by vector similarity.
- `.env` is ignored by git to avoid leaking secrets.
