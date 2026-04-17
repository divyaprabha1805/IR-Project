"""
Upgraded semantic retrieval engine.

Primary source: CNN/DailyMail dataset (HuggingFace) — 5,000 articles.
FAISS index is precomputed and saved to disk for instant reuse.
"""
import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_retriever_cache: dict = {}

# Paths for disk-cached index
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "faiss_cache")
_INDEX_PATH = os.path.join(_CACHE_DIR, "index.faiss")
_ARTICLES_PATH = os.path.join(_CACHE_DIR, "articles.json")
_FALLBACK_DATASET = os.path.join(os.path.dirname(__file__), "local_dataset.json")

# Similarity threshold below which online fallback is triggered
ONLINE_FALLBACK_THRESHOLD = 0.35

# Number of CNN/DailyMail articles to load (keep low for fast indexing)
_CNN_SAMPLE_SIZE = 5000


def _extract_headline(article_text: str) -> str:
    """Extracts the first sentence as the headline."""
    for sep in [".", "!", "?"]:
        idx = article_text.find(sep)
        if idx > 20:
            return article_text[:idx].strip()
    return article_text[:80].strip()


def _build_index_from_cnn(model: SentenceTransformer) -> tuple[faiss.Index, list]:
    """Builds the FAISS index from CNN/DailyMail and saves to disk."""
    from datasets import load_dataset

    os.makedirs(_CACHE_DIR, exist_ok=True)

    print(f"[Retriever] Loading {_CNN_SAMPLE_SIZE} articles from CNN/DailyMail...")
    ds = load_dataset(
        "cnn_dailymail", "3.0.0",
        split=f"train[:{_CNN_SAMPLE_SIZE}]",
        trust_remote_code=True,
    )

    articles = []
    for i, row in enumerate(ds):
        content = row.get("article", "")
        highlights = row.get("highlights", "")
        headline = _extract_headline(content)
        article = {
            "id": f"cnn_{i:05d}",
            "headline": headline,
            "content": content[:400],          # truncate for storage
            "summary": highlights,
            "source": "CNN/DailyMail",
            "url": f"https://huggingface.co/datasets/cnn_dailymail#article-{i}",
            "keywords": "",
            "similarity_score": 0.0,
        }
        articles.append(article)

    print(f"[Retriever] Embedding {len(articles)} articles...")
    # Embed headline + first 150 chars of highlights for compact, meaningful vectors
    texts = [f"{a['headline']} {a['summary'][:150]}" for a in articles]
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=64,
    ).astype(np.float32)

    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Persist
    faiss.write_index(index, _INDEX_PATH)
    with open(_ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False)

    print(f"[Retriever] FAISS index saved to: {_INDEX_PATH}")
    return index, articles


def _build_index_from_fallback(model: SentenceTransformer) -> tuple[faiss.Index, list]:
    """Fallback: build a small in-memory index from the curated local_dataset.json."""
    with open(_FALLBACK_DATASET, "r", encoding="utf-8") as f:
        articles = json.load(f)

    texts = [f"{a['headline']} {a.get('keywords', '')}" for a in articles]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, articles


def load_retriever(force_rebuild: bool = False):
    """
    Loads sentence-transformer model and FAISS index.
    
    Priority:
    1. In-memory cache (fastest)
    2. Disk cache at faiss_cache/ (fast)
    3. Build from CNN/DailyMail (slow, first time only)
    4. Fallback to local_dataset.json (if CNN fails)
    
    Returns: (model, index, articles, embeddings_placeholder)
    """
    if not force_rebuild and "index" in _retriever_cache:
        return (
            _retriever_cache["model"],
            _retriever_cache["index"],
            _retriever_cache["articles"],
            None,
        )

    model = SentenceTransformer("all-MiniLM-L6-v2")

    if not force_rebuild and os.path.exists(_INDEX_PATH) and os.path.exists(_ARTICLES_PATH):
        # Load from disk cache
        index = faiss.read_index(_INDEX_PATH)
        with open(_ARTICLES_PATH, "r", encoding="utf-8") as f:
            articles = json.load(f)
        print(f"[Retriever] Loaded cached FAISS index ({index.ntotal} articles).")
    else:
        try:
            index, articles = _build_index_from_cnn(model)
        except Exception as e:
            print(f"[Retriever] CNN/DailyMail failed ({e}), using fallback dataset.")
            index, articles = _build_index_from_fallback(model)

    _retriever_cache["model"] = model
    _retriever_cache["index"] = index
    _retriever_cache["articles"] = articles

    return model, index, articles, None


def retrieve_articles(query: str, model, index, articles: list, top_k: int = 5) -> list[dict]:
    """
    Retrieves top-k semantically similar articles.
    Each result has an added 'similarity_score' and 'retrieval_source' field.
    """
    query_emb = model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(query_emb)

    scores, indices = index.search(query_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        article = dict(articles[idx])
        article["similarity_score"] = float(score)
        article["retrieval_source"] = "local"
        results.append(article)

    return results


def needs_online_fallback(results: list[dict]) -> bool:
    """Returns True if top result similarity is below the fallback threshold."""
    if not results:
        return True
    return results[0]["similarity_score"] < ONLINE_FALLBACK_THRESHOLD
