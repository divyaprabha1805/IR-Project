"""
Evaluation metrics for the Newspaper Intelligence Module.

Computes:
  - Top-1 Accuracy / Recall@5 (dataset-based)
  - Cosine similarity between OCR headline and matched article headline
  - ROUGE-L score (generated summary vs reference content)
  - BLEU score (optional)
  - OCR confidence score
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
import sacrebleu


def compute_ocr_confidence(avg_confidence: float) -> dict:
    """Returns formatted OCR confidence metrics."""
    pct = round(avg_confidence * 100, 2)
    level = "High" if pct >= 75 else ("Medium" if pct >= 45 else "Low")
    return {"score": avg_confidence, "percentage": pct, "level": level}


def compute_cosine_similarity(
    ocr_headline: str,
    matched_headline: str,
    model: SentenceTransformer,
) -> float:
    """Computes cosine similarity between OCR headline and matched article headline."""
    if not ocr_headline.strip() or not matched_headline.strip():
        return 0.0
    
    embeddings = model.encode([ocr_headline, matched_headline], convert_to_numpy=True)
    norm_a = embeddings[0] / (np.linalg.norm(embeddings[0]) + 1e-8)
    norm_b = embeddings[1] / (np.linalg.norm(embeddings[1]) + 1e-8)
    return float(np.dot(norm_a, norm_b))


def compute_rouge(generated_summary: str, reference_content: str) -> dict:
    """Computes ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference_content, generated_summary)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }


def compute_bleu(generated_summary: str, reference_content: str) -> float:
    """Computes BLEU score between generated summary and reference."""
    try:
        result = sacrebleu.corpus_bleu([generated_summary], [[reference_content]])
        return round(result.score / 100.0, 4)
    except Exception:
        return 0.0


def compute_retrieval_metrics(results: list, top_k: int = 5) -> dict:
    """
    Computes retrieval accuracy metrics.
    Since we use an unsupervised local dataset, we use the similarity score as a proxy.
    """
    if not results:
        return {"top1_score": 0.0, "recall_at_k": 0.0, "avg_similarity": 0.0}
    
    top1_score = results[0]["similarity_score"] if results else 0.0
    avg_similarity = float(np.mean([r["similarity_score"] for r in results]))
    
    # Recall@K proxy: fraction of top-k results with score > 0.3 threshold
    high_confidence = [r for r in results if r["similarity_score"] > 0.3]
    recall_at_k = len(high_confidence) / max(len(results), 1)
    
    return {
        "top1_score": round(top1_score, 4),
        "recall_at_k": round(recall_at_k, 4),
        "avg_similarity": round(avg_similarity, 4),
    }


def compute_all_metrics(
    ocr_result: dict,
    retrieved_articles: list,
    generated_summary: str,
    st_model: SentenceTransformer,
) -> dict:
    """
    Master function that computes all evaluation metrics.
    
    Args:
        ocr_result: dict from ocr_engine.extract_text()
        retrieved_articles: list from retriever.retrieve_articles()
        generated_summary: string from generator.generate_summary()
        st_model: loaded SentenceTransformer model (reused from retriever)
    
    Returns:
        dict with all metric values
    """
    ocr_conf = compute_ocr_confidence(ocr_result.get("avg_confidence", 0.0))
    
    retrieval_metrics = compute_retrieval_metrics(retrieved_articles)
    
    best_article = retrieved_articles[0] if retrieved_articles else {}
    
    cosine_sim = compute_cosine_similarity(
        ocr_result.get("headline", ""),
        best_article.get("headline", ""),
        st_model,
    )
    
    rouge = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    bleu = 0.0
    if generated_summary and best_article.get("content"):
        rouge = compute_rouge(generated_summary, best_article["content"])
        bleu = compute_bleu(generated_summary, best_article["content"])
    
    return {
        "ocr_confidence": ocr_conf,
        "retrieval": retrieval_metrics,
        "cosine_similarity": round(cosine_sim, 4),
        "rouge": rouge,
        "bleu": bleu,
    }
