"""
Local text generation using FLAN-T5 for newspaper article summarization.
Reuses the same model as the main VQA++ pipeline (cached via @st.cache_resource).
"""
from transformers import pipeline

_gen_cache: dict = {}


def load_generator():
    """Loads and caches the FLAN-T5 text2text-generation pipeline."""
    if "pipeline" not in _gen_cache:
        gen_pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
        )
        _gen_cache["pipeline"] = gen_pipe
    return _gen_cache["pipeline"]


def generate_summary(gen_pipe, headline: str, article_content: str, ocr_body: str = "") -> str:
    """
    Generates a 2-3 sentence historical significance summary using FLAN-T5.
    
    Args:
        headline: OCR-extracted headline from the newspaper
        article_content: content from the matched article in the local dataset
        ocr_body: additional OCR body text for context
    
    Returns:
        2-3 sentence summary string
    """
    context = f"{article_content}"
    if ocr_body:
        context = f"Newspaper OCR text: {ocr_body[:200]}. Article: {article_content}"
    
    prompt = (
        f"Summarize the following historical news event in 2-3 clear sentences:\n"
        f"Headline: {headline}\n"
        f"Context: {context}\n"
        f"Historical Summary:"
    )
    
    out = gen_pipe(prompt, max_new_tokens=120, do_sample=False)
    return out[0]["generated_text"].strip()


def generate_explanation(gen_pipe, ocr_headline: str, matched_headline: str) -> str:
    """Generates a brief explanation of why the article was matched."""
    prompt = (
        f"Explain in one sentence why the newspaper headline '{ocr_headline}' "
        f"matches the article titled '{matched_headline}'."
    )
    out = gen_pipe(prompt, max_new_tokens=60, do_sample=False)
    return out[0]["generated_text"].strip()
