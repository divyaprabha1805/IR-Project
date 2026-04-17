"""
OCR engine using EasyOCR for structured text extraction from newspaper images.
Extracts headline, body text, and per-word confidence scores.
"""
import numpy as np
from PIL import Image

_ocr_cache: dict = {}


def load_ocr_reader():
    """Loads and caches the EasyOCR reader (English)."""
    if "reader" not in _ocr_cache:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        _ocr_cache["reader"] = reader
    return _ocr_cache["reader"]


def extract_text(image: Image.Image, reader) -> dict:
    """
    Extracts structured text from a newspaper image.
    
    Returns a dict with:
        - raw_text: full extracted text (newline-joined)
        - headline: the first / most prominent text block
        - body_text: remaining text blocks joined
        - all_blocks: list of (bbox, text, confidence) tuples
        - avg_confidence: float average OCR confidence across all blocks
        - word_count: number of detected words
    """
    img_array = np.array(image)
    results = reader.readtext(img_array, detail=1, paragraph=False)
    
    if not results:
        return {
            "raw_text": "",
            "headline": "",
            "body_text": "",
            "all_blocks": [],
            "avg_confidence": 0.0,
            "word_count": 0,
        }
    
    # Sort by vertical position (top → bottom)
    results_sorted = sorted(results, key=lambda r: r[0][0][1])
    
    texts = [r[1] for r in results_sorted]
    confidences = [r[2] for r in results_sorted]
    all_blocks = [(r[0], r[1], r[2]) for r in results_sorted]
    
    avg_confidence = float(np.mean(confidences)) if confidences else 0.0
    
    # Heuristic: headline = first block with >=3 words (or just first block)
    headline = ""
    body_start = 0
    for i, text in enumerate(texts):
        if len(text.split()) >= 3:
            headline = text
            body_start = i + 1
            break
    if not headline and texts:
        headline = texts[0]
        body_start = 1
    
    body_text = " ".join(texts[body_start:])
    raw_text = "\n".join(texts)
    
    return {
        "raw_text": raw_text,
        "headline": headline,
        "body_text": body_text,
        "all_blocks": all_blocks,
        "avg_confidence": avg_confidence,
        "word_count": sum(len(t.split()) for t in texts),
    }
