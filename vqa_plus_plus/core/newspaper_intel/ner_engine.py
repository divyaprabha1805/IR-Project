"""
Named Entity Recognition engine using HuggingFace dslim/bert-base-NER.
Extracts organization, date, person, and location entities from OCR text.
"""
from transformers import pipeline

_ner_cache: dict = {}


def load_ner_model():
    """Loads and caches the BERT NER pipeline."""
    if "pipeline" not in _ner_cache:
        ner_pipe = pipeline(
            "ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
        )
        _ner_cache["pipeline"] = ner_pipe
    return _ner_cache["pipeline"]


def extract_entities(text: str, ner_pipe) -> dict:
    """
    Runs NER on the extracted OCR text.
    
    Returns a dict with:
        - organization: list of organization strings
        - date: list of date strings
        - person: list of person name strings
        - location: list of location strings
        - keywords: all unique entity strings (for retrieval query)
    """
    if not text.strip():
        return {"organization": [], "date": [], "person": [], "location": [], "keywords": []}
    
    # Truncate to avoid token limit issues
    truncated = text[:512]
    
    try:
        raw_entities = ner_pipe(truncated)
    except Exception:
        return {"organization": [], "date": [], "person": [], "location": [], "keywords": []}
    
    orgs, dates, persons, locations = [], [], [], []
    
    label_map = {
        "ORG": orgs,
        "MISC": orgs,  # Sometimes newspapers are classified as MISC
        "PER": persons,
        "LOC": locations,
        "GPE": locations,
    }
    
    for ent in raw_entities:
        label = ent.get("entity_group", "").upper()
        word = ent.get("word", "").strip()
        if not word:
            continue
        if label in label_map:
            label_map[label].append(word)
    
    # De-duplicate
    orgs = list(dict.fromkeys(orgs))
    persons = list(dict.fromkeys(persons))
    locations = list(dict.fromkeys(locations))
    
    all_keywords = list(dict.fromkeys(orgs + persons + locations))
    
    return {
        "organization": orgs,
        "date": dates,
        "person": persons,
        "location": locations,
        "keywords": all_keywords,
    }
