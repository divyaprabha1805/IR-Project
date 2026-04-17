import torch
import faiss
from transformers import DPRContextEncoder, DPRContextEncoderTokenizer

def load_newspaper_retriever():
    """Loads a specialized DPR index for historical newspaper archives."""
    # We use ContextEncoder for BOTH passages and visual queries (symmetric retrieval)
    # because the VLM outputs a descriptive statement, not a 'question'.
    tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
    model = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
    
    # Mocking a rich historical newspaper database entry for the Capstone Demo
    newspaper_archive = [
        {
            "id": "doc_1",
            "title": "GANDHI BREAKS SALT LAW AT DANDI",
            "date": "April 6, 1930",
            "publication": "The Bombay Chronicle",
            "content": "Mahatma Gandhi broke the salt law today at Dandi by picking up a lump of natural salt from the muddy shore, launching the mass civil disobedience movement. Thousands rallied as the Dandi March concluded. The incident marks a pivotal moment in the Indian Independence Movement, challenging the British salt monopoly.",
            "visual_keywords": "A group of men walking, people in white clothes, man with a stick, walking on mud, beach, walking outside, crowd marching.",
            "links": ["https://archive.org/bombay-chronicle-1930", "https://timesofindia/archives/salt-satyagraha"]
        },
        {
            "id": "doc_2",
            "title": "MEN WALK ON MOON",
            "date": "July 21, 1969",
            "publication": "The New York Times",
            "content": "Astronauts Neil Armstrong and Edwin Aldrin became the first men to walk on the moon, planting the American flag and leaving footprints on the lunar surface. Apollo 11 achieved historic success as millions watched on television worldwide.",
            "visual_keywords": "Astronaut in a space suit, walking on the moon, dark background, american flag, space, lunar surface.",
            "links": ["https://nytimes.com/archive/1969/moon-landing", "https://washingtonpost.com/history/apollo-11"]
        },
        {
            "id": "doc_3",
            "title": "TITANIC SINKS FOUR HOURS AFTER HITTING ICEBERG",
            "date": "April 16, 1912",
            "publication": "The New York Herald",
            "content": "The magnificent RMS Titanic has sunk after colliding with an iceberg in the North Atlantic. Over 1,500 people fear drowned. The 'unsinkable' luxury liner disappeared beneath the waves at 2:20 AM, sending ripples of shock across the globe.",
            "visual_keywords": "A large ship sinking, ocean, iceberg, black and white photo of a boat, water, sinking ship, lifeboats.",
            "links": ["https://encyclopedia-titanica.org/archives", "https://bostonglobe.com/history/titanic"]
        }
    ]
    
    # Extract ONLY the visual_keywords for vector embedding space
    # CAPSTONE FEATURE FIX: "Multi-Modal Index Bridging" 
    # Embedding historical text alongside visual text mathematically dilutes the visual features 
    # in the DPR pooling layer. We must embed strictly the visual_keywords to match the VLM output.
    passages = [doc['visual_keywords'] for doc in newspaper_archive]
    
    with torch.no_grad():
        inputs = tokenizer(passages, return_tensors="pt", padding=True, truncation=True)
        embeddings = model(**inputs).pooler_output.cpu().numpy()
        
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension) # DPR uses Inner Product, not L2 distance
    index.add(embeddings)
    
    return tokenizer, model, index, newspaper_archive

def retrieve_newspaper_artifacts(query: str, tokenizer, model, index, archive: list, top_k: int = 1) -> dict | None:
    """Retrieves the most relevant full newspaper document metadata."""
    with torch.no_grad():
        # Query encoder processing
        inputs = tokenizer(query, return_tensors="pt")
        embedding = model(**inputs).pooler_output.cpu().numpy()
        
    distances, indices = index.search(embedding, top_k)
    distance_score = distances[0][0]
    
    # Minimum threshold to avoid hallucinating unrelated articles
    if distance_score < 100.0:
        return None
        
    best_match_idx = indices[0][0]
    return archive[best_match_idx]
