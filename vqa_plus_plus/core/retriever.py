import torch
import faiss
import numpy as np
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer

def load_retriever():
    """Loads the Dense Passage Retriever and a mock knowledge base."""
    tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    model = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base", device_map="auto")
    
    # Mock knowledge base for Wikipedia / ConceptNet
    mock_passages = [
        "A helmet is a form of protective gear worn to protect the head.",
        "Stop signs are usually red octagons with white lettering used for traffic control.",
        "Tennis is a racket sport that can be played individually or between two teams.",
        "A surfboard is an elongated platform used in the sport of surfing.",
        "Cats are small domesticated carnivorous mammals with soft fur and a short snout.",
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
        "Water boils at 100 degrees Celsius or 212 degrees Fahrenheit at standard atmospheric pressure.",
        "Bananas are curved, yellow fruits with a thick skin and soft, sweet flesh."
    ]
    
    with torch.no_grad():
        inputs = tokenizer(mock_passages, return_tensors="pt", padding=True, truncation=True).to(model.device)
        embeddings = model(**inputs).pooler_output.cpu().numpy()
        
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    return tokenizer, model, index, mock_passages

def retrieve_knowledge(query: str, tokenizer, model, index, passages, top_k: int = 2) -> list:
    """Retrieves relevant knowledge passages using vector search."""
    with torch.no_grad():
        inputs = tokenizer(query, return_tensors="pt").to(model.device)
        embedding = model(**inputs).pooler_output.cpu().numpy()
        
    distances, indices = index.search(embedding, top_k)
    retrieved = [passages[i] for i in indices[0]]
    return retrieved
