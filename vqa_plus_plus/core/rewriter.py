import torch
from transformers import pipeline

def load_rewriter_model():
    """Loads the LLM for rewriting vague questions."""
    rewriter_pipe = pipeline(
        "text2text-generation", 
        model="google/flan-t5-base"
    )
    return rewriter_pipe

def rewrite_question(rewriter_pipe, question: str, visual_context: str) -> str:
    """Rewrites the question by grounding it using visual context."""
    prompt = (
        f"Given the visual context of an image: '{visual_context}', "
        f"rewrite the following question to be specific and explicit, without using vague words like 'this' or 'that'. "
        f"Make it a standalone question.\n"
        f"Question: {question}\n"
        f"Rewritten Question:"
    )
    
    out = rewriter_pipe(prompt, max_new_tokens=50)
    return out[0]['generated_text'].strip()
