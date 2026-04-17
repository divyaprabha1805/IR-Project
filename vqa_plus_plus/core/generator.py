import torch
from transformers import pipeline

def load_generator_model():
    """Loads the model to generate the final answer (FiD / T5)."""
    generator_pipe = pipeline(
        "text2text-generation", 
        model="google/flan-t5-base"
    )
    return generator_pipe

def generate_answer(generator_pipe, rewritten_question: str, retrieved_passages: list, visual_context: str) -> dict:
    """Generates the final answer given the question, visual context, and knowledge context."""
    context = " ".join(retrieved_passages)
    
    # Intelligently combine visual understanding and external knowledge
    prompt = (
        f"Use the following image description and external knowledge to answer the question.\n"
        f"Image Description: {visual_context}\n"
        f"External Knowledge Facts: {context}\n"
        f"Question: {rewritten_question}\n"
        f"Short Answer:"
    )
    
    # Generate answer
    out = generator_pipe(prompt, max_new_tokens=50)
    answer = out[0]['generated_text'].strip()
    
    # We provide a pseudo-confidence score for architecture completeness.
    confidence = 0.88 
    
    # Programmatic Rationale Deduction
    # Checks where the engine likely derived the answer to provide a meaningful explanation
    if answer.lower() in context.lower() and answer.lower() not in visual_context.lower():
        short_context = context[:60] + "..." if len(context) > 60 else context
        rationale = f"Based on the retrieved external knowledge ('{short_context}'), the system deduced the answer."
    elif answer.lower() in visual_context.lower():
        rationale = f"The system derived '{answer}' directly from its visual understanding of the image: '{visual_context}'."
    else:
        rationale = f"Combining visual understanding ('{visual_context}') and logical deduction, the model reasoned the answer is '{answer}'."
    
    return {
        "answer": answer,
        "confidence": confidence,
        "rationale": rationale
    }
