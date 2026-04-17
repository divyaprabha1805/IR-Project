from transformers import pipeline

def load_baseline_models():
    """Loads the baseline VQA model."""
    # Using a typical VQA model for the baseline comparison
    vqa_pipe = pipeline("visual-question-answering", model="dandelin/vilt-b32-finetuned-vqa")
    return vqa_pipe

def baseline_pipeline(image, question, vqa_pipe) -> dict:
    """Runs the traditional base VQA pipeline."""
    preds = vqa_pipe(image, question, top_k=1)
    
    answer = preds[0]['answer']
    score = preds[0]['score']
    
    explanation = f"Baseline ViLT model predicted '{answer}' directly from image without external knowledge."
    
    return {
        "answer": answer,
        "confidence": score,
        "rationale": explanation,
        "rewritten_question": "N/A (Baseline)",
        "retrieved_knowledge": []
    }
