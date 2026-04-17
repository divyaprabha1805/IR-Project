"""
CLIP-based image type classifier.
Detects whether an uploaded image is a "newspaper/document" or a "general photo".
Routes the image to the correct pipeline in the Streamlit UI.
"""
import torch
from PIL import Image
from transformers import AutoProcessor, CLIPModel

_classifier_cache: dict = {}

def load_classifier():
    """Loads and caches the CLIP model for image classification."""
    if "model" not in _classifier_cache:
        processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.eval()
        _classifier_cache["processor"] = processor
        _classifier_cache["model"] = model
    return _classifier_cache["processor"], _classifier_cache["model"]


def classify_image(image: Image.Image, processor, model) -> tuple[str, float]:
    """
    Classifies the image as 'newspaper' or 'photo'.
    
    Returns:
        label: "newspaper" | "photo"
        confidence: float (0.0 – 1.0)
    """
    candidate_labels = [
        "a newspaper page with printed text and headlines",
        "a general photograph or scene",
    ]
    
    inputs = processor(
        text=candidate_labels,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = outputs.logits_per_image.softmax(dim=-1).squeeze()
    
    newspaper_prob = probs[0].item()
    photo_prob = probs[1].item()
    
    if newspaper_prob >= photo_prob:
        return "newspaper", newspaper_prob
    else:
        return "photo", photo_prob
