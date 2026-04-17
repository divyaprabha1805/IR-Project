import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

def load_vlm_model():
    """Loads a lightweight BLIP model for image analysis to prevent OOM crashes."""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    return processor, model

def image_analysis(image: Image.Image, processor, model) -> str:
    """Extracts a description and context from the given image."""
    inputs = processor(image, return_tensors="pt").to(model.device, dtype=model.dtype)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=30)
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return caption
