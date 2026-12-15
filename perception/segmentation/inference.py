"""SCHP/LIP-20 diagnostic overlay and mask helpers using the project's human parser."""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "pirocheto/schp-lip-20"

LIP_LABELS = {
    "background": 0,
    "hat": 1,
    "hair": 2,
    "glove": 3,
    "sunglasses": 4,
    "upper_clothes": 5,
    "dress": 6,
    "coat": 7,
    "socks": 8,
    "pants": 9,
    "jumpsuits": 10,
    "scarf": 11,
    "skirt": 12,
    "face": 13,
    "left_arm": 14,
    "right_arm": 15,
    "left_leg": 16,
    "right_leg": 17,
    "left_shoe": 18,
    "right_shoe": 19,
}


@lru_cache(maxsize=1)
def _load_model(device: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    try:
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError("Install transformers to run SCHP diagnostics.") from exc
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
        model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    except Exception:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID, trust_remote_code=True)
    model.to(device).eval()
    return processor, model


def predict_parsing_mask(image_path: str) -> tuple[Image.Image, np.ndarray]:
    """Run SCHP human parsing and return (RGB PIL image, uint8 LIP-20 label mask)."""
    if not image_path or not Path(image_path).is_file():
        raise FileNotFoundError("Person image is unavailable.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = _load_model(device)
    image = Image.open(image_path).convert("RGB")
    inputs = {k: v.to(device) for k, v in processor(images=image, return_tensors="pt").items()}
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = getattr(outputs, "parsing_logits", None)
        if logits is None:
            logits = getattr(outputs, "logits", None)
        if logits is None:
            raise RuntimeError("The configured SCHP model did not return parsing_logits or logits.")
    logits = F.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
    mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return image, mask


def predict_parsing(image_path: str):
    image, mask = predict_parsing_mask(image_path)
    palette = np.random.default_rng(21).integers(35, 235, size=(max(20, int(mask.max()) + 1), 3), dtype=np.uint8)
    palette[0] = [18, 18, 18]
    overlay = (0.55 * np.asarray(image, dtype=np.float32) + 0.45 * palette[mask].astype(np.float32)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(overlay)
