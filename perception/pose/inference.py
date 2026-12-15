"""Optional YOLO pose diagnostic; requires a local pose checkpoint."""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from PIL import Image


@lru_cache(maxsize=2)
def _load_model(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run YOLO pose diagnostics.") from exc
    return YOLO(weights)


def predict_pose(image_path: str):
    weights = os.getenv("YOLO_POSE_WEIGHTS", "").strip()
    if not weights and Path("yolo11n-pose.pt").is_file():
        weights = "yolo11n-pose.pt"
    if not weights:
        raise RuntimeError("YOLO_POSE_WEIGHTS is not set; this repository does not include a pose checkpoint.")
    if not Path(weights).is_file():
        raise FileNotFoundError(f"YOLO pose checkpoint not found: {weights}")
    if not image_path or not Path(image_path).is_file():
        raise FileNotFoundError("Person image is unavailable.")
    results = _load_model(str(Path(weights).resolve())).predict(source=image_path, verbose=False, device="cpu")
    if not results:
        raise RuntimeError("YOLO returned no prediction.")
    import cv2
    return Image.fromarray(cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB))


@lru_cache(maxsize=2)
def _load_person_detector(weights: str):
    """Load a lightweight COCO detector used only to verify a person is present."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to enable automatic person detection.") from exc
    return YOLO(weights)


@lru_cache(maxsize=2)
def _load_gender_classifier(model_id: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install transformers to enable gender inference.") from exc
    return pipeline("image-classification", model=model_id)


def infer_gender(image_path: str):
    """Estimate appearance-based gender and return (label, confidence)."""
    model_id = os.getenv(
        "GENDER_CLASSIFIER_MODEL",
        "rizvandwiki/gender-classification",
    ).strip()
    try:
        classifier = _load_gender_classifier(model_id)
        predictions = classifier(Image.open(image_path).convert("RGB"))
    except Exception:
        return "Uncertain", 0.0
    if not predictions:
        return "Uncertain", 0.0

    top = predictions[0]
    label = str(top.get("label", "")).lower()
    score = float(top.get("score", 0.0))
    if "female" in label or "woman" in label or label == "f":
        return "Female", score
    if "male" in label or "man" in label or label == "m":
        return "Male", score
    return "Uncertain", score


def detect_person(image_path: str):
    """Return (detected, message, preview, collection)."""
    if not image_path or not Path(image_path).is_file():
        raise FileNotFoundError("Upload a person photo first.")
    weights = os.getenv("PERSON_DETECTION_WEIGHTS", "yolo11n.pt").strip() or "yolo11n.pt"
    model = _load_person_detector(weights)
    results = model.predict(source=image_path, classes=[0], conf=0.25, verbose=False, device="cpu")
    if not results:
        return False, "No person was detected. Please upload a clear, full/half-body person photo.", None, None
    result = results[0]
    boxes = getattr(result, "boxes", None)
    count = 0 if boxes is None else len(boxes)
    if count < 1:
        return False, "No person was detected. Please upload a clear, full/half-body person photo.", None, None
    import cv2
    preview = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
    gender, confidence = infer_gender(image_path)
    if gender == "Male":
        collection = "Men's"
    elif gender == "Female":
        collection = "Women's"
    else:
        collection = "Unisex"
    return True, (
        f"Person detected ({count}). Appearance estimate: **{gender}** "
        f"({confidence:.0%} confidence). The **{collection}** collection was selected."
    ), preview, collection


def detect_person_box(image_path: str) -> tuple[int, int, int, int] | None:
    """Return the largest detected person bounding box (x1, y1, x2, y2), or None."""
    if not image_path or not Path(image_path).is_file():
        return None
    weights = os.getenv("PERSON_DETECTION_WEIGHTS", "yolo11n.pt").strip() or "yolo11n.pt"
    try:
        model = _load_person_detector(weights)
        results = model.predict(source=image_path, classes=[0], conf=0.25, verbose=False, device="cpu")
    except Exception:
        return None
    if not results or getattr(results[0], "boxes", None) is None or len(results[0].boxes) == 0:
        return None
    boxes = results[0].boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    x1, y1, x2, y2 = boxes[int(areas.argmax())]
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def estimate_pose_keypoints(image_path: str):
    """Return (17, 3) COCO keypoints [x, y, conf] for the main person if pose weights exist."""
    if not image_path or not Path(image_path).is_file():
        return None
    weights = os.getenv("YOLO_POSE_WEIGHTS", "").strip()
    if not weights:
        default_pose = Path("yolo11n-pose.pt")
        if default_pose.is_file():
            weights = str(default_pose)
    if not weights or not Path(weights).is_file():
        return None
    try:
        results = _load_model(str(Path(weights).resolve())).predict(source=image_path, verbose=False, device="cpu")
    except Exception:
        return None
    if not results or getattr(results[0], "keypoints", None) is None:
        return None
    kpts = results[0].keypoints.data
    if kpts is None or len(kpts) == 0:
        return None
    return kpts[0].cpu().numpy()
