"""Thin orchestration layer for the Gradio UI."""
from vton.quality_backend import generate_quality, LOCAL, CLOUD

# The detailed outfit names are UI choices. Map each choice to a broad
# garment region for local human parsing and garment imposition.
COLLECTION_OUTFITS = {
    "Men's": [
        "T-Shirt", "Shirt", "Polo Shirt", "Sweatshirt", "Hoodie",
        "Jacket", "Blazer", "Kurta", "Trousers", "Jeans", "Shorts",
    ],
    "Women's": [
        "Top", "T-Shirt", "Shirt", "Blouse", "Sweater", "Hoodie",
        "Jacket", "Blazer", "Kurti", "Jeans", "Trousers", "Skirt",
        "Shorts", "Dress", "Gown",
    ],
    "Unisex": [
        "T-Shirt", "Shirt", "Sweatshirt", "Hoodie", "Jacket",
        "Jeans", "Trousers", "Shorts",
    ],
}


def garment_options_for_collection(collection):
    """Return the outfit-type choices for a selected clothing collection."""
    return COLLECTION_OUTFITS.get(collection, list(dict.fromkeys(x for group in COLLECTION_OUTFITS.values() for x in group)))


def category_for_outfit(outfit_type):
    """Translate a detailed UI outfit type to a broad body-region category."""
    if outfit_type in {"Jeans", "Trousers", "Shorts", "Skirt"}:
        return "Lower-body"
    if outfit_type in {"Dress", "Gown"}:
        return "Dress"
    return "Upper-body"


def _required_image(path, label):
    if not path:
        raise ValueError(f"Please upload a {label} image.")


def run_tryon(person, garment, outfit_type, engine=LOCAL, consent=False, steps=50, seed=42):
    try:
        _required_image(person, "person")
        _required_image(garment, "garment")
        if not outfit_type:
            raise ValueError("Select a garment type; choose Dress or Gown for a full outfit.")
        if outfit_type not in garment_options_for_collection("All types"):
            raise ValueError("Unsupported garment type.")
        category = category_for_outfit(outfit_type)
        result, mask = generate_quality(person, garment, category, engine, consent, steps, seed)
        return result, result, f"**Generated with CatVTON** · {category} · {engine} · {steps} steps. Review the output for garment and pose fidelity.", mask
    except Exception as exc:
        return None, None, f"**Generation failed:** {exc}", None


def run_pose_preview(person):
    try:
        _required_image(person, "person")
        from perception.pose.inference import predict_pose
        return predict_pose(person), "YOLO pose diagnostic completed."
    except Exception as exc:
        return None, f"**Pose preview unavailable:** {exc}"


def run_segmentation_preview(person):
    try:
        _required_image(person, "person")
        from perception.segmentation.inference import predict_parsing
        return predict_parsing(person), "SCHP human-parsing diagnostic completed."
    except Exception as exc:
        return None, f"**SCHP preview unavailable:** {exc}"


def run_person_check(person):
    """Optional local diagnostic. Never changes user-selected clothing region."""
    if not person:
        return "Upload a clear, single-person photo.", None
    try:
        from perception.pose.inference import _load_person_detector
        import os, cv2
        from PIL import Image
        weights = os.getenv("PERSON_DETECTION_WEIGHTS", "yolo11n.pt")
        result = _load_person_detector(weights).predict(source=person, classes=[0], conf=.25, verbose=False, device="cpu")
        count = len(result[0].boxes) if result and result[0].boxes is not None else 0
        preview = Image.fromarray(cv2.cvtColor(result[0].plot(), cv2.COLOR_BGR2RGB)) if count else None
        status = "One person detected." if count == 1 else f"{count} people detected; use a clear image with one person."
        return status, preview
    except Exception as exc:
        return f"Optional person check unavailable: {exc}", None
