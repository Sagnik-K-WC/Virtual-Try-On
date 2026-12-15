"""Thin orchestration layer for the Gradio UI."""
from vton.inference import generate_tryon
from perception.pose.inference import predict_pose, detect_person
from perception.segmentation.inference import predict_parsing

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
    return COLLECTION_OUTFITS.get(collection, COLLECTION_OUTFITS["Unisex"])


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


def run_tryon(person, garment, outfit_type):
    try:
        _required_image(person, "person")
        _required_image(garment, "garment")
        if not outfit_type:
            raise ValueError("Please select an outfit type.")
        model_category = category_for_outfit(outfit_type)
        result_path = generate_tryon(person, garment, model_category)
        return result_path, result_path, (
            f"**Complete:** Generated local try-on for **{outfit_type}** "
            f"({model_category}) using SCHP human parsing and silhouette garment imposition."
        )
    except Exception as exc:
        return None, None, f"**Could not generate try-on:** {exc}"


def run_pose_preview(person):
    try:
        _required_image(person, "person")
        return predict_pose(person), "YOLO pose diagnostic completed."
    except Exception as exc:
        return None, f"**Pose preview unavailable:** {exc}"


def run_segmentation_preview(person):
    try:
        _required_image(person, "person")
        return predict_parsing(person), "SCHP human-parsing diagnostic completed."
    except Exception as exc:
        return None, f"**SCHP preview unavailable:** {exc}"


def run_person_detection(person):
    """Validate the uploaded photo with person detection, not gender classification."""
    try:
        _required_image(person, "person")
        detected, message, preview, collection = detect_person(person)
        if detected:
            return gr_update_visible(True), message, preview
        return gr_update_visible(False), message, None
    except Exception as exc:
        return gr_update_visible(False), f"**Person detection unavailable:** {exc}", None


def gr_update_visible(visible):
    # Return a plain update dictionary to keep this module independent of Gradio.
    return {"visible": visible}


def run_person_check(person):
    """Return a person-presence diagnostic for the uploaded photo."""
    try:
        _required_image(person, "person")
        detected, message, preview, collection = detect_person(person)
        if detected:
            return message, preview, collection or "Unisex"
        return message, preview, "Unisex"
    except Exception as exc:
        return f"**Person check unavailable:** {exc}", None
