
"""Try-on orchestration for single garments and combined outfits."""

from pathlib import Path

from vton.quality_backend import generate_quality, LOCAL, CLOUD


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
    """Return available garment types."""
    if collection == "All types":
        return list(dict.fromkeys(
            item
            for group in COLLECTION_OUTFITS.values()
            for item in group
        ))

    return COLLECTION_OUTFITS.get(
        collection,
        garment_options_for_collection("All types")
        if collection not in COLLECTION_OUTFITS else []
    )


def category_for_outfit(outfit_type):
    """Map UI garment types to CatVTON body regions."""
    if outfit_type in {"Jeans", "Trousers", "Shorts", "Skirt"}:
        return "Lower-body"

    if outfit_type in {"Dress", "Gown"}:
        return "Dress"

    return "Upper-body"


def category_for_recommendation(product_type):
    """Map Hugging Face article types to CatVTON body regions."""
    value = str(product_type or "").strip().lower()

    if value in {"jeans", "trousers", "skirts", "shorts"}:
        return "Lower-body"

    if value in {"dress", "gown", "gowns"}:
        return "Dress"

    if value in {
        "shirts", "tshirts", "tops", "jackets",
        "sweatshirts", "hoodies",
    }:
        return "Upper-body"

    raise ValueError(
        f"Unsupported recommended garment category: {product_type!r}"
    )


def _required_image(path, label):
    """Validate an image path."""
    if not path or not Path(str(path)).is_file():
        raise ValueError(f"Please provide a valid {label} image.")


def run_tryon(
    person,
    garment,
    outfit_type,
    engine=LOCAL,
    consent=False,
    steps=50,
    seed=42,
):
    """Generate the original single-garment try-on."""
    try:
        _required_image(person, "person")
        _required_image(garment, "garment")

        if not outfit_type:
            raise ValueError(
                "Select a garment type. Choose Dress or Gown "
                "for a full outfit."
            )

        if outfit_type not in garment_options_for_collection("All types"):
            raise ValueError("Unsupported garment type.")

        category = category_for_outfit(outfit_type)

        result, mask = generate_quality(
            person,
            garment,
            category,
            engine,
            consent,
            steps,
            seed,
        )

        status = (
            f"**Single-garment try-on complete** · "
            f"{category} · {engine} · {steps} steps."
        )

        return result, result, status, mask

    except Exception as exc:
        return None, None, f"**Generation failed:** {exc}", None


def run_combined_tryon(
    person,
    uploaded_garment,
    outfit_type,
    recommendation,
    engine=LOCAL,
    consent=False,
    steps=50,
    seed=42,
):
    """
    First apply the uploaded garment.
    Then apply the selected complementary recommendation.
    """
    try:
        _required_image(person, "person")
        _required_image(uploaded_garment, "uploaded garment")

        if not outfit_type:
            raise ValueError(
                "Select the uploaded garment type first."
            )

        if not recommendation or not isinstance(recommendation, dict):
            raise ValueError(
                "Generate recommendations and click a garment "
                "in the gallery before starting combined try-on."
            )

        recommended_path = recommendation.get("path")
        recommended_type = recommendation.get("type")

        _required_image(
            recommended_path,
            "selected recommended garment",
        )

        first_category = category_for_outfit(outfit_type)
        second_category = category_for_recommendation(recommended_type)

        if first_category == "Dress" or second_category == "Dress":
            raise ValueError(
                "Combined mode currently supports separate "
                "upper-body and lower-body garments, not dresses or gowns."
            )

        if first_category == second_category:
            raise ValueError(
                "Both garments target the same body region. "
                "Choose a complementary upper-body/lower-body garment."
            )

        # PASS 1: Apply the user's uploaded garment.
        first_result, first_mask = generate_quality(
            person,
            uploaded_garment,
            first_category,
            engine,
            consent,
            steps,
            seed,
        )

        # PASS 2: Apply the recommended garment to the first result.
        second_seed = (int(seed) + 1) % 10001

        combined_result, second_mask = generate_quality(
            first_result,
            recommended_path,
            second_category,
            engine,
            consent,
            steps,
            second_seed,
        )

        title = recommendation.get("title") or recommended_type

        status = (
            "**Combined outfit generated successfully.**\n\n"
            f"- First pass: uploaded {first_category.lower()} garment.\n"
            f"- Second pass: recommended {second_category.lower()} "
            f"garment ({title}).\n\n"
            "Please inspect the complete result. The second segmentation "
            "pass may occasionally need a clearer source photograph."
        )

        return (
            first_result,
            combined_result,
            status,
            second_mask or first_mask,
        )

    except Exception as exc:
        return (
            None,
            None,
            f"**Combined generation failed:** {exc}",
            None,
        )


def run_pose_preview(person):
    try:
        _required_image(person, "person")

        from perception.pose.inference import predict_pose

        return (
            predict_pose(person),
            "YOLO pose diagnostic completed.",
        )

    except Exception as exc:
        return None, f"**Pose preview unavailable:** {exc}"


def run_segmentation_preview(person):
    try:
        _required_image(person, "person")

        from perception.segmentation.inference import predict_parsing

        return (
            predict_parsing(person),
            "SCHP segmentation diagnostic completed.",
        )

    except Exception as exc:
        return None, f"**SCHP preview unavailable:** {exc}"


def run_person_check(person):
    """Optional local person-detection diagnostic."""
    if not person:
        return "Upload a clear, single-person photo.", None

    try:
        from perception.pose.inference import _load_person_detector
        import os
        import cv2
        from PIL import Image

        weights = os.getenv(
            "PERSON_DETECTION_WEIGHTS",
            "yolo11n.pt",
        )

        result = _load_person_detector(weights).predict(
            source=person,
            classes=[0],
            conf=0.25,
            verbose=False,
            device="cpu",
        )

        count = (
            len(result[0].boxes)
            if result and result[0].boxes is not None
            else 0
        )

        preview = (
            Image.fromarray(
                cv2.cvtColor(result[0].plot(), cv2.COLOR_BGR2RGB)
            )
            if count
            else None
        )

        status = (
            "One person detected."
            if count == 1
            else f"{count} people detected; use a clear image with one person."
        )

        return status, preview

    except Exception as exc:
        return f"Optional person check unavailable: {exc}", None
