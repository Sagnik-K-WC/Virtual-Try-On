"""Fashion catalog retrieval with CLIP reranking and resilient Hugging Face searches."""

import os
import json
import time
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from functools import lru_cache

from PIL import Image
import gradio as gr

from recommendations import inspect_garment, PAIRS


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "benitomartin/fashion-product-images-small-384x512"

COLORS = {
    "navy": ["Navy Blue"],
    "cream": ["Cream", "Off White", "Beige"],
    "ecru": ["Cream", "Off White"],
    "beige": ["Beige", "Off White"],
    "stone": ["Beige"],
    "charcoal": ["Grey"],
    "grey": ["Grey"],
    "black": ["Black"],
    "white": ["White"],
    "olive": ["Olive"],
    "tan": ["Tan", "Brown"],
    "brown": ["Brown"],
    "burgundy": ["Burgundy", "Maroon"],
    "dark denim": ["Navy Blue", "Blue"],
    "dark indigo": ["Navy Blue", "Blue"],
    "light": ["Light Blue", "Blue"],
    "blue": ["Blue"],
}

TYPES = [
    "Trousers",
    "Jeans",
    "Shirts",
    "Tshirts",
    "Tops",
    "Skirts",
    "Jackets",
    "Sweatshirts",
]

PALETTE = sorted({
    color
    for values in COLORS.values()
    for color in values
})

RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "outputs"
    / "recommendations"
)


# ============================================================
# HTTP REQUESTS WITH RETRIES
# ============================================================

def request_json(url, payload=None, headers=None, retries=4):
    """Request JSON with retries for temporary server failures."""

    request_headers = {
        "User-Agent": "VTO-Studio/2.1",
        **(headers or {})
    }

    if payload is not None:
        request_headers["Content-Type"] = "application/json"

    for attempt in range(retries):
        try:
            data = (
                json.dumps(payload).encode("utf-8")
                if payload is not None else None
            )

            req = Request(
                url,
                data=data,
                headers=request_headers
            )

            with urlopen(req, timeout=45) as response:
                return json.load(response)

        except HTTPError as error:
            if error.code not in RETRYABLE_STATUS_CODES:
                raise

            if attempt == retries - 1:
                raise

            retry_after = error.headers.get("Retry-After")

            try:
                delay = (
                    min(float(retry_after), 30)
                    if retry_after else min(2 ** attempt, 12)
                )
            except (ValueError, TypeError):
                delay = min(2 ** attempt, 12)

            print(
                f"[Catalog] HTTP {error.code}. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)

        except (URLError, TimeoutError):
            if attempt == retries - 1:
                raise

            delay = min(2 ** attempt, 12)

            print(
                f"[Catalog] Connection failed. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)

    raise RuntimeError("Catalog request failed after retries.")


# ============================================================
# CLIP MODEL
# ============================================================

@lru_cache(maxsize=1)
def clip_model():
    """Load CLIP once and reuse it."""

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "openai/clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(name)
    processor = CLIPProcessor.from_pretrained(name)

    model = model.to(device).eval()

    print(f"[CLIP] Loaded on {device}")

    return model, processor, device


def similarities(images, prompts):
    """Calculate CLIP image-text similarity scores."""

    import torch

    model, processor, device = clip_model()

    batch = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True
    )

    with torch.inference_mode():
        output = model(
            **{
                key: value.to(device)
                for key, value in batch.items()
            }
        )

        scores = (
            output.logits_per_image / model.logit_scale.exp()
        )

    return scores.cpu().tolist()


# ============================================================
# FASHION STYLIST PLANNING
# ============================================================

def plan(color, category, occasion, style, budget, fit):
    """Generate three complementary garment recommendations."""

    key = os.getenv("OPENAI_API_KEY", "").strip()

    if key:
        try:
            prompt = (
                f"Uploaded garment: {color} {category}. "
                f"Occasion: {occasion}; style: {style}; "
                f"budget: {budget}; fit: {fit}. "
                f"Return JSON object with looks: exactly 3 "
                f"complementary garments, each with type from "
                f"{TYPES}, color from {PALETTE}, and reason (short). "
                "Do not claim prices. "
                "Recommend complementary categories, not the same garment."
            )

            data = request_json(
                "https://api.openai.com/v1/chat/completions",
                {
                    "model": os.getenv(
                        "FASHION_LLM_MODEL",
                        "gpt-4o-mini"
                    ),
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "response_format": {
                        "type": "json_object"
                    }
                },
                {
                    "Authorization": "Bearer " + key
                }
            )

            looks = json.loads(
                data["choices"][0]["message"]["content"]
            )["looks"]

            if (
                len(looks) != 3
                or any(
                    x.get("type") not in TYPES
                    or x.get("color") not in PALETTE
                    or not isinstance(x.get("reason"), str)
                    for x in looks
                )
            ):
                raise ValueError("Invalid stylist plan.")

            return looks, "LLM stylist"

        except Exception as error:
            status = (
                "Rule-based stylist "
                f"(LLM unavailable: {type(error).__name__})"
            )

    else:
        status = "Rule-based stylist (no API key configured)"

    looks = []

    for pair, reason in PAIRS.get(color, PAIRS["grey"]):

        colors = next(
            (
                values
                for key, values in COLORS.items()
                if key in pair
            ),
            ["Blue"]
        )

        # Make the fallback stylist respond to the selected style and
        # occasion, rather than only switching for Streetwear/Formal.
        style_key = str(style or "").strip().lower()
        occasion_key = str(occasion or "").strip().lower()

        uploaded_is_lower = category in [
            "Trousers", "Jeans", "Skirts"
        ]

        if uploaded_is_lower:
            # Recommend an upper-body garment to complement bottoms.
            if occasion_key == "formal / work":
                kind = "Shirts"
            elif style_key == "streetwear":
                kind = "Tshirts"
            elif style_key == "minimal":
                kind = "Tops"
            elif style_key == "classic":
                kind = "Shirts"
            elif style_key == "trend-led":
                kind = "Tops"
            else:  # Smart casual and other styles
                kind = "Shirts"
        else:
            # Recommend a lower-body garment to complement tops.
            if occasion_key == "formal / work":
                kind = "Trousers"
            elif style_key == "streetwear":
                kind = "Jeans"
            elif style_key == "minimal":
                kind = "Trousers"
            elif style_key == "classic":
                kind = "Trousers"
            elif style_key == "trend-led":
                kind = (
                    "Skirts"
                    if occasion_key in [
                        "party / evening", "wedding / festive"
                    ]
                    else "Jeans"
                )
            else:  # Smart casual and other styles
                kind = (
                    "Jeans"
                    if "denim" in pair
                    else "Trousers"
                )

        # Make the reason reflect the user's selected fit and style.
        fit_note = {
            "slim": "with a slim silhouette",
            "relaxed": "with a relaxed silhouette",
            "regular": "with a regular, balanced silhouette",
        }.get(str(fit or "").strip().lower(), "with a balanced silhouette")

        style_note = {
            "minimal": "for a clean, understated look",
            "streetwear": "for a streetwear-inspired look",
            "classic": "for a timeless, polished look",
            "trend-led": "for a contemporary, trend-led look",
            "smart casual": "for an easy smart-casual look",
        }.get(style_key, "to complement your chosen style")

        looks.append({
            "type": kind,
            "color": colors[0],
            "reason": f"{reason} — {style_note}, {fit_note}"
        })

    return looks, status


# ============================================================
# IMAGE DOWNLOAD
# ============================================================

def download_image(url, retries=3):
    """Download and fully decode a product image."""

    for attempt in range(retries):
        try:
            req = Request(
                url,
                headers={
                    "User-Agent": "VTO-Studio/2.1"
                }
            )

            with urlopen(req, timeout=20) as response:
                image_bytes = response.read()

            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                return image.convert("RGB")

        except Exception:
            if attempt == retries - 1:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("Unable to download product image.")


# ============================================================
# METADATA RANKING
# ============================================================

def metadata_score(row, fit, occasion, style):
    """Score products using available catalog metadata."""

    name = str(
        row.get("productDisplayName", "")
    ).lower()

    score = 0

    if fit.lower() in name:
        score += 2

    if (
        occasion == "Formal / Work"
        and row.get("usage") == "Formal"
    ):
        score += 2

    if (
        style == "Streetwear"
        and any(
            word in name
            for word in ["cargo", "oversized", "relaxed"]
        )
    ):
        score += 2

    return score


# ============================================================
# FLEXIBLE GARMENT RETRIEVAL
# ============================================================

def fetch(look, occasion, style, fit, collection):
    """
    Retrieve garment candidates using progressively
    relaxed filters when exact matches are unavailable.
    """

    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    garment_type = look["type"]

    if collection == "Men's":
        gender = "Men"
    elif collection == "Women's":
        gender = "Women"
    else:
        gender = None

    requested_color = look["color"]

    colors = COLORS.get(
        requested_color.lower(),
        [requested_color]
    )

    searches = []

    # Exact type + colour + gender.
    for color in colors:
        searches.append((
            garment_type,
            color,
            gender
        ))

    # Exact type + alternative colours, any gender.
    for color in colors:
        searches.append((
            garment_type,
            color,
            None
        ))

    # Exact type + gender, any colour.
    searches.append((
        garment_type,
        None,
        gender
    ))

    # Exact type, any colour or gender.
    searches.append((
        garment_type,
        None,
        None
    ))

    candidates = []
    seen = set()
    last_error = None

    for kind, color, gender_filter in searches:

        conditions = [
            '"articleType" = ' + quote(kind)
        ]

        if color:
            conditions.append(
                '"baseColour" = ' + quote(color)
            )

        if gender_filter:
            conditions.append(
                '"gender" = ' + quote(gender_filter)
            )

        where = " AND ".join(conditions)

        url = (
            "https://datasets-server.huggingface.co/filter?"
            + urlencode({
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "where": where,
                "length": 30
            })
        )

        print(
            f"[Catalog] Searching: "
            f"{kind}, {color or 'Any colour'}, "
            f"{gender_filter or 'Any gender'}"
        )

        try:
            response = request_json(url)
            rows = response.get("rows", [])

        except Exception as error:
            last_error = error

            print(
                f"[Catalog] Search failed: "
                f"{type(error).__name__}: {error}"
            )

            continue

        rows = sorted(
            rows,
            key=lambda entry: metadata_score(
                entry["row"],
                fit,
                occasion,
                style
            ),
            reverse=True
        )

        for entry in rows:

            row = entry["row"]
            asset = row.get("image")

            if (
                not isinstance(asset, dict)
                or not asset.get("src")
            ):
                continue

            product_key = (
                row.get("id")
                or row.get("productDisplayName")
                or asset["src"]
            )

            if product_key in seen:
                continue

            seen.add(product_key)

            try:
                image = download_image(asset["src"])

                score = metadata_score(
                    row,
                    fit,
                    occasion,
                    style
                )

                candidates.append((
                    image,
                    row,
                    score
                ))

            except Exception as error:
                print(
                    f"[Catalog] Image skipped: "
                    f"{type(error).__name__}"
                )

                continue

            if len(candidates) >= 8:
                break

        if len(candidates) >= 8:
            break

    if not candidates and last_error:
        raise last_error

    print(
        f"[Catalog] Retrieved {len(candidates)} "
        f"candidates for {requested_color} {garment_type}."
    )

    return candidates


# ============================================================
# SAVE RECOMMENDED GARMENT
# ============================================================

def save_recommended_image(image):
    """Save a selected catalog image for later try-on use."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_path = OUTPUT_DIR / f"recommended_{uuid4().hex}.png"

    image.convert("RGB").save(
        image_path,
        format="PNG"
    )

    return str(image_path)


# ============================================================
# MAIN RECOMMENDATION PIPELINE
# ============================================================

def recommend_with_images(
    garment,
    occasion,
    style,
    budget,
    fit,
    collection
):
    """Generate personalized recommendations and save their images."""

    if not garment:
        return (
            "Upload a garment image first.",
            gr.Dropdown(choices=[], value=None),
            "No garment uploaded.",
            [],
            "Recommendation cancelled.",
            []
        )

    # Analyse uploaded garment.
    info = inspect_garment(garment)

    color = info["color"]
    notes = []

    # CLIP category classification.
    try:
        with Image.open(garment) as source:
            garment_image = source.convert("RGB")

        scores = similarities(
            [garment_image],
            [
                "a product photo of " + garment_type
                for garment_type in TYPES
            ]
        )[0]

        category = TYPES[
            max(
                range(len(scores)),
                key=scores.__getitem__
            )
        ]

        vision = "CLIP category estimate: " + category

    except Exception as error:

        category = "Shirts"

        vision = (
            "Category assumed to be Shirts "
            f"(CLIP unavailable: {type(error).__name__})"
        )

        notes.append(
            "CLIP classification unavailable."
        )

    # Create three recommendations.
    looks, stylist = plan(
        color,
        category,
        occasion,
        style,
        budget,
        fit
    )

    gallery = []
    choices = []
    recommendation_items = []

    summary = (
        "### Personalized fashion brief\n"
        f"**{color.title()} | {category} | "
        f"{occasion} | {style} | {fit}**\n\n"
        f"Budget preference: {budget} "
        "(catalog prices unavailable).\n\n"
    )

    # Retrieve and rank catalog images.
    for index, look in enumerate(looks, 1):

        label = f"{look['color']} {look['type']}"

        try:
            candidates = fetch(
                look,
                occasion,
                style,
                fit,
                collection
            )

            error = None

        except Exception as exception:

            candidates = []

            error = (
                f"{type(exception).__name__}: "
                f"{str(exception)[:180]}"
            )

        if not candidates:

            notes.append(
                f"{label}: "
                f"{error or 'No matching catalog images'}"
            )

            continue

        # CLIP product ranking.
        try:
            prompt = (
                f"a fashion product photo of {label}, "
                f"{fit} fit, {style} style, "
                f"suitable for {occasion}"
            )

            clip_scores = similarities(
                [item[0] for item in candidates],
                [prompt]
            )

            best_index = max(
                range(len(candidates)),
                key=lambda j: (
                    clip_scores[j][0]
                    + 0.015 * candidates[j][2]
                )
            )

            ranking_method = "CLIP + metadata"

        except Exception as error:

            best_index = max(
                range(len(candidates)),
                key=lambda j: candidates[j][2]
            )

            ranking_method = "Metadata fallback"

            notes.append(
                f"{label}: CLIP ranking unavailable "
                f"({type(error).__name__})"
            )

        image, row, _ = candidates[best_index]

        product_name = row.get(
            "productDisplayName",
            label
        )

        # Save the image so the UI can pass it to CatVTON.
        image_path = save_recommended_image(image)

        choices.append(label)
        recommendation_items.append({
            "path": image_path,
            "type": look["type"],
            "title": product_name,
            "color": look["color"],
        })

        gallery.append((
            image_path,
            f"{label} — {product_name} | {ranking_method}"
        ))

        summary += (
            f"**{index}. {label}** — "
            f"{look['reason']}\n\n"
        )

    # Status and outputs.
    status = (
        f"**Vision:** {vision}\n\n"
        f"**Planning:** {stylist}\n\n"
        f"**Retrieval:** {len(gallery)}/"
        f"{len(looks)} Hugging Face catalog images.\n\n"
        + "\n\n".join(notes)
    )

    dropdown = gr.Dropdown(
        choices=choices,
        value=choices[0] if choices else None,
        interactive=bool(choices)
    )

    color_status = (
        f"Detected dominant color: **{color.title()}**"
    )

    return (
        summary,
        dropdown,
        color_status,
        gallery,
        status,
        recommendation_items
    )
