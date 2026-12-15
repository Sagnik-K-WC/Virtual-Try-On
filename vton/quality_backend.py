"""Quality-only try-on routing. Never substitutes the old compositing engine."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from uuid import uuid4
from PIL import Image, ImageOps, ImageChops

LOCAL = "Local CatVTON (NVIDIA GPU)"
CLOUD = "Hugging Face CatVTON (cloud GPU)"
SPACE = "zhengchong/CatVTON"
REGIONS = {"Upper-body": "upper", "Lower-body": "lower", "Dress": "overall"}
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def read_image(path):
    if not path or not Path(path).is_file():
        raise ValueError("Upload both original person and garment images.")
    with Image.open(path) as img:
        result = ImageOps.exif_transpose(img).convert("RGB")
        if min(result.size) < 64:
            raise ValueError("Image is too small; use a clear original photograph.")
        return result


def validate_result(source, generated):
    """Reject corrupt, tiny, black/blank, and identical results; not an accuracy metric."""
    original = read_image(source)
    result = read_image(generated)
    low, high = result.convert("L").getextrema()
    if high - low < 5:
        raise RuntimeError("Model returned a blank image. Try a different image/seed.")
    if result.size == original.size and ImageChops.difference(original, result).getbbox() is None:
        raise RuntimeError("Model returned the unchanged original image; no try-on was generated.")
    return result


def cloud_generate(person, garment, category, steps, seed):
    """Use the official Space API. Blank editor layer triggers automatic full-region masking."""
    from gradio_client import Client, handle_file
    import inspect
    kwargs = {"verbose": False}
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        # Client 1.x used hf_token; newer releases use token.
        names = inspect.signature(Client).parameters
        kwargs["token" if "token" in names else "hf_token"] = token
    client = Client(SPACE, **kwargs)
    endpoints = client.view_api(return_format="dict", print_info=False).get("named_endpoints", {})
    name = "/submit_function"
    if name not in endpoints:
        raise RuntimeError("The official Space API has changed or is unavailable. Open https://huggingface.co/spaces/zhengchong/CatVTON to check its status.")
    with tempfile.TemporaryDirectory(prefix="vto_") as tmp:
        person_file = Path(tmp) / "person.png"
        garment_file = Path(tmp) / "garment.png"
        mask_file = Path(tmp) / "mask.png"
        p = read_image(person)
        p.thumbnail((1536, 2048), Image.Resampling.LANCZOS)
        g = read_image(garment)
        g.thumbnail((1536, 2048), Image.Resampling.LANCZOS)
        p.save(person_file)
        g.save(garment_file)
        # App expects at least one layer; a uniform black layer calls AutoMasker.
        Image.new("RGB", p.size, (0, 0, 0)).save(mask_file)
        editor = {"background": handle_file(str(person_file)),
                  "layers": [handle_file(str(mask_file))],
                  "composite": handle_file(str(person_file))}
        job = client.submit(editor, handle_file(str(garment_file)), REGIONS[category],
                            steps, 2.5, seed, "result only", api_name=name)
        try:
            remote_file = job.result(timeout=600)
        except TimeoutError as exc:
            job.cancel()
            raise RuntimeError("The Hugging Face GPU queue timed out. Try again later.") from exc
        if not isinstance(remote_file, (str, os.PathLike)):
            raise RuntimeError("Unexpected response from CatVTON; expected a downloaded image.")
        result = validate_result(person_file, remote_file)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output = OUTPUT_DIR / f"catvton_cloud_{uuid4().hex}.png"
        result.save(output)
        return str(output)


def generate_quality(person, garment, category, engine, consent=False, steps=50, seed=42):
    if category not in REGIONS:
        raise ValueError("Choose the correct garment region.")
    if engine not in {LOCAL, CLOUD}:
        raise ValueError("Select a generation engine.")
    if engine == CLOUD and not consent:
        raise ValueError("Cloud generation sends both photos to Hugging Face; tick the consent box or choose local generation.")
    read_image(person)
    read_image(garment)
    steps, seed = int(steps), int(seed)
    if not 20 <= steps <= 75 or not 0 <= seed <= 10000:
        raise ValueError("Choose 20–75 steps and a seed between 0 and 10000.")
    if engine == CLOUD:
        return cloud_generate(person, garment, category, steps, seed), None
    from vton.catvton_backend import generate
    result, mask = generate(person, garment, category, steps=steps, seed=seed)
    validate_result(person, result)
    return result, mask
