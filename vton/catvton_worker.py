"""Local CatVTON inference with a Safetensors-only SD1.5 base checkpoint."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
# Upstream CatVTON requests the default file names and doesn't select variants.
# The maintained SD1.5 inpainting mirror supplies FP16 Safetensors variants.
BASE_FILES = {
    "scheduler/scheduler_config.json": "scheduler/scheduler_config.json",
    "feature_extractor/preprocessor_config.json": "feature_extractor/preprocessor_config.json",
    "unet/config.json": "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors": "unet/diffusion_pytorch_model.safetensors",
    "safety_checker/config.json": "safety_checker/config.json",
    "safety_checker/model.fp16.safetensors": "safety_checker/model.safetensors",
}
STAGE = "Starting"


def stage(name):
    global STAGE
    STAGE = name
    print("CATVTON_STAGE: " + name, file=sys.stderr, flush=True)


def prepare_base_checkpoint(destination, download):
    """Stage only the required base files, without touching the HF cache.

    Hard-link the cached files (or copy across different Windows drives) under
    the default names expected by the upstream loader. Never fall back to .bin.
    """
    snapshot = Path(download(repo_id=BASE_MODEL, allow_patterns=list(BASE_FILES)))
    destination = Path(destination)
    for source_name, dest_name in BASE_FILES.items():
        source = snapshot / source_name
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required model file: {source_name}. Check internet, Hugging Face cache and disk space.")
        target = destination / dest_name
        target.parent.mkdir(parents=True, exist_ok=True)
        # Resolve HF cache symlinks to the actual file before hard-linking.
        try:
            os.link(source.resolve(), target)
        except OSError:
            shutil.copy2(source, target)
    config = json.loads((destination / "unet/config.json").read_text(encoding="utf-8"))
    if config.get("in_channels") != 9:
        raise RuntimeError("Expected a 9-channel SD1.5 inpainting UNet; refusing incompatible checkpoint.")
    return str(destination)


def image_size():
    """Keep the existing output size unless low-VRAM mode was explicitly chosen."""
    mode = os.getenv("CATVTON_LOW_VRAM", "").strip().lower()
    return (512, 768) if mode in {"1", "true", "yes"} else (768, 1024)


def main():
    repo, person, garment, category, output, mask_output, steps, seed = sys.argv[1:]
    sys.path.insert(0, repo)
    stage("Checking CUDA and dependencies")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA is unavailable. Check the CatVTON Python environment or choose cloud GPU.")
    from PIL import Image, ImageOps
    import numpy as np
    from huggingface_hub import snapshot_download
    from diffusers.image_processor import VaeImageProcessor
    from model.pipeline import CatVTONPipeline
    from model.cloth_masker import AutoMasker
    from utils import resize_and_padding

    kind = {"Upper-body": "upper", "Lower-body": "lower", "Dress": "overall"}[category]
    stage("Downloading or reusing CatVTON weights")
    checkpoint = snapshot_download(repo_id="zhengchong/CatVTON",
                                   allow_patterns=["DensePose/*", "SCHP/*", "mix-48k-1024/*"])
    # Run segmentation FIRST, then release the masking models before starting
    # the diffusion pipeline. This reduces peak GPU memory requirements.
    stage("Preparing images and automatic clothing mask")
    size = image_size()
    with Image.open(person) as source:
        person_image = resize_and_padding(ImageOps.exif_transpose(source).convert("RGB"), size)
    with Image.open(garment) as source:
        garment_image = resize_and_padding(ImageOps.exif_transpose(source).convert("RGB"), size)
    masker = AutoMasker(densepose_ckpt=str(Path(checkpoint)/"DensePose"),
                        schp_ckpt=str(Path(checkpoint)/"SCHP"), device="cuda")
    with torch.no_grad():
        mask = masker(person_image, kind)["mask"].convert("L")
    coverage = float((np.asarray(mask) > 127).mean())
    if coverage < .005 or coverage > .90:
        raise RuntimeError(f"Invalid clothing mask ({coverage:.1%} of image); try a clearer photo or choose the correct garment type.")
    mask.save(mask_output)
    del masker
    torch.cuda.empty_cache()
    processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                  do_binarize=True, do_convert_grayscale=True)
    mask = processor.blur(mask, blur_factor=9)

    stage("Downloading or reusing Safetensors SD1.5 inpainting base")
    # Local snapshot staging avoids format/variant-specific fallback in old
    # and new diffusers/transformers versions, and requires no upstream edits.
    with tempfile.TemporaryDirectory(prefix="catvton-base-") as temp:
        base = prepare_base_checkpoint(Path(temp) / "base", snapshot_download)
        stage("Loading CatVTON diffusion pipeline")
        pipe = CatVTONPipeline(
            base_ckpt=base, attn_ckpt=checkpoint, attn_ckpt_version="mix",
            weight_dtype=torch.float16,
            use_tf32=torch.cuda.get_device_capability()[0] >= 8,
            device="cuda",
        )
        stage(f"Generating virtual try-on at {size[0]}x{size[1]}")
        with torch.inference_mode():
            images = pipe(image=person_image, condition_image=garment_image, mask=mask,
                          width=size[0], height=size[1],
                          num_inference_steps=int(steps), guidance_scale=2.5,
                          generator=torch.Generator(device="cuda").manual_seed(int(seed)))
        stage("Saving generated image")
        images[0].save(output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Keep the full traceback in the local subprocess log, but give the
        # parent a marker with the actual exception for the UI.
        message = " ".join(str(exc).split()) or "(no exception text)"
        print(f"CATVTON_ERROR: {type(exc).__name__}: {message}", file=sys.stderr, flush=True)
        raise
