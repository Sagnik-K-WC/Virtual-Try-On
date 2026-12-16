
"""Local CatVTON inference with Safetensors-only SD1.5 checkpoint."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"

# Map published FP16 Safetensors files to the filenames
# expected by the upstream CatVTON pipeline.

BASE_FILES = {
    "scheduler/scheduler_config.json":
        "scheduler/scheduler_config.json",

    "feature_extractor/preprocessor_config.json":
        "feature_extractor/preprocessor_config.json",

    "unet/config.json":
        "unet/config.json",

    "unet/diffusion_pytorch_model.fp16.safetensors":
        "unet/diffusion_pytorch_model.safetensors",

    "safety_checker/config.json":
        "safety_checker/config.json",

    "safety_checker/model.fp16.safetensors":
        "safety_checker/model.safetensors",
}

STAGE = "Starting"


# ============================================================
# PROGRESS REPORTING
# ============================================================

def stage(name):
    """Report the current inference stage."""

    global STAGE

    STAGE = name

    print(
        "CATVTON_STAGE: " + name,
        file=sys.stderr,
        flush=True
    )


# ============================================================
# BASE CHECKPOINT PREPARATION
# ============================================================

def prepare_base_checkpoint(destination, download):
    """
    Download and stage the SD1.5 inpainting checkpoint.

    Uses Safetensors only.
    Does not modify the Hugging Face cache.
    """

    snapshot = Path(
        download(
            repo_id=BASE_MODEL,
            allow_patterns=list(BASE_FILES)
        )
    )

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    for source_name, dest_name in BASE_FILES.items():

        source = snapshot / source_name

        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing required model file: {source_name}. "
                "Check internet, Hugging Face cache and disk space."
            )

        target = destination / dest_name
        target.parent.mkdir(parents=True, exist_ok=True)

        # Hard-link cached files where possible.
        # Fall back to copying across Windows drives.

        try:
            os.link(source.resolve(), target)

        except OSError:
            shutil.copy2(source, target)

    # Validate the inpainting UNet configuration.

    config = json.loads(
        (destination / "unet/config.json").read_text(
            encoding="utf-8"
        )
    )

    if config.get("in_channels") != 9:
        raise RuntimeError(
            "Expected a 9-channel SD1.5 inpainting UNet; "
            "refusing incompatible checkpoint."
        )

    return str(destination)


# ============================================================
# RESOLUTION SETTINGS
# ============================================================

def image_size():
    """
    Default: 768 x 1024
    Low VRAM: 512 x 768
    """

    mode = os.getenv(
        "CATVTON_LOW_VRAM", ""
    ).strip().lower()

    if mode in {"1", "true", "yes"}:
        return (512, 768)

    return (768, 1024)


# ============================================================
# SAFETY CHECKER CONFIGURATION
# ============================================================

def safety_checker_enabled():
    """
    Safety checker is enabled by default.

    CATVTON_SKIP_SAFETY_CHECK=1 disables it.
    """

    skip = os.getenv(
        "CATVTON_SKIP_SAFETY_CHECK", "0"
    ).strip().lower() in {"1", "true", "yes"}

    return not skip


# ============================================================
# MAIN CATVTON INFERENCE
# ============================================================

def main():

    (
        repo,
        person,
        garment,
        category,
        output,
        mask_output,
        steps,
        seed
    ) = sys.argv[1:]

    # --------------------------------------------------------
    # IMPORT PROJECT
    # --------------------------------------------------------

    sys.path.insert(0, repo)

    stage("Checking CUDA and dependencies")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "NVIDIA CUDA is unavailable. "
            "Check the CatVTON Python environment "
            "or choose cloud GPU."
        )

    from PIL import Image, ImageOps
    import numpy as np

    from huggingface_hub import snapshot_download

    from diffusers.image_processor import VaeImageProcessor

    from model.pipeline import CatVTONPipeline
    from model.cloth_masker import AutoMasker

    from utils import resize_and_padding

    # --------------------------------------------------------
    # SETTINGS
    # --------------------------------------------------------

    kind = {
        "Upper-body": "upper",
        "Lower-body": "lower",
        "Dress": "overall"
    }[category]

    size = image_size()

    skip_safety = not safety_checker_enabled()

    print(
        f"CATVTON_RESOLUTION: {size[0]}x{size[1]}",
        file=sys.stderr,
        flush=True
    )

    print(
        f"CATVTON_SAFETY_CHECKER: "
        f"{'disabled' if skip_safety else 'enabled'}",
        file=sys.stderr,
        flush=True
    )

    # --------------------------------------------------------
    # DOWNLOAD CATVTON WEIGHTS
    # --------------------------------------------------------

    stage("Downloading or reusing CatVTON weights")

    checkpoint = snapshot_download(
        repo_id="zhengchong/CatVTON",
        allow_patterns=[
            "DensePose/*",
            "SCHP/*",
            "mix-48k-1024/*"
        ]
    )

    # --------------------------------------------------------
    # PREPARE INPUT IMAGES
    # --------------------------------------------------------

    stage("Preparing images and automatic clothing mask")

    with Image.open(person) as source:
        person_image = resize_and_padding(
            ImageOps.exif_transpose(source).convert("RGB"),
            size
        )

    with Image.open(garment) as source:
        garment_image = resize_and_padding(
            ImageOps.exif_transpose(source).convert("RGB"),
            size
        )

    # --------------------------------------------------------
    # AUTOMATIC CLOTHING SEGMENTATION
    # --------------------------------------------------------

    stage("Running DensePose and SCHP segmentation")

    masker = AutoMasker(
        densepose_ckpt=str(
            Path(checkpoint) / "DensePose"
        ),
        schp_ckpt=str(
            Path(checkpoint) / "SCHP"
        ),
        device="cuda"
    )

    with torch.no_grad():

        mask = masker(
            person_image,
            kind
        )["mask"].convert("L")

    # Validate mask coverage.

    coverage = float(
        (np.asarray(mask) > 127).mean()
    )

    if coverage < 0.005 or coverage > 0.90:
        raise RuntimeError(
            f"Invalid clothing mask ({coverage:.1%} of image). "
            "Try a clearer photo or choose the correct garment type."
        )

    mask.save(mask_output)

    # Release segmentation models before diffusion.

    del masker

    torch.cuda.empty_cache()

    processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=True
    )

    mask = processor.blur(
        mask,
        blur_factor=9
    )

    # --------------------------------------------------------
    # PREPARE SD1.5 INPAINTING CHECKPOINT
    # --------------------------------------------------------

    stage(
        "Downloading or reusing Safetensors SD1.5 inpainting base"
    )

    # Temporary directory keeps the staged checkpoint isolated.
    # The actual Hugging Face cache remains untouched.

    with tempfile.TemporaryDirectory(
        prefix="catvton-base-"
    ) as temp:

        base = prepare_base_checkpoint(
            Path(temp) / "base",
            snapshot_download
        )

        # ----------------------------------------------------
        # LOAD CATVTON PIPELINE
        # ----------------------------------------------------

        stage("Loading CatVTON diffusion pipeline")

        pipe = CatVTONPipeline(
            base_ckpt=base,
            attn_ckpt=checkpoint,
            attn_ckpt_version="mix",
            weight_dtype=torch.float16,
            use_tf32=(
                torch.cuda.get_device_capability()[0] >= 8
            ),
            device="cuda",
            skip_safety_check=skip_safety
        )

        # ----------------------------------------------------
        # GENERATE VIRTUAL TRY-ON
        # ----------------------------------------------------

        stage(
            f"Generating virtual try-on at "
            f"{size[0]}x{size[1]}"
        )

        with torch.inference_mode():

            images = pipe(
                image=person_image,
                condition_image=garment_image,
                mask=mask,
                width=size[0],
                height=size[1],
                num_inference_steps=int(steps),
                guidance_scale=2.5,
                generator=(
                    torch.Generator(device="cuda")
                    .manual_seed(int(seed))
                )
            )

        # ----------------------------------------------------
        # SAVE RESULT
        # ----------------------------------------------------

        stage("Saving generated image")

        images[0].save(output)

        print(
            "CATVTON_OUTPUT: " + str(output),
            file=sys.stderr,
            flush=True
        )

        # Release GPU resources.

        del pipe
        del images

        torch.cuda.empty_cache()

    stage("Generation completed successfully")


# ============================================================
# ERROR HANDLING
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        message = (
            " ".join(str(exc).split())
            or "(no exception text)"
        )

        print(
            f"CATVTON_ERROR: {type(exc).__name__}: {message}",
            file=sys.stderr,
            flush=True
        )

        raise
