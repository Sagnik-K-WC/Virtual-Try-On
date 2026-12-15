"""Worker targeting the official SD1.5 mask-based CatVTON API."""
import sys
from pathlib import Path


def main():
    repo, person, garment, category, output, mask_output, steps, seed = sys.argv[1:]
    sys.path.insert(0, repo)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA is unavailable. Use the cloud GPU option instead.")
    from PIL import Image, ImageOps
    import numpy as np
    from huggingface_hub import snapshot_download
    from diffusers.image_processor import VaeImageProcessor
    from model.pipeline import CatVTONPipeline
    from model.cloth_masker import AutoMasker
    from utils import resize_and_crop, resize_and_padding
    kind = {"Upper-body": "upper", "Lower-body": "lower", "Dress": "overall"}[category]
    checkpoint = snapshot_download(repo_id="zhengchong/CatVTON")
    pipe = CatVTONPipeline(
        base_ckpt="booksforcharlie/stable-diffusion-inpainting",
        attn_ckpt=checkpoint, attn_ckpt_version="mix",
        weight_dtype=torch.float16,
        use_tf32=torch.cuda.get_device_capability()[0] >= 8,
        device="cuda",
    )
    masker = AutoMasker(densepose_ckpt=str(Path(checkpoint)/"DensePose"),
                        schp_ckpt=str(Path(checkpoint)/"SCHP"), device="cuda")
    size = (768, 1024)
    # Pad rather than crop the person to preserve the full-length clothing and feet.
    person_image = resize_and_padding(ImageOps.exif_transpose(Image.open(person)).convert("RGB"), size)
    garment_image = resize_and_padding(ImageOps.exif_transpose(Image.open(garment)).convert("RGB"), size)
    mask = masker(person_image, kind)["mask"].convert("L")
    coverage = float((np.asarray(mask) > 127).mean())
    if coverage < .005 or coverage > .90:
        raise RuntimeError(f"Invalid clothing mask ({coverage:.1%} of image); try a clearer photo or choose the correct garment type.")
    mask.save(mask_output)
    processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                  do_binarize=True, do_convert_grayscale=True)
    mask = processor.blur(mask, blur_factor=9)
    with torch.inference_mode():
        images = pipe(image=person_image, condition_image=garment_image, mask=mask,
                      num_inference_steps=int(steps), guidance_scale=2.5,
                      generator=torch.Generator(device="cuda").manual_seed(int(seed)))
    images[0].save(output)


if __name__ == "__main__":
    main()
